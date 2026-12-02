"""
SA-1B data for the fine-tuning: reading of the official tar shards, sampling of K and of the
prompts, and the micro-batches of an optimizer step.

SA-1B shard: a tar with `sa_<id>.jpg` and `sa_<id>.json` per image; the json has
`annotations: [{segmentation: {size: [h, w], counts: <COCO RLE>}, area, ...}]`.

    dataset = SA1BDataset([tar paths], foveator, max_prompts=100)
    sampler = StepSampler(len(dataset), images_per_step=32, max_prompts=100, seed=0)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=StepCollator(budget=2_000_000),
                        num_workers=6)
    for step in loader:                       # one optimizer step = 32 images
        for micro in step.micro_batches:      # split by memory budget (Kmax * Nmax * images)
            target, weight = batch_targets(foveator, micro, device)
            ...

What one image gives (decided in the sampler, `(index, K, seed)`, so that an epoch and a resumed
run are reproducible): K segments chosen uniformly at random among the image's segments (K is
clipped to how many there are), and for each one a prompt chosen uniformly among its pixels, in
pixel-index coordinates (the pixel image[:, y, x] is AT (x, y)). K is drawn with P(K) ~ 1 / K on
{1, ..., max_prompts} (log-uniform: few prompts are the common case, many are rare).

The masks are not decoded in the workers: only their run lengths travel (tiny); `batch_targets`
decodes them on the target device.
"""

import io
import json
import os
import tarfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from segment_those_things.adaptive_multi_foveation import Foveator
from .batching import ModelBatch, ModelSample, collate, prepare_sample
from .targets import build_targets, collate_targets

Item = Tuple[int, int, int]  # (image index, number of prompts K, seed of the sample)


# ---------------------------------------------------------------------------- COCO RLE


def decode_rle_counts(counts) -> np.ndarray:
    """
    Run lengths (int64) from the `counts` of a COCO RLE: the compressed string of SA-1B (5 bits
    per character, continuation bit 0x20, sign bit 0x10, deltas from the second-previous run) or
    an uncompressed list. The runs alternate background, foreground, background, ... and go
    through the mask in column-major order (index = x * height + y).

    A string is decoded with numpy array operations (`_decode_rle_string_numpy`). The strings that
    path cannot decode exactly (non-ASCII characters, a value of more than 7 characters, a last
    value without its end) go through the character loop (`_decode_rle_string_loop`), which gives
    the same runs, or the same error, as before.
    """
    if isinstance(counts, (list, tuple, np.ndarray)):
        return np.asarray(counts, dtype=np.int64)
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    runs = _decode_rle_string_numpy(counts)
    return runs if runs is not None else _decode_rle_string_loop(counts)


# The longest value the numpy path takes. 7 characters hold 35 bits, so every value, and every sum
# of deltas below, fits in int64 (an SA-1B value, at most height x width pixels, needs 5).
_MAX_CHARACTERS_PER_VALUE = 7


def _decode_rle_string_numpy(counts) -> Optional[np.ndarray]:
    """The runs of an RLE string, or None when only the loop gives exactly its result."""
    if not isinstance(counts, str) or not counts.isascii() or len(counts) >= 2**28:
        return None
    if not counts:
        return np.zeros(0, dtype=np.int64)
    c = np.frombuffer(counts.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48
    last = (c & 0x20) == 0  # the last character of each value has no continuation bit
    if not last[-1]:
        return None  # the last value has no end: the loop raises its error
    ends = np.flatnonzero(last)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts + 1
    if int(lengths.max()) > _MAX_CHARACTERS_PER_VALUE:
        return None
    # 5 bits per character, the first character of a value holding the lowest ones; the bits do not
    # overlap, so their sum is the value. A sign bit in the last character makes it negative.
    position = np.arange(len(c)) - np.repeat(starts, lengths)
    x = np.add.reduceat((c & 0x1F) << (5 * position), starts)
    negative = (c[ends] & 0x10) != 0
    x[negative] |= np.left_shift(-1, 5 * lengths[negative])
    # From the fourth value on, a value is the delta from the second-previous run: runs 1, 3, 5, ...
    # are the running sums of values 1, 3, 5, ...; runs 2, 4, 6, ... those of values 2, 4, 6, ...
    runs = x.copy()
    runs[1::2] = np.cumsum(x[1::2])
    runs[2::2] = np.cumsum(x[2::2])
    return runs


def _decode_rle_string_loop(counts) -> np.ndarray:
    """The runs of an RLE string, one character at a time (the reference decoder)."""
    runs: List[int] = []
    p = 0
    while p < len(counts):
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)
    return np.asarray(runs, dtype=np.int64)


def runs_to_mask(
    runs, height: int, width: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    (height, width) bool mask from run lengths (a numpy array or a tensor), built on `device`
    (default: the device of `runs`, the CPU for numpy).
    """
    if isinstance(runs, np.ndarray):
        return runs_to_masks([runs], height, width, device)[0]
    if device is not None:
        runs = runs.to(device)
    if int(runs.sum()) != height * width:
        raise ValueError(
            f"[runs_to_mask]: the runs cover {int(runs.sum())} pixels, expected {height * width}."
        )
    values = (torch.arange(len(runs), device=runs.device) % 2).to(torch.bool)
    flat = torch.repeat_interleave(values, runs)
    return flat.view(width, height).t()


def runs_to_masks(
    runs_list: Sequence[np.ndarray], height: int, width: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    (K, height, width) bool masks from K numpy run-length arrays, in ONE operation on `device`
    (one copy to the device and one repeat_interleave, instead of K of each). The sizes are
    checked on the CPU, so nothing waits for the GPU.
    """
    for runs in runs_list:
        if int(runs.sum()) != height * width:
            raise ValueError(
                f"[runs_to_masks]: the runs cover {int(runs.sum())} pixels, expected {height * width}."
            )
    counts = np.concatenate(runs_list).astype(np.int64)
    values = np.concatenate([np.arange(len(r)) % 2 for r in runs_list]).astype(bool)
    flat = torch.repeat_interleave(
        torch.from_numpy(values).to(device), torch.from_numpy(counts).to(device),
        output_size=len(runs_list) * height * width,
    )
    return flat.view(len(runs_list), width, height).transpose(1, 2)


def sample_point_in_runs(rng: np.random.Generator, runs: np.ndarray, height: int) -> Tuple[int, int]:
    """(x, y) of a pixel chosen uniformly among the foreground pixels of the runs."""
    foreground = runs[1::2]
    total = int(foreground.sum())
    if total == 0:
        raise ValueError("[sample_point_in_runs]: the mask is empty.")
    pick = int(rng.integers(total))
    ends = np.cumsum(foreground)
    which = int(np.searchsorted(ends, pick, side="right"))
    offset = pick - (int(ends[which - 1]) if which > 0 else 0)
    start = int(runs[: 2 * which + 1].sum())
    flat = start + offset
    return flat // height, flat % height


def sample_num_prompts(rng: np.random.Generator, max_prompts: int, size=None):
    """K in {1, ..., max_prompts} with P(K) proportional to 1 / K."""
    ks = np.arange(1, max_prompts + 1)
    p = 1.0 / ks
    return rng.choice(ks, size=size, p=p / p.sum())


# ---------------------------------------------------------------------------- tar shards


def index_tar(path: str) -> List[Dict]:
    """
    Offsets of the (jpg, json) pairs of a shard, cached in `<path>.index.json` (the scan reads
    every tar header once). A record: {key, jpg: [offset, size], json: [offset, size]}.

    The offsets are positions in the FILE, so the tar must not be compressed: the SA-1B shards
    are served gzip-compressed although named .tar, and must be decompressed once
    (`gzip -dc file > file.tmp && mv file.tmp file`). A compressed file is refused, also when a stale index exists.
    """
    with open(path, "rb") as f:
        magic = f.read(6)
    if magic[:2] == b"\x1f\x8b" or magic[:3] == b"BZh" or magic == b"\xfd7zXZ\x00":
        raise ValueError(
            f"{path} is compressed: the reader needs an uncompressed tar. Decompress it once, with the "
            "python command of evaluations/post_fine_tuning_evaluations/results/README.md (any OS) or, "
            "on Linux and macOS, with gzip -dc file > file.tmp && mv file.tmp file."
        )
    cache = path + ".index.json"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        with open(cache, encoding="utf8") as f:
            return json.load(f)
    parts: Dict[str, Dict] = {}
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stem, ext = os.path.splitext(os.path.basename(member.name))
            if ext.lower() in (".jpg", ".jpeg"):
                parts.setdefault(stem, {})["jpg"] = [member.offset_data, member.size]
            elif ext.lower() == ".json":
                parts.setdefault(stem, {})["json"] = [member.offset_data, member.size]
    records = [
        {"key": stem, **v} for stem, v in sorted(parts.items()) if "jpg" in v and "json" in v
    ]
    with open(cache, "w", encoding="utf8", newline="\n") as f:
        json.dump(records, f)
    return records


# ---------------------------------------------------------------------------- dataset


@dataclass
class TrainSample:
    """One image: the model input of the Foveator, and the K masks as run lengths."""

    sample: ModelSample
    # K int64 numpy arrays, NOT tensors: a DataLoader worker sends every tensor through its own
    # file descriptor, and 32 images x up to 100 masks exhaust the limit of open files.
    mask_runs: List[np.ndarray]
    key: str


class SA1BDataset(torch.utils.data.Dataset):
    """Items are `(index, K, seed)` triples (see StepSampler), not plain indices."""

    def __init__(
        self,
        tar_paths: Sequence[str],
        foveator: Foveator,
        max_prompts: int = 100,
        min_area: int = 0,
    ):
        self.tar_paths = list(tar_paths)
        self.foveator = foveator
        self.max_prompts = max_prompts
        self.min_area = min_area
        self.records: List[Tuple[int, Dict]] = [
            (t, r) for t, path in enumerate(self.tar_paths) for r in index_tar(path)
        ]
        self._handles: Dict[int, object] = {}
        self._pid = os.getpid()

    def __len__(self) -> int:
        return len(self.records)

    def __getstate__(self):
        # Open files are not sent to the workers (they cannot be pickled with the spawn /
        # forkserver start methods): each process opens its own.
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def _read(self, tar_index: int, span: Sequence[int]) -> bytes:
        if self._pid != os.getpid():  # forked DataLoader worker: never share a file handle
            self._handles, self._pid = {}, os.getpid()
        handle = self._handles.get(tar_index)
        if handle is None:
            handle = self._handles[tar_index] = open(self.tar_paths[tar_index], "rb")
        handle.seek(span[0])
        return handle.read(span[1])

    def __getitem__(self, item: Item) -> TrainSample:
        index, k, seed = item
        tar_index, record = self.records[index]
        rng = np.random.default_rng(seed)

        image = Image.open(io.BytesIO(self._read(tar_index, record["jpg"]))).convert("RGB")
        width, height = image.size
        image = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()
        annotations = json.loads(self._read(tar_index, record["json"]))["annotations"]

        runs_list: List[np.ndarray] = []
        points: List[Tuple[int, int]] = []
        for j in rng.permutation(len(annotations)):
            annotation = annotations[int(j)]
            segmentation = annotation["segmentation"]
            if list(segmentation["size"]) != [height, width]:
                raise ValueError(
                    f"[SA1BDataset]: {record['key']}: the mask size {segmentation['size']} "
                    f"differs from the image size {[height, width]}."
                )
            if self.min_area and annotation.get("area", 0) < self.min_area:
                continue
            runs = decode_rle_counts(segmentation["counts"])
            if runs[1::2].sum() == 0:
                continue
            runs_list.append(runs)
            points.append(sample_point_in_runs(rng, runs, height))
            if len(runs_list) == min(k, self.max_prompts):
                break
        if not runs_list:
            raise RuntimeError(f"[SA1BDataset]: {record['key']} has no usable segment.")

        prompts = torch.tensor(points, dtype=torch.float32)
        return TrainSample(
            sample=prepare_sample(self.foveator, image, prompts),
            mask_runs=runs_list,
            key=record["key"],
        )


# ---------------------------------------------------------------------------- steps


class StepSampler:
    """
    One optimizer step per iteration: `images_per_step` distinct images, each with its K and its
    seed. An epoch is a random permutation of the images (the last incomplete step is dropped).
    Deterministic given (seed, epoch); `start_step` skips the first steps, to resume a run.
    """

    def __init__(
        self,
        num_images: int,
        images_per_step: int,
        max_prompts: int,
        seed: int = 0,
        indices: Optional[Sequence[int]] = None,
    ):
        self.indices = np.arange(num_images) if indices is None else np.asarray(indices)
        if images_per_step < 1 or len(self.indices) < images_per_step:
            raise ValueError("[StepSampler]: need at least images_per_step images.")
        self.images_per_step = images_per_step
        self.max_prompts = max_prompts
        self.seed = seed
        self.epoch = 0
        self.start_step = 0

    def __len__(self) -> int:
        return len(self.indices) // self.images_per_step

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        order = rng.permutation(self.indices)
        n = len(order)
        ks = sample_num_prompts(rng, self.max_prompts, size=n)
        seeds = rng.integers(2**31, size=n)
        for s in range(self.start_step, len(self)):
            sl = slice(s * self.images_per_step, (s + 1) * self.images_per_step)
            yield [(int(order[i]), int(ks[i]), int(seeds[i])) for i in range(n)[sl]]
        self.start_step = 0


def validation_items(indices: Sequence[int], max_prompts: int, seed: int = 0) -> List[Item]:
    """
    Fixed items for the validation: the images `indices`, each with a K drawn like in training
    (P(K) ~ 1 / K) and a fixed seed for the segments and prompts. Always the same for the same
    arguments, so the validation numbers of different runs and steps are comparable.
    """
    rng = np.random.default_rng(seed)
    ks = sample_num_prompts(rng, max_prompts, size=len(indices))
    seeds = rng.integers(2**31, size=len(indices))
    return [(int(i), int(k), int(s)) for i, k, s in zip(indices, ks, seeds)]


@dataclass
class TrainBatch:
    model_batch: ModelBatch
    mask_runs: List[List[np.ndarray]]  # per image, its K run-length arrays
    keys: List[str]


@dataclass
class TrainStep:
    micro_batches: List[TrainBatch]
    num_images: int


class StepCollator:
    """
    Groups the images of a step into micro-batches whose padded size, images x Kmax x Nmax, stays
    under `budget` (a micro-batch has at least one image), sorting by (K, N) so that the padding
    is small. The memory is dominated by the (K, 3, N, 16, 16) logits of every image.
    """

    def __init__(self, budget: int = 2_000_000, max_images: int = 64):
        self.budget = budget
        self.max_images = max_images

    def __call__(self, items: Sequence[TrainSample]) -> TrainStep:
        order = sorted(
            range(len(items)),
            key=lambda i: (len(items[i].mask_runs), items[i].sample.tokens.shape[0]),
        )
        groups: List[List[int]] = []
        current: List[int] = []
        k_max = n_max = 0
        for i in order:
            k = len(items[i].mask_runs)
            n = items[i].sample.tokens.shape[0]
            new_k, new_n = max(k_max, k), max(n_max, n)
            if current and (
                (len(current) + 1) * new_k * new_n > self.budget
                or len(current) >= self.max_images
            ):
                groups.append(current)
                current, new_k, new_n = [], k, n
            current.append(i)
            k_max, n_max = new_k, new_n
        groups.append(current)

        micro = [
            TrainBatch(
                model_batch=collate([items[i].sample for i in g]),
                mask_runs=[items[i].mask_runs for i in g],
                keys=[items[i].key for i in g],
            )
            for g in groups
        ]
        return TrainStep(micro_batches=micro, num_images=len(items))


def batch_targets(
    foveator: Foveator, batch: TrainBatch, device: torch.device, plane_chunk: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Targets (B, Kmax, Nmax, T, T) and pixel weights (B, Nmax, T, T) of a micro-batch, on `device`."""
    targets, weights = [], []
    for runs_list, leaves, metadata in zip(
        batch.mask_runs, batch.model_batch.leaves, batch.model_batch.metadata
    ):
        masks = runs_to_masks(runs_list, metadata.height, metadata.width, device)
        target, weight = build_targets(foveator, masks, leaves, metadata, plane_chunk)
        targets.append(target)
        weights.append(weight)
    return collate_targets(targets, weights)
