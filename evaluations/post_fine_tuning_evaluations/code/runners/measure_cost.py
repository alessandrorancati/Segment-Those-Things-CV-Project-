"""
Computational cost: latency (ms) and GFLOPs, as the authors of STT report them (Table 2 of their paper), but as a
function of the number of prompts K. No mIoU here: only cost.

    # 1. one real image with at least 16 annotations; K = 1 ... 16 prompts on 16 different segments; every model
    python -m runners.measure_cost single --root EVAL_DATA --out cost_single.jsonl --models stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s ours-v1=v1:0.2 ours-v2=v2:0.2
    # 2. our models on images of many resolutions, K = 1 ... 16 prompts at random positions
    python -m runners.measure_cost resolutions --out cost_resolutions.jsonl --models ours-v1=v1:0.2 ours-v2=v2:0.2

What is measured, the same way for every model:

- the model is split in two phases: ENCODE (image encoder) and DECODE (prompt encoder + mask decoder). GFLOPs are
  counted per phase with torch's FlopCounterMode: matrix multiplications, convolutions and attention, 2 FLOPs per
  multiply-add, like the formulas of Kaplan et al. that STT uses; non-linearities, norms and biases are not counted;
- `forward_ms`: encode + decode on inputs that are already prepared (the table of STT excludes pre-processing);
  `total_ms`: the same plus the preparation of the inputs (resize and padding for SAM, foveation for STT, the
  multi-foveal quadtree for ours). The reconstruction of the mask at full resolution is in neither;
- latency = median of `repeats` runs after `warmup` runs, with a device synchronization before and after;
- one precision for all the models (`--precision fp32`, default, with TF32 off; or `bf16`);
- STT-B takes one prompt: with K prompts it is run once per prompt, in two ways. `seq`: K runs one after the other
  (batch of 1 each); `batch`: the K foveations stacked in ONE batch of K sequences of 172 tokens, the best case for
  STT on a GPU. GFLOPs are the same (about K times one run); latency is not. SAM, MobileSAM and EfficientSAM encode the
  image once and decode the K prompts in one call;
- ours: one pass with K prompts on the multi-foveal tokens of the whole image. The weights do not change the cost, so
  the models can be built untrained: `NAME=v1:RHO` or `NAME=v2:RHO`. N, the number of tokens,
  depends on the size of the image, on rho and on where the prompts are: it is recorded.

Latency needs the GPU; GFLOPs are the same on any device. A CPU run is only good for GFLOPs.
"""

import argparse
import contextlib
import json
import os
import platform
import random
import statistics
import time
from typing import Dict, List, Optional, Sequence

import numpy as np  # before torch: OMP error on some Anaconda setups
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

KMAX = 16
RESOLUTIONS = ("256x256", "640x480", "1280x720", "1920x1080", "2400x1658", "4032x3024", "5184x3456")  # W x H


# --------------------------------------------------------------------------------------------- measuring tools
def set_precision(precision: str) -> None:
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False  # strict fp32 unless bf16 is asked for


def precision_context(precision: str, device: torch.device):
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_ms(fn, device: torch.device, warmup: int = 3, repeats: int = 10) -> Dict[str, float]:
    """Wall-clock time of fn() in ms, synchronizing the device before and after each run."""
    for _ in range(warmup):
        fn()
    synchronize(device)
    times = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        times.append(1000.0 * (time.perf_counter() - start))
    return {
        "median": statistics.median(times), "mean": statistics.fmean(times),
        "std": statistics.pstdev(times), "min": min(times), "max": max(times),
    }

#we are using the following function to count Gflops
def count_gflops(fn) -> float:
    """
    GFLOPs of the matrix multiplications, convolutions and attention executed by fn() (2 per multiply-add).
    It runs with gradients enabled on purpose: torch.nn.MultiheadAttention (STT and ours use it) takes a fused
    inference path under no_grad that the counter does not see, and would be counted without its projections and
    attention; with gradients enabled it runs as the explicit linear + attention operations, which are counted.
    The operations are the same, so is the count of the mathematics; only the latency runs use the fused path.
    For the same reason the attention is forced through the explicit (math) implementation of
    scaled_dot_product_attention: the fused CPU kernels are not known to the counter, the CUDA ones are, and the count
    must not depend on where it runs.
    """
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops() / 1e9


# --------------------------------------------------------------------------------------------- the models
#main models definition --> then to be inherited from various different models
class CostModel:
    """prepare(image, points) -> inputs on the device; encode(prepared) -> features; decode(prepared, features)."""

    name = ""
    mode = ""

    def tokens(self, prepared) -> Optional[int]:
        return None


class SttCost(CostModel):
    """STT-B. mode 'seq': one chunk per prompt (K runs of batch 1); 'batch': one chunk with the K foveations stacked."""

    def __init__(self, predictor, device: torch.device, mode: str):
        self.predictor, self.device, self.mode, self.name = predictor, device, mode, "stt-b"

    @torch.no_grad()
    def prepare(self, image: np.ndarray, points):
        from segment_this_thing.utils import get_centered_crop, get_crop_bounds, get_imagenet_mean, get_imagenet_std

        foveator, device = self.predictor.foveator, self.device
        picture = torch.from_numpy(np.ascontiguousarray(image)).to(device)
        size = torch.tensor(picture.shape[1::-1], device=device)
        mean = 255.0 * get_imagenet_mean(device).view(3, 1, 1)
        std = 255.0 * get_imagenet_std(device).view(3, 1, 1)
        chunks = []
        for x, y in points:  # the same steps as SegmentThisThingPredictor.get_prediction, up to the model call
            bounds = get_crop_bounds(torch.tensor([int(x), int(y)], device=device), foveator.get_pattern_bounds_size())
            crop = get_centered_crop(picture, bounds.to(device))
            valid = foveator.get_in_bounds_tokens(size, bounds.to(device)).unsqueeze(0)
            tokens = foveator.extract_foveated_image(crop.permute(2, 0, 1).to(device))
            chunks.append(((tokens.unsqueeze(0) - mean) / std, valid))
        if self.mode == "batch":
            chunks = [(torch.cat([t for t, _ in chunks]), torch.cat([v for _, v in chunks]))]
        return chunks

    def encode(self, prepared):
        return [self.predictor.model.image_encoder(t, v) for t, v in prepared]

    def decode(self, prepared, encoded):
        return [self.predictor.model.mask_decoder(f, r, v) for (_, v), (f, r) in zip(prepared, encoded)]

    def tokens(self, prepared) -> int:
        return int(prepared[0][0].shape[1])


class SamCost(CostModel):
    """SAM-B and MobileSAM: the image encoder once, the K prompts decoded in one call."""

    def __init__(self, predictor, device: torch.device, name: str):
        self.sam, self.device, self.name = predictor.model, device, name
        self.transform_cls = None

    @torch.no_grad()
    def prepare(self, image: np.ndarray, points):
        if self.transform_cls is None:  # ResizeLongestSide of the package the model comes from
            module = type(self.sam).__module__.split(".")[0]
            self.transform_cls = __import__(f"{module}.utils.transforms", fromlist=["ResizeLongestSide"]).ResizeLongestSide
        transform = self.transform_cls(self.sam.image_encoder.img_size)
        resized = transform.apply_image(np.ascontiguousarray(image))
        x = torch.as_tensor(resized, device=self.device).permute(2, 0, 1).contiguous()[None]
        x = self.sam.preprocess(x.float())  # normalization and padding to 1024 x 1024
        coords = transform.apply_coords(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), image.shape[:2])
        coords = torch.as_tensor(coords, dtype=torch.float, device=self.device)
        labels = torch.ones(coords.shape[:2], dtype=torch.int, device=self.device)
        return x, coords, labels

    def encode(self, prepared):
        return self.sam.image_encoder(prepared[0])

    def decode(self, prepared, encoded):
        _, coords, labels = prepared
        sparse, dense = self.sam.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        return self.sam.mask_decoder(
            image_embeddings=encoded, image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=True,
        )

    def tokens(self, prepared) -> int:
        return (self.sam.image_encoder.img_size // 16) ** 2


class EfficientSamCost(CostModel):
    """EfficientSAM: image encoded once (it resizes to 1024 and normalizes by itself), K prompts as K queries."""

    def __init__(self, model, device: torch.device, name: str):
        self.model, self.device, self.name = model, device, name

    @torch.no_grad()
    def prepare(self, image: np.ndarray, points):
        x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().div(255).to(self.device)
        xy = torch.tensor(np.asarray(points, dtype=np.float32), device=self.device).view(1, -1, 1, 2)
        return x, xy, torch.ones(xy.shape[:3], device=self.device), image.shape[0], image.shape[1]

    def encode(self, prepared):
        return self.model.get_image_embeddings(prepared[0])

    def decode(self, prepared, encoded):
        _, xy, labels, height, width = prepared
        return self.model.predict_masks(encoded, xy, labels, True, height, width)  # low-resolution masks

    def tokens(self, prepared) -> int:
        return (self.model.image_encoder.img_size // 16) ** 2


class OursCost(CostModel):
    """Our model: the multi-foveal tokens of the whole image and K prompts in one pass."""

    def __init__(self, predictor, device: torch.device, name: str):
        self.predictor, self.device, self.name = predictor, device, name
        self.rho = float(predictor.foveator.rho)

    @torch.no_grad()
    def prepare(self, image: np.ndarray, points):
        picture = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(self.device)
        inputs, _ = self.predictor.prepare_inputs(picture, [(float(x), float(y)) for x, y in points])
        return inputs

    def encode(self, prepared):
        tokens, geometry, _, valid_tokens, _ = prepared
        return self.predictor.model.image_encoder(tokens, geometry, valid_tokens)

    def decode(self, prepared, encoded):
        _, geometry, prompts, valid_tokens, valid_prompts = prepared
        features, registers = encoded
        return self.predictor.model.mask_decoder(features, registers, geometry, prompts, valid_tokens, valid_prompts)

    def tokens(self, prepared) -> int:
        return int(prepared[0].shape[1])


def build_ours(variant: str, rho: float, device: torch.device, name: str) -> OursCost:
    """Our model built from its architecture, with untrained weights (the cost does not depend on them)."""
    from wrappers.ours_wrapper import MODELS, Foveator, SegmentThoseThingsPredictor

    flags = {"v1": {}, "v2": dict(decoder_prompt_as_token=True, decoder_per_prompt_decoding=True,
                                  decoder_shared_mlp_position=True)}[variant]
    model = MODELS["b"](**flags).to(device).eval()
    return OursCost(SegmentThoseThingsPredictor(model, Foveator(rho=rho)), device, name)


def build_ours_from_run(run_dir: str, device: torch.device, name: str) -> OursCost:
    """Our model as the config.json of a training run describes it (size, variant flags, rho); untrained weights."""
    from wrappers.ours_wrapper import MODELS, Foveator, SegmentThoseThingsPredictor

    with open(os.path.join(os.path.expanduser(run_dir), "config.json"), encoding="utf8") as f:
        cfg = json.load(f)
    model = MODELS[cfg["model"]](
        decoder_prompt_as_token=cfg.get("prompt_as_token", False),
        decoder_per_prompt_decoding=cfg.get("per_prompt_decoding", False),
        decoder_shared_mlp_position=cfg.get("shared_mlp_position", False),
    ).to(device).eval()
    return OursCost(SegmentThoseThingsPredictor(model, Foveator(rho=cfg["rho"])), device, name)


def build_cost_models(spec: str, device: torch.device) -> List[CostModel]:
    """A model name of baselines_wrapper.py (STT-B gives two entries, seq and batch), NAME=v1:RHO / NAME=v2:RHO, or
    NAME=run:DIR (the config.json of a training run)."""
    if "=" in spec:
        name, _, rest = spec.partition("=")
        variant, _, rho = rest.partition(":")
        if variant == "run":  # NAME=run:DIR: variant, size and rho read from the config.json of a training run
            return [build_ours_from_run(rho, device, name)]
        return [build_ours(variant, float(rho), device, name)]
    from wrappers.baselines_wrapper import load_baseline

    wrapper = load_baseline(spec, device)
    if spec == "stt-b":
        return [SttCost(wrapper.predictor, device, "seq"), SttCost(wrapper.predictor, device, "batch")]
    if spec in ("sam-b", "mobile-sam"):
        return [SamCost(wrapper.predictor, device, spec)]
    return [EfficientSamCost(wrapper.model, device, spec)]


# --------------------------------------------------------------------------------------------- one measurement
def measure(model: CostModel, image: np.ndarray, points: Sequence, device: torch.device, precision: str,
            warmup: int, repeats: int, gflops_only: bool = False) -> dict:
    """Latency and GFLOPs of ONE configuration: this model, this image, these prompts."""
    prepared = model.prepare(image, points)
    with torch.no_grad(), precision_context(precision, device):
        encoded = model.encode(prepared)  # the decoder GFLOPs are counted on these features

    def forward():  # encode + decode on inputs that are already prepared
        with torch.no_grad(), precision_context(precision, device):
            return model.decode(prepared, model.encode(prepared))

    def total():  # the same plus the preparation of the inputs
        fresh = model.prepare(image, points)
        with torch.no_grad(), precision_context(precision, device):
            return model.decode(fresh, model.encode(fresh))

    encoder_gflops = count_gflops(lambda: _under(precision, device, lambda: model.encode(prepared)))
    decoder_gflops = count_gflops(lambda: _under(precision, device, lambda: model.decode(prepared, encoded)))
    if gflops_only:  # GFLOPs do not depend on the device: a CPU run can give them without the (meaningless) latency
        forward_ms = total_ms = {"median": None, "mean": None, "std": None}
    else:
        forward_ms = measure_ms(forward, device, warmup, repeats)
        total_ms = measure_ms(total, device, warmup, repeats)
    return {
        "model": model.name, "mode": model.mode, "k": len(points), "width": int(image.shape[1]),
        "height": int(image.shape[0]), "tokens": model.tokens(prepared),
        "forward_ms": forward_ms["median"], "forward_ms_mean": forward_ms["mean"], "forward_ms_std": forward_ms["std"],
        "total_ms": total_ms["median"], "total_ms_std": total_ms["std"],
        "gflops_encoder": encoder_gflops, "gflops_decoder": decoder_gflops,
        "gflops_total": encoder_gflops + decoder_gflops,
        "precision": precision, "device": _device_name(device), "repeats": repeats,
        "rho": getattr(model, "rho", None),  # ours only: the number of tokens depends on it
    }


def _ms(value) -> str:
    return "%8.1f" % value if value is not None else "       -"


def _under(precision, device, fn):
    with precision_context(precision, device):
        return fn()


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else f"cpu ({platform.processor() or 'cpu'})"


def read_records(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def aggregate(records: Sequence[dict], keys: Sequence[str], fields: Sequence[str]) -> Dict[tuple, dict]:
    """{key tuple: {field: mean, 'n': number of records}} grouping the records by the given keys."""
    groups: Dict[tuple, List[dict]] = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = {}
    for group, rows in groups.items():
        means = {}
        for f in fields:
            values = [r[f] for r in rows if r.get(f) is not None]  # a GFLOPs-only record has no latency
            means[f] = float(np.mean(values)) if values else None
        out[group] = {**means, "n": len(rows)}
    return out


# --------------------------------------------------------------------------------------------- the two experiments
def run_single(args, device) -> None:
    from stt_tools.dataset_loaders import load_dataset
    from utilities.eval_protocol import center_point
    from runners.run_multi_prompt import segment_order

    items = [i for i in load_dataset(args.image_dataset, args.root) if i.n_masks >= args.kmax]
    random.Random(args.seed).shuffle(items)
    for item in items:  # the first image of the shuffle that really has kmax non-empty segments
        image, masks = item.load()
        if len(masks) >= args.kmax:
            break
    else:
        raise SystemExit(f"no image of {args.image_dataset} with {args.kmax} segments")
    order = segment_order(args.image_dataset, item.name, len(masks), args.kmax, args.seed)
    points = [center_point(masks[i]) for i in order]  # 16 different segments; the first K are the prompts at K
    print(f"image {args.image_dataset}/{item.name} {image.shape[1]}x{image.shape[0]}, {len(masks)} segments", flush=True)
    done = {(r["model"], r["mode"], r["k"]) for r in read_records(args.out)}
    for spec in args.models:
        for model in build_cost_models(spec, device):
            for k in range(1, args.kmax + 1):
                if (model.name, model.mode, k) in done:
                    continue
                row = measure(model, image, points[:k], device, args.precision, args.warmup, args.repeats, args.gflops_only)
                row.update({"experiment": "single", "image": f"{args.image_dataset}/{item.name}"})
                with open(args.out, "a", encoding="utf8", newline="\n") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"  {model.name:>18} {model.mode:>5} K={k:2d}  {_ms(row['forward_ms'])} ms  "
                      f"{row['gflops_total']:9.1f} GFLOPs  tokens {row['tokens']}", flush=True)
            del model


def run_resolutions(args, device) -> None:
    done = {(r["model"], r["width"], r["height"], r["image_index"], r["k"]) for r in read_records(args.out)}
    for spec in args.models:
        for model in build_cost_models(spec, device):
            for resolution in args.resolutions:
                width, height = (int(v) for v in resolution.split("x"))
                for index in range(args.images):
                    image = np.random.default_rng([args.seed, width, height, index]).integers(
                        0, 256, (height, width, 3), dtype=np.uint8)  # the cost does not depend on the content
                    for k in range(1, args.kmax + 1):
                        if (model.name, width, height, index, k) in done:
                            continue
                        rng = np.random.default_rng([args.seed, width, height, index, k])
                        # pixel-index coordinates: 0 <= x <= W - 1 and 0 <= y <= H - 1 (the Foveator's contract)
                        points = np.stack([rng.uniform(0, width - 1, k), rng.uniform(0, height - 1, k)], axis=1)
                        row = measure(model, image, points, device, args.precision, args.warmup, args.repeats, args.gflops_only)
                        row.update({"experiment": "resolutions", "image_index": index})
                        with open(args.out, "a", encoding="utf8", newline="\n") as f:
                            f.write(json.dumps(row) + "\n")
                        print(f"  {model.name:>10} {resolution:>10} image {index} K={k:2d}  "
                              f"{_ms(row['forward_ms'])} ms  {row['gflops_total']:9.1f} GFLOPs  "
                              f"tokens {row['tokens']}", flush=True)
            del model


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["single", "resolutions"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--kmax", type=int, default=KMAX)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gflops-only", action="store_true", help="skip the latency (a CPU run: GFLOPs only)")
    parser.add_argument("--root", help="single: folder prepared by download_datasets.py")
    parser.add_argument("--image-dataset", default="ndispark", help="single: dataset the image is taken from")
    parser.add_argument("--resolutions", nargs="+", default=list(RESOLUTIONS), help="resolutions: WxH list")
    parser.add_argument("--images", type=int, default=3, help="resolutions: random images per resolution")
    args = parser.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    set_precision(args.precision)
    print(f"device {_device_name(device)}, precision {args.precision}, torch {torch.__version__}", flush=True)
    {"single": run_single, "resolutions": run_resolutions}[args.experiment](args, device)


if __name__ == "__main__":
    main()
