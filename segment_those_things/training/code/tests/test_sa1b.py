"""
Tests of `training/sa1b.py` on a small synthetic shard (a real tar with jpg + json + COCO RLE).
"""

import numpy as np
import pytest
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from segment_those_things.training.code.core.sa1b import (
    SA1BDataset,
    StepCollator,
    StepSampler,
    batch_targets,
    decode_rle_counts,
    validation_items,
    index_tar,
    runs_to_mask,
    sample_num_prompts,
    sample_point_in_runs,
)
from segment_those_things.training.code.core.targets import build_targets

from synth import H, W, make_shard, mask_to_runs, rectangle, runs_to_string  # noqa: E402


# ------------------------------------------------------------------------------- RLE


@pytest.mark.parametrize("seed", range(5))
def test_rle_roundtrip_on_random_masks(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((H, W)) > rng.random()
    runs = decode_rle_counts(runs_to_string(mask_to_runs(mask)))
    assert np.array_equal(runs, mask_to_runs(mask))
    assert np.array_equal(runs_to_mask(torch.from_numpy(runs), H, W).numpy(), mask)


@pytest.mark.parametrize("mask", [np.zeros((H, W), bool), np.ones((H, W), bool), rectangle(0, 5, 0, 7)])
def test_rle_edge_masks(mask):
    runs = decode_rle_counts(runs_to_string(mask_to_runs(mask)))
    assert np.array_equal(runs_to_mask(torch.from_numpy(runs), H, W).numpy(), mask)


def test_rle_agrees_with_pycocotools():
    mask_util = pytest.importorskip("pycocotools.mask")
    rng = np.random.default_rng(1)
    mask = rng.random((H, W)) > 0.6
    encoded = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    runs = decode_rle_counts(encoded["counts"])
    assert np.array_equal(runs_to_mask(torch.from_numpy(runs), H, W).numpy(), mask)


def test_uncompressed_counts_and_wrong_size():
    mask = rectangle(10, 20, 30, 50)
    runs = mask_to_runs(mask)
    assert np.array_equal(decode_rle_counts(runs), runs)
    with pytest.raises(ValueError):
        runs_to_mask(torch.tensor(runs), H, W + 1)


# --------------------------------------------------------------------------- sampling


def test_point_is_inside_the_mask_and_covers_it():
    mask = rectangle(10, 12, 20, 22)  # 4 pixels
    runs = np.asarray(mask_to_runs(mask))
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        x, y = sample_point_in_runs(rng, runs, H)
        assert mask[y, x]
        seen.add((x, y))
    assert len(seen) == 4
    with pytest.raises(ValueError):
        sample_point_in_runs(rng, np.asarray([H * W]), H)


def test_num_prompts_log_uniform():
    rng = np.random.default_rng(0)
    ks = sample_num_prompts(rng, 100, size=200_000)
    assert ks.min() == 1 and ks.max() == 100
    counts = np.bincount(ks, minlength=101)
    assert counts[1] / counts[2] == pytest.approx(2.0, rel=0.1)
    assert counts[10] / counts[100] == pytest.approx(10.0, rel=0.25)


# ------------------------------------------------------------------------- the shard


@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    path = tmp_path_factory.mktemp("sa1b") / "sa_000001.tar"
    return str(path), make_shard(path, num_images=3)


def test_index_is_cached_and_complete(shard):
    path, _ = shard
    first = index_tar(path)
    assert [r["key"] for r in first] == ["sa_1", "sa_2", "sa_3"]
    assert index_tar(path) == first  # read back from <tar>.index.json


def make_dataset(path):
    return SA1BDataset([path], Foveator(rho=0.3), max_prompts=100)


def test_item_prompts_lie_inside_their_masks(shard):
    path, _ = shard
    dataset = make_dataset(path)
    item = dataset[(1, 4, 123)]
    assert len(item.mask_runs) == 4 and item.sample.prompts.shape == (4, 2)
    metadata = item.sample.metadata
    for runs, prompt in zip(item.mask_runs, item.sample.prompts):
        mask = runs_to_mask(runs, H, W)
        # normalize_prompts: (x + pad_left) / Wp, (y + pad_top) / Hp  ->  back to pixels
        x = round(float(prompt[0]) * metadata.padded_width - metadata.pad_left)
        y = round(float(prompt[1]) * metadata.padded_height - metadata.pad_top)
        assert mask[y, x]


def test_k_is_clipped_to_the_available_segments_and_empty_masks_skipped(shard):
    path, _ = shard
    item = make_dataset(path)[(0, 50, 1)]
    assert len(item.mask_runs) == 6  # 7 annotations, one is empty
    assert all(int(r[1::2].sum()) > 0 for r in item.mask_runs)


def test_items_are_deterministic_in_the_seed(shard):
    path, _ = shard
    dataset = make_dataset(path)
    a, b, c = dataset[(2, 3, 7)], dataset[(2, 3, 7)], dataset[(2, 3, 8)]
    assert torch.equal(a.sample.prompts, b.sample.prompts)
    assert all(np.array_equal(x, y) for x, y in zip(a.mask_runs, b.mask_runs))
    assert not torch.equal(a.sample.prompts, c.sample.prompts)


# -------------------------------------------------------------------- steps and targets


def test_step_sampler_epochs_and_resume():
    sampler = StepSampler(100, images_per_step=8, max_prompts=100, seed=3)
    steps = list(sampler)
    assert len(steps) == len(sampler) == 12
    flat = [i for s in steps for i, _, _ in s]
    assert len(set(flat)) == 96  # distinct images, last incomplete step dropped
    assert all(1 <= k <= 100 for s in steps for _, k, _ in s)
    assert steps == list(StepSampler(100, 8, 100, seed=3))  # reproducible
    sampler.epoch = 1
    assert list(sampler) != steps
    resumed = StepSampler(100, 8, 100, seed=3)
    resumed.start_step = 5
    assert list(resumed) == steps[5:]
    assert resumed.start_step == 0
    with pytest.raises(ValueError):
        StepSampler(4, 8, 100)


def test_validation_items_are_fixed_and_follow_the_training_distribution_of_k():
    items = validation_items(list(range(2000)), max_prompts=100, seed=4)
    assert items == validation_items(list(range(2000)), max_prompts=100, seed=4)
    assert items != validation_items(list(range(2000)), max_prompts=100, seed=5)
    ks = np.array([k for _, k, _ in items])
    assert ks.min() == 1 and ks.max() <= 100 and 15 < ks.mean() < 24  # E[K] ~ 19.3
    assert [i for i, _, _ in items] == list(range(2000))


def test_collator_respects_the_budget_and_keeps_every_image_once(shard):
    path, _ = shard
    dataset = make_dataset(path)
    items = [dataset[(i, k, 10 + i)] for i, k in [(0, 1), (1, 6), (2, 3), (0, 6), (1, 1), (2, 2)]]
    sizes = [(len(t.mask_runs), t.sample.tokens.shape[0]) for t in items]
    budget = 2 * 6 * max(n for _, n in sizes)  # room for about two of the biggest
    step = StepCollator(budget=budget, max_images=64)(items)
    assert step.num_images == 6 and len(step.micro_batches) > 1
    assert sorted(k for m in step.micro_batches for k in m.keys) == sorted(t.key for t in items)
    for micro in step.micro_batches:
        mb = micro.model_batch
        b, n_max = mb.tokens.shape[:2]
        assert b == 1 or b * mb.prompts.shape[1] * n_max <= budget
    one = StepCollator(budget=10**9, max_images=64)(items)
    assert len(one.micro_batches) == 1
    capped = StepCollator(budget=10**9, max_images=2)(items)
    assert [len(m.keys) for m in capped.micro_batches] == [2, 2, 2]


def test_batch_targets_match_build_targets_on_the_dense_masks(shard):
    path, _ = shard
    dataset = make_dataset(path)
    items = [dataset[(0, 5, 1)], dataset[(1, 2, 2)]]
    step = StepCollator(budget=10**9)(items)
    (micro,) = step.micro_batches
    target, weight = batch_targets(dataset.foveator, micro, torch.device("cpu"))
    mb = micro.model_batch
    assert target.shape[:3] == (2, mb.prompts.shape[1], mb.tokens.shape[1])
    assert weight.shape[:2] == (2, mb.tokens.shape[1])
    for item in items:
        b = micro.keys.index(item.key)  # the collator sorts the images by (K, N)
        masks = torch.stack([runs_to_mask(r, H, W) for r in item.mask_runs])
        ref_t, ref_w = build_targets(dataset.foveator, masks, item.sample.leaves, item.sample.metadata)
        k, n = ref_t.shape[:2]
        assert torch.equal(target[b, :k, :n], ref_t) and torch.equal(weight[b, :n], ref_w)
        assert (target[b, k:] == 0).all() and (weight[b, n:] == 0).all()
        # the weight is consistent with the validity mask of the model batch
        assert torch.equal(weight[b, :n].flatten(1).any(1), mb.valid_token_mask[b, :n])


def test_compressed_shard_is_refused_even_with_a_stale_index(tmp_path):
    """SA-1B shards are gzip files named .tar: offsets in them would point to garbage."""
    import gzip
    import json
    import shutil

    plain = tmp_path / "plain.tar"
    make_shard(plain, num_images=2)
    packed = tmp_path / "sa_000000.tar"
    with open(plain, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)
    (tmp_path / "sa_000000.tar.index.json").write_text(json.dumps(index_tar(str(plain))))
    with pytest.raises(ValueError, match="compressed"):
        index_tar(str(packed))
    with pytest.raises(ValueError, match="compressed"):
        SA1BDataset([str(packed)], Foveator(rho=0.3))


def test_every_indexed_image_starts_with_the_jpeg_marker(shard):
    path, _ = shard
    with open(path, "rb") as f:
        for record in index_tar(path):
            f.seek(record["jpg"][0])
            assert f.read(2) == bytes([0xFF, 0xD8])


def test_masks_travel_as_numpy_arrays_and_workers_deliver_a_step(shard, monkeypatch):
    """Tensors cross the DataLoader worker boundary through file descriptors, one each: the K
    masks of every image must not be tensors, or a step of 32 images x 100 prompts exhausts
    the limit of open files on the cluster."""
    # Spawned workers on the local Windows Anaconda hit a duplicate OpenMP runtime (not on Linux).
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "TRUE")
    path, _ = shard
    dataset = make_dataset(path)
    item = dataset[(0, 6, 3)]
    assert all(isinstance(r, np.ndarray) for r in item.mask_runs)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=[[(0, 6, 1), (1, 3, 2), (2, 5, 3)]],
        collate_fn=StepCollator(budget=10**9), num_workers=2,
    )
    (step,) = list(loader)
    (micro,) = step.micro_batches
    assert step.num_images == 3
    assert all(isinstance(r, np.ndarray) for runs in micro.mask_runs for r in runs)
    target, weight = batch_targets(dataset.foveator, micro, torch.device("cpu"))
    assert target.shape[0] == 3 and torch.isfinite(target).all()
