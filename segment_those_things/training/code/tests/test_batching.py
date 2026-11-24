"""
Tests of the training-side batch preparation (`training/batching.py`) on the real Foveator,
and of its agreement with the inference path (`predictor.py`):

    python -m pytest segment_those_things/training/code/tests -v          (from the workspace root)

Same conventions as tests/test_model.py (tolerances in tests/helpers.py): same model and
weights in eval(), no stochastic effects. Weights are random: nothing here measures quality.
"""

import copy

import pytest
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from segment_those_things.predictor import SegmentThoseThingsPredictor
from segment_those_things.tests.helpers import (
    assert_close,
    assert_valid_outputs_close,
    build_small_model,
    run,
)
from segment_those_things.training.code.core.batching import (
    collate,
    encode_leaf_geometry,
    normalize_prompts,
    prepare_sample,
    select_and_reconstruct,
)

@pytest.fixture(scope="module")
def small_model():
    return build_small_model()


# ------------------------------------------------- real Foveator: prepare, collate, rebuild


def _gradient_image(width, height):
    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack([xs * 255 // (width - 1), ys * 255 // (height - 1), (xs + ys) % 256]).byte()


@pytest.fixture(scope="module")
def foveated_batch():
    foveator = Foveator(rho=0.1)
    # Different sizes, N and K. The first image is padded on all sides (600 x 400 ->
    # 640 x 512) and has prompts next to the border, so some leaves are pure padding.
    cases = [
        (_gradient_image(600, 400), [(5.0, 3.0), (590.0, 395.0), (300.5, 200.25)]),
        (_gradient_image(256, 384), [(100.0, 200.0)]),
    ]
    samples = [prepare_sample(foveator, image, prompts) for image, prompts in cases]
    return foveator, cases, samples, collate(samples)


def test_prepared_geometry_and_prompts(foveated_batch):
    foveator, cases, samples, _ = foveated_batch
    for (image, prompts), sample in zip(cases, samples):
        meta = sample.metadata
        assert sample.tokens.dtype == sample.geometry.dtype == sample.prompts.dtype == torch.float32
        for (x, y, side), g in zip(sample.leaves.tolist()[:50], sample.geometry.tolist()):
            assert g[0] == pytest.approx((x + side / 2) / meta.padded_width)
            assert g[1] == pytest.approx((y + side / 2) / meta.padded_height)
            assert g[2] == pytest.approx({16: 0, 32: 1, 64: 2, 128: 3}[side])
        # Leaf centres lie strictly inside the padded canvas of their own image.
        assert ((sample.geometry[:, :2] > 0) & (sample.geometry[:, :2] < 1)).all()
        for (px, py), p in zip(prompts, sample.prompts.tolist()):
            assert p[0] == pytest.approx((px + meta.pad_left) / meta.padded_width)
            assert p[1] == pytest.approx((py + meta.pad_top) / meta.padded_height)
        # Offsets applied once: same result from the standalone helpers.
        assert torch.equal(sample.prompts, normalize_prompts(prompts, meta))
        assert torch.equal(sample.geometry, encode_leaf_geometry(sample.leaves, meta))


def test_collate_masks(foveated_batch):
    _, _, samples, batch = foveated_batch
    assert batch.num_tokens == [s.tokens.shape[0] for s in samples]
    assert batch.num_prompts == [3, 1]
    assert batch.num_tokens[0] != batch.num_tokens[1]
    n_max = max(batch.num_tokens)
    assert batch.tokens.shape == (2, n_max, 3, 16, 16)
    assert batch.geometry.shape == (2, n_max, 3) and batch.prompts.shape == (2, 3, 2)
    assert batch.valid_prompt_mask.tolist() == [[True, True, True], [True, False, False]]
    for b, sample in enumerate(samples):
        n = batch.num_tokens[b]
        # V_T = Foveator validity AND presence before the batch padding.
        assert torch.equal(batch.valid_token_mask[b, :n], sample.valid_mask)
        assert not batch.valid_token_mask[b, n:].any()
        assert (batch.geometry[b, n:] == 0).all()
        assert torch.equal(batch.leaves[b], sample.leaves)
    # Both kinds of invalid token are present: pure spatial padding and batch padding.
    assert (~samples[0].valid_mask).any()
    assert min(batch.num_tokens) < n_max
    for tensor in (batch.tokens, batch.geometry, batch.prompts):
        assert torch.isfinite(tensor).all()


def test_pipeline_selects_and_reconstructs(small_model, foveated_batch):
    foveator, cases, _, batch = foveated_batch
    logits, iou = run(small_model, batch.model_inputs())
    results = select_and_reconstruct(foveator, logits, iou, batch)
    assert len(results) == 2
    for b, ((image, prompts), (maps, candidate)) in enumerate(zip(cases, results)):
        k, n = len(prompts), batch.num_tokens[b]
        assert maps.shape == (k, image.shape[1], image.shape[2])  # original resolution
        assert torch.isfinite(maps).all()
        assert torch.equal(candidate, iou[b, :k].argmax(-1))
        for j in range(k):
            expected = foveator.reconstruct(
                logits[b, j, candidate[j], :n].unsqueeze(1), batch.leaves[b], batch.metadata[b]
            )
            assert torch.equal(maps[j], expected[0])


def test_isolation_with_spatial_and_batch_padding(foveated_batch):
    """Isolation on real data, separately for the two kinds of invalid token."""
    foveator, _, samples, batch = foveated_batch
    model = build_small_model().double()
    inputs = [t.double() if t.is_floating_point() else t for t in batch.model_inputs()]
    reference = run(model, inputs)

    present = torch.zeros_like(batch.valid_token_mask)
    for b, n in enumerate(batch.num_tokens):
        present[b, :n] = True
    spatial_padding = present & ~batch.valid_token_mask  # real leaves made of padding only
    batch_padding = ~present  # rows added by collate
    assert spatial_padding.any() and batch_padding.any()

    for rows in (spatial_padding, batch_padding):
        tokens, geometry = inputs[0].clone(), inputs[1].clone()
        tokens[rows] = 7.0
        geometry[rows] = -3.0
        changed = run(model, [tokens, geometry, *inputs[2:]])
        assert_valid_outputs_close(changed, reference, batch.valid_token_mask, batch.valid_prompt_mask)

    # Padded prompts of the second image (K_b = 1 < Kmax = 3).
    prompts = inputs[2].clone()
    prompts[~batch.valid_prompt_mask] = 123.0
    changed = run(model, [inputs[0], inputs[1], prompts, *inputs[3:]])
    assert_valid_outputs_close(changed, reference, batch.valid_token_mask, batch.valid_prompt_mask)


def test_batched_equals_single_image(foveated_batch):
    # Consequence of the isolation: the batch padding does not change a prediction.
    _, _, samples, batch = foveated_batch
    model = build_small_model().double()
    to_double = lambda ts: [t.double() if t.is_floating_point() else t for t in ts]  # noqa: E731
    logits, iou = run(model, to_double(batch.model_inputs()))
    for b, sample in enumerate(samples):
        single = collate([sample])
        single_logits, single_iou = run(model, to_double(single.model_inputs()))
        n, k = batch.num_tokens[b], batch.num_prompts[b]
        valid = sample.valid_mask
        assert_close(logits[b, :k, :, :n][:, :, valid], single_logits[0][:, :, valid])
        assert_close(iou[b, :k], single_iou[0])


def test_token_permutation_end_to_end(small_model, foveated_batch):
    # Permuting tokens, geometry, validity AND leaves gives the same reconstructed maps.
    foveator, _, samples, _ = foveated_batch
    sample = samples[0]
    perm = torch.randperm(sample.tokens.shape[0], generator=torch.Generator().manual_seed(9))
    permuted = copy.copy(sample)
    permuted.tokens, permuted.geometry = sample.tokens[perm], sample.geometry[perm]
    permuted.valid_mask, permuted.leaves = sample.valid_mask[perm], sample.leaves[perm]

    model = copy.deepcopy(small_model).double()
    outputs = []
    for s in (sample, permuted):
        batch = collate([s])
        inputs = [t.double() if t.is_floating_point() else t for t in batch.model_inputs()]
        logits, iou = run(model, inputs)
        outputs.append(select_and_reconstruct(foveator, logits, iou, batch)[0])
    assert torch.equal(outputs[0][1], outputs[1][1])
    # Padding-only leaves are cropped away by the Foveator, so the whole map must agree.
    assert_close(outputs[1][0], outputs[0][0])


def test_predictor_matches_training_pipeline(small_model, foveated_batch):
    """The inference path prepares its inputs on its own (no shared code with training):
    for one image it must give what the training pipeline gives for a batch of one."""
    foveator, cases, samples, _ = foveated_batch
    predictor = SegmentThoseThingsPredictor(small_model, foveator)
    for (image, prompts), sample in zip(cases, samples):
        batch = collate([sample])
        logits, iou = run(small_model, batch.model_inputs())
        prediction = predictor.get_prediction(image, prompts)
        assert_close(prediction.mask_logits, logits[0])
        assert_close(prediction.iou_scores, iou[0])
        assert torch.equal(prediction.foveation.leaves, sample.leaves)
