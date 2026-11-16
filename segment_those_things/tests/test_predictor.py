"""
Tests of the inference wrapper (`predictor.py`). Random weights: only the plumbing is tested.

    python -m pytest segment_those_things/tests/test_predictor.py -v     (from the workspace root)

The geometry and the prompts are recomputed here with the explicit formulas of the
specification, independently of the predictor, and fed to the same model. Absolute
tolerance 1e-4 (float32, same operations: the difference is at most a few ulp).
"""

import pytest
import torch

from segment_those_things.adaptive_multi_foveation import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Foveator,
)
from segment_those_things.predictor import SegmentThoseThingsPredictor
from segment_those_things.tests.helpers import build_small_model

ATOL = 1e-4


@pytest.fixture(scope="module")
def predictor():
    return SegmentThoseThingsPredictor(build_small_model(), Foveator(rho=0.1))


@pytest.fixture(scope="module")
def image():
    ys, xs = torch.meshgrid(torch.arange(400), torch.arange(600), indexing="ij")
    return torch.stack([xs * 255 // 599, ys * 255 // 399, (xs + ys) % 256]).byte()


@pytest.mark.parametrize("prompts", [[(150.0, 200.0)], [(5.0, 3.0), (590.0, 395.0), (300.5, 200.25)]])
def test_output_shapes(predictor, image, prompts):
    prediction = predictor.get_prediction(image, prompts)
    n = prediction.foveation.leaves.shape[0]
    assert prediction.mask_logits.shape == (len(prompts), 3, n, 16, 16)
    assert prediction.iou_scores.shape == (len(prompts), 3)
    assert prediction.foveation.tokens.shape[0] == n
    assert torch.isfinite(prediction.mask_logits).all() and torch.isfinite(prediction.iou_scores).all()
    assert not prediction.mask_logits.requires_grad


def test_matches_explicit_formulas(predictor, image):
    prompts = [(5.0, 3.0), (590.0, 395.0), (300.5, 200.25)]
    prediction = predictor.get_prediction(image, prompts)
    foveation, meta = prediction.foveation, prediction.foveation.metadata

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    tokens = (foveation.tokens - mean) / std
    geometry = torch.tensor(
        [
            [(x + s / 2) / meta.padded_width, (y + s / 2) / meta.padded_height, float(torch.log2(torch.tensor(s / 16)))]
            for x, y, s in foveation.leaves.tolist()
        ]
    )
    normalized = torch.tensor(
        [[(px + meta.pad_left) / meta.padded_width, (py + meta.pad_top) / meta.padded_height] for px, py in prompts]
    )
    with torch.no_grad():
        logits, iou = predictor.model(
            tokens[None],
            geometry[None],
            normalized[None],
            foveation.valid_mask[None],
            torch.ones(1, len(prompts), dtype=torch.bool),
        )
    torch.testing.assert_close(prediction.mask_logits, logits[0], rtol=0, atol=ATOL)
    torch.testing.assert_close(prediction.iou_scores, iou[0], rtol=0, atol=ATOL)


def test_prompt_formats_and_image_types_agree(predictor, image):
    prompts = [(150.0, 200.0), (500.0, 90.0)]
    reference = predictor.get_prediction(image, prompts)
    as_tensor = predictor.get_prediction(image, torch.tensor(prompts))
    as_float = predictor.get_prediction(image.float() / 255.0, prompts)
    for other in (as_tensor, as_float):
        torch.testing.assert_close(other.mask_logits, reference.mask_logits, rtol=0, atol=ATOL)
        torch.testing.assert_close(other.iou_scores, reference.iou_scores, rtol=0, atol=ATOL)


def test_reconstruction_of_a_selected_candidate(predictor, image):
    # What the demo does: argmax IoU, then Foveator.reconstruct with the returned leaves.
    prediction = predictor.get_prediction(image, [(150.0, 200.0)])
    best = prediction.iou_scores[0].argmax()
    logits = prediction.mask_logits[0, best].unsqueeze(1)  # (N, 1, 16, 16)
    mask = predictor.foveator.reconstruct(logits, prediction.foveation.leaves, prediction.foveation.metadata)
    assert mask.shape == (1, 400, 600)


@pytest.mark.parametrize(
    "prompts",
    [[], [(600.0, 10.0)], [(10.0, -1.0)], [(float("nan"), 1.0)]],
    ids=["no-prompts", "x-outside", "y-outside", "nan"],
)
def test_invalid_prompts_are_rejected(predictor, image, prompts):
    with pytest.raises(ValueError):
        predictor.get_prediction(image, prompts)


def test_invalid_images_are_rejected(predictor, image):
    with pytest.raises(ValueError):
        predictor.get_prediction(image.permute(1, 2, 0), [(10.0, 10.0)])  # (H, W, 3)
    with pytest.raises(ValueError):
        predictor.get_prediction(image[:2], [(10.0, 10.0)])
