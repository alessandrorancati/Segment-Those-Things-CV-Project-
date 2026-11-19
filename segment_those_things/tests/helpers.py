"""
Helpers shared by the test files of this package (small model, tolerances, comparisons).

Tolerances are absolute, scaled by the largest reference magnitude when it exceeds 1:
float64 1e-9 and float32 1e-4 (the compared outputs differ only by summation order).
"""

import torch

from segment_those_things.model import SegmentThoseThings

TOLERANCE = {torch.float64: 1e-9, torch.float32: 1e-4}


def assert_close(actual, expected):
    scale = max(1.0, float(expected.abs().max())) if expected.numel() else 1.0
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=TOLERANCE[expected.dtype] * scale
    )


def build_small_model(**kwargs):
    """A small SegmentThoseThings (same structure as the builders, narrower), random weights."""
    torch.manual_seed(0)
    return SegmentThoseThings(
        num_registers=1,
        patch_size=16,
        encoder_depth=2,
        encoder_embedding_dim=48,
        encoder_num_heads=4,
        feature_dim=32,
        decoder_depth=2,
        decoder_num_heads=4,
        decoder_upsample_dim_reduction_rates=[2, 4, 8, 8],
        decoder_mask_head_hidden_dim=32,
        decoder_mask_head_depth=3,
        decoder_mlp_dim=64,
        decoder_iou_head_hidden_dim=32,
        **kwargs,
    ).eval()


def run(model, inputs):
    with torch.no_grad():
        return model(*inputs)


def assert_valid_outputs_close(actual, expected, valid_tokens, valid_prompts):
    """Compares logits where V_P[b, j] & V_T[b, i] and IoU scores where V_P[b, j]."""
    (logits_a, iou_a), (logits_e, iou_e) = actual, expected
    for b in range(valid_tokens.shape[0]):
        vp, vt = valid_prompts[b], valid_tokens[b]
        assert_close(logits_a[b][vp][:, :, vt], logits_e[b][vp][:, :, vt])
        assert_close(iou_a[b][vp], iou_e[b][vp])
