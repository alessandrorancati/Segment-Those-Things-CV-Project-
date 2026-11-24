"""
Tests of `training/targets.py` against a brute-force reference: for every leaf and output pixel,
the fraction of positive pixels among the real pixels of the block, with plain loops.
"""

import pytest
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from segment_those_things.training.code.core.targets import build_targets, collate_targets

T = 16


def setup(height=100, width=150, k=2, seed=0, rho=0.3):
    g = torch.Generator().manual_seed(seed)
    foveator = Foveator(rho=rho)
    prompts = torch.rand(k, 2, generator=g) * torch.tensor([width - 1, height - 1])
    leaves, metadata = foveator.build_leaves((width, height), prompts)
    masks = torch.rand(k, height, width, generator=g) > 0.5
    return foveator, leaves, metadata, masks


def brute_force(masks, leaves, metadata):
    """(K, N, T, T) target and (N, T, T) weight, one block at a time."""
    k, n = masks.shape[0], len(leaves)
    target = torch.zeros(k, n, T, T)
    weight = torch.zeros(n, T, T)
    for i, (x, y, side) in enumerate(leaves.tolist()):
        s = side // T
        for u in range(T):
            for v in range(T):
                ys = range(y + u * s, y + (u + 1) * s)
                xs = range(x + v * s, x + (v + 1) * s)
                real = [
                    (yy - metadata.pad_top, xx - metadata.pad_left)
                    for yy in ys
                    for xx in xs
                    if 0 <= yy - metadata.pad_top < metadata.height
                    and 0 <= xx - metadata.pad_left < metadata.width
                ]
                if not real:
                    continue
                weight[i, u, v] = 1
                for j in range(k):
                    target[j, i, u, v] = sum(float(masks[j, a, b]) for a, b in real) / len(real)
    return target, weight


def test_matches_brute_force():
    foveator, leaves, metadata, masks = setup()
    assert metadata.pad_left + metadata.pad_top + metadata.pad_right + metadata.pad_bottom > 0
    target, weight = build_targets(foveator, masks, leaves, metadata)
    ref_target, ref_weight = brute_force(masks, leaves, metadata)
    assert torch.equal(weight, ref_weight)
    torch.testing.assert_close(target, ref_target, rtol=0, atol=1e-6)


def test_full_mask_is_one_wherever_there_is_a_target_even_on_the_border():
    foveator, leaves, metadata, _ = setup()
    masks = torch.ones(1, metadata.height, metadata.width, dtype=torch.bool)
    target, weight = build_targets(foveator, masks, leaves, metadata)
    assert (target[0][weight > 0] == 1).all()  # no dilution towards 0 by the padding
    assert (target[0][weight == 0] == 0).all()
    # Without the division the border blocks would be below 1: check there are some.
    assert ((weight > 0) & (weight < 1)).sum() == 0 and (weight == 0).any()


def test_empty_mask_is_zero():
    foveator, leaves, metadata, _ = setup()
    masks = torch.zeros(1, metadata.height, metadata.width, dtype=torch.bool)
    target, _ = build_targets(foveator, masks, leaves, metadata)
    assert (target == 0).all()


def test_values_in_unit_interval_and_float_masks_accepted():
    foveator, leaves, metadata, masks = setup()
    soft = masks.float() * 0.7
    target, weight = build_targets(foveator, soft, leaves, metadata)
    assert target.min() >= 0 and target.max() <= 1
    assert target[:, weight > 0].max() <= 0.7 + 1e-6


def test_weight_matches_the_validity_of_the_leaves():
    foveator, leaves, metadata, masks = setup()
    _, weight = build_targets(foveator, masks, leaves, metadata)
    assert torch.equal(weight.flatten(1).any(dim=1), foveator.get_in_bounds_tokens(leaves, metadata))


@pytest.mark.parametrize("chunk", [1, 2, 7])
def test_plane_chunk_does_not_change_the_result(chunk):
    foveator, leaves, metadata, masks = setup(k=5)
    ref = build_targets(foveator, masks, leaves, metadata, plane_chunk=16)
    out = build_targets(foveator, masks, leaves, metadata, plane_chunk=chunk)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


def test_planes_extraction_equals_image_extraction_for_three_channels():
    foveator, leaves, metadata, _ = setup()
    image = torch.rand(3, metadata.padded_height, metadata.padded_width)
    assert torch.equal(
        foveator.extract_foveated_planes(image, leaves),
        foveator.extract_foveated_image(image, leaves),
    )
    one = foveator.extract_foveated_planes(image[1:2], leaves)
    assert one.shape == (len(leaves), 1, T, T)
    assert torch.equal(one[:, 0], foveator.extract_foveated_image(image, leaves)[:, 1])


def test_validation_errors():
    foveator, leaves, metadata, masks = setup()
    with pytest.raises(ValueError):
        build_targets(foveator, masks[:, :-1], leaves, metadata)  # wrong size
    with pytest.raises(ValueError):
        build_targets(foveator, masks.to(torch.uint8) * 2, leaves, metadata)  # not 0/1
    with pytest.raises(ValueError):
        build_targets(foveator, masks[0], leaves, metadata)  # not (K, H, W)
    with pytest.raises(ValueError):
        build_targets(foveator, masks, leaves, metadata, plane_chunk=0)
    with pytest.raises(ValueError):
        foveator.extract_foveated_planes(torch.zeros(0, 64, 64), leaves)


def test_collate_targets_pads_with_zeros():
    a = (torch.ones(2, 3, T, T), torch.ones(3, T, T))
    b = (torch.ones(1, 5, T, T), torch.ones(5, T, T))
    target, weight = collate_targets([a[0], b[0]], [a[1], b[1]])
    assert target.shape == (2, 2, 5, T, T) and weight.shape == (2, 5, T, T)
    assert (target[0, :, 3:] == 0).all() and (weight[0, 3:] == 0).all()
    assert (target[1, 1:] == 0).all() and (target[1, 0] == 1).all()
    with pytest.raises(ValueError):
        collate_targets([a[0]], [b[1]])
