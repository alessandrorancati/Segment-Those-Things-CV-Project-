"""
The optional multi-frequency (sin / cos) encoding of the coordinates fed to the three new MLPs.
bands = 0 (the default) must leave the model exactly as it was.
"""

import math

import torch

from segment_those_things.model import fourier_features
from segment_those_things.tests.helpers import build_small_model

NEW_PREFIXES = ("image_encoder.pos_enc.", "mask_decoder.pos_enc.", "mask_decoder.prompt_encoder.")


def inputs(batch=2, tokens=5, prompts=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(batch, tokens, 3, 16, 16, generator=g),
        torch.rand(batch, tokens, 3, generator=g),
        torch.rand(batch, prompts, 2, generator=g),
        torch.ones(batch, tokens, dtype=torch.bool),
        torch.ones(batch, prompts, dtype=torch.bool),
    )


def test_fourier_features_values_shape_and_identity():
    x = torch.tensor([[0.25, 0.5, 3.0]])
    assert fourier_features(x, 2, 0) is x  # bands = 0: unchanged
    out = fourier_features(x, num_coords=2, bands=2)
    assert out.shape == (1, 3 + 2 * 2 * 2)
    assert torch.equal(out[..., :3], x)  # the raw coordinates are kept (the third is not expanded)
    s = math.sqrt(0.5)
    # coordinate 0.25: sin(pi/4), sin(pi/2), cos(pi/4), cos(pi/2)
    torch.testing.assert_close(out[0, 3:7], torch.tensor([s, 1.0, s, 0.0]), atol=1e-6, rtol=0)
    # coordinate 0.5: sin(pi/2), sin(pi), cos(pi/2), cos(pi)
    torch.testing.assert_close(out[0, 7:11], torch.tensor([1.0, 0.0, 0.0, -1.0]), atol=1e-6, rtol=0)


def test_nearby_positions_are_much_easier_to_tell_apart():
    """Two token centers 1/128 of the image apart: almost the same raw coordinate, clearly different features."""
    a, b = torch.tensor([[0.5, 0.5]]), torch.tensor([[0.5 + 1 / 128, 0.5]])
    raw = (a - b).abs().max()
    encoded = (fourier_features(a, 2, 8) - fourier_features(b, 2, 8)).abs().max()
    assert encoded > 40 * raw


def test_model_with_bands_runs_and_keeps_the_output_shapes():
    plain, fourier = build_small_model(), build_small_model(position_fourier_bands=3)
    args = inputs()
    out_plain, out_fourier = plain(*args), fourier(*args)
    assert out_fourier[0].shape == out_plain[0].shape and out_fourier[1].shape == out_plain[1].shape
    assert torch.isfinite(out_fourier[0]).all() and torch.isfinite(out_fourier[1]).all()


def test_only_the_first_layer_of_the_three_new_mlps_changes():
    plain, fourier = build_small_model(), build_small_model(position_fourier_bands=3)
    p, f = dict(plain.named_parameters()), dict(fourier.named_parameters())
    assert p.keys() == f.keys()  # same parameter names: the checkpoints keep working
    changed = [n for n in p if p[n].shape != f[n].shape]
    assert changed and all(n.startswith(NEW_PREFIXES) for n in changed)  # nothing from STT changes
    assert f["image_encoder.pos_enc.layers.0.0.weight"].shape[1] == 3 + 4 * 3
    assert f["mask_decoder.pos_enc.layers.0.0.weight"].shape[1] == 3 + 4 * 3
    assert f["mask_decoder.prompt_encoder.layers.0.0.weight"].shape[1] == 2 + 4 * 3


def test_default_model_is_unchanged_by_the_option():
    a, b = build_small_model(), build_small_model(position_fourier_bands=0)
    args = inputs()
    assert torch.equal(a(*args)[0], b(*args)[0])
