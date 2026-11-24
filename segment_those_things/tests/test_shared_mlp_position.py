"""
L4-MLP: ONE learned MLP of (x, y, level), with the same weights for the tokens of the context and the prompts
(level 0), the prompt as a fifth token of its group with self-attention per prompt, and one decoder pass per
prompt on its own copy of the context. Off by default.
"""

import pytest
import torch

from segment_those_things.tests.helpers import build_small_model
from segment_those_things.training.code.core.stt_weights import NEW_MODULES, load_stt_weights
from segment_those_things.training.code.tests.test_stt_weights import small_stt

L4MLP = dict(decoder_shared_mlp_position=True, decoder_prompt_as_token=True, decoder_per_prompt_decoding=True)


def inputs(batch=2, tokens=5, prompts=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    geometry = torch.rand(batch, tokens, 3, generator=g)
    geometry[..., 2] = torch.tensor([0.0, 1.0, 2.0, 1.0, 0.0])[:tokens]  # levels, as the Foveator gives
    return (
        torch.randn(batch, tokens, 3, 16, 16, generator=g),
        geometry,
        torch.rand(batch, prompts, 2, generator=g),
        torch.ones(batch, tokens, dtype=torch.bool),
        torch.ones(batch, prompts, dtype=torch.bool),
    )


def l4mlp():
    return build_small_model(**L4MLP)


def test_the_prompt_token_and_the_per_prompt_decoding_go_together():
    with pytest.raises(ValueError):
        build_small_model(decoder_prompt_as_token=True)
    with pytest.raises(ValueError):
        build_small_model(decoder_per_prompt_decoding=True)
    build_small_model(decoder_shared_mlp_position=True)  # the shared MLP alone: shared context, prompt added to the queries


def test_parameters_are_one_mlp_and_no_other_position_module():
    model = l4mlp()
    names = list(model.state_dict())
    assert any(n.startswith("mask_decoder.position_mlp.") for n in names)
    assert not any(n.startswith(("mask_decoder.pos_enc.", "mask_decoder.prompt_encoder.")) for n in names)
    assert "mask_decoder.position_mlp." in NEW_MODULES


def test_the_same_mlp_serves_the_tokens_and_the_prompts_with_level_zero_for_the_prompts():
    model = l4mlp()
    seen = []
    model.mask_decoder.position_mlp.register_forward_hook(lambda m, i, o: seen.append(i[0].detach().clone()))
    tokens, geometry, prompts, valid_tokens, valid_prompts = inputs()
    model(tokens, geometry, prompts, valid_tokens, valid_prompts)
    assert len(seen) == 2  # one call for the prompts, one for the tokens: the same module
    prompt_input = next(x for x in seen if x.shape[1] == prompts.shape[1])
    assert torch.equal(prompt_input[..., :2], prompts) and (prompt_input[..., 2] == 0).all()
    token_input = next(x for x in seen if x.shape[1] == geometry.shape[1])
    assert torch.equal(token_input, geometry)


def test_default_model_is_unchanged_and_the_stt_weights_load():
    args = inputs()
    a, b = build_small_model(), build_small_model(decoder_shared_mlp_position=False)
    assert torch.equal(a(*args)[0], b(*args)[0])
    model = l4mlp()
    report = load_stt_weights(model, small_stt().state_dict())
    assert report.new and all(k.startswith(NEW_MODULES) for k in report.new)


def test_output_shapes_and_finiteness():
    logits, iou = l4mlp()(*inputs())
    assert logits.shape[:3] == (2, 3, 3) and iou.shape == (2, 3, 3)
    assert torch.isfinite(logits).all() and torch.isfinite(iou).all()


def test_the_output_of_a_prompt_does_not_depend_on_the_other_prompts():
    tokens, geometry, prompts, valid_tokens, valid_prompts = inputs(prompts=3)
    other = prompts.clone()
    other[:, 1:] = torch.rand(2, 2, 2, generator=torch.Generator().manual_seed(9))
    model = l4mlp()
    a = model(tokens, geometry, prompts, valid_tokens, valid_prompts)
    b = model(tokens, geometry, other, valid_tokens, valid_prompts)
    torch.testing.assert_close(a[0][:, 0], b[0][:, 0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(a[1][:, 0], b[1][:, 0], rtol=1e-4, atol=1e-4)
    assert not torch.allclose(a[0][:, 1], b[0][:, 1], atol=1e-5)
    alone = model(tokens, geometry, prompts[:, :1], valid_tokens, valid_prompts[:, :1])
    torch.testing.assert_close(alone[0][:, 0], a[0][:, 0], rtol=1e-4, atol=1e-4)


def test_the_output_depends_on_the_prompt_position():
    model = l4mlp()
    tokens, geometry, prompts, valid_tokens, valid_prompts = inputs()
    other = prompts.clone()
    other[:, 0] = 1.0 - other[:, 0]
    a = model(tokens, geometry, prompts, valid_tokens, valid_prompts)[0]
    b = model(tokens, geometry, other, valid_tokens, valid_prompts)[0]
    assert not torch.allclose(a[:, 0], b[:, 0], atol=1e-6)


def test_token_and_prompt_permutation_equivariance():
    model = l4mlp()
    tokens, geometry, prompts, valid_tokens, valid_prompts = inputs()
    logits, iou = model(tokens, geometry, prompts, valid_tokens, valid_prompts)
    t = torch.randperm(5, generator=torch.Generator().manual_seed(3))
    logits_t, iou_t = model(tokens[:, t], geometry[:, t], prompts, valid_tokens[:, t], valid_prompts)
    torch.testing.assert_close(logits_t, logits[:, :, :, t], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(iou_t, iou, rtol=1e-4, atol=1e-4)
    q = torch.tensor([2, 0, 1])
    logits_q, iou_q = model(tokens, geometry, prompts[:, q], valid_tokens, valid_prompts[:, q])
    torch.testing.assert_close(logits_q, logits[:, q], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(iou_q, iou[:, q], rtol=1e-4, atol=1e-4)


def test_padded_prompts_and_invalid_tokens_do_not_affect_the_valid_outputs_and_nothing_is_nan():
    model = l4mlp()
    tokens, geometry, prompts, valid_tokens, valid_prompts = inputs()
    valid_tokens[:, -1] = False
    valid_prompts[:, -1] = False
    base = model(tokens, geometry, prompts, valid_tokens, valid_prompts)
    garbage = tokens.clone()
    garbage[:, -1] += 5.0
    other_prompts = prompts.clone()
    other_prompts[:, -1] = 0.5
    changed = model(garbage, geometry, other_prompts, valid_tokens, valid_prompts)
    assert torch.isfinite(base[0]).all() and torch.isfinite(base[1]).all()
    torch.testing.assert_close(base[0][:, :-1, :, :-1], changed[0][:, :-1, :, :-1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(base[1][:, :-1], changed[1][:, :-1], rtol=1e-4, atol=1e-4)


def test_gradients_reach_the_shared_mlp_from_both_the_tokens_and_the_prompts():
    model = l4mlp().train()
    logits, iou = model(*inputs())
    (logits.mean() + iou.mean()).backward()
    grads = [p.grad for p in model.mask_decoder.position_mlp.parameters()]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
