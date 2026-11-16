"""
Tests of the multi-foveal, multi-prompt adaptation of the Segment Those Things model. They need no checkpoint
or dataset, and say nothing about segmentation quality: weights are random.

    python -m pytest segment_those_things/tests/test_model.py -v     (from the workspace root)

Every comparison runs the SAME model with the SAME weights in eval() under no_grad.
Tolerances: see tests/helpers.py (1e-9 in float64, 1e-4 in float32).
Most tests use a small configuration built with the public `SegmentThoseThings` constructor;
the production builders B / L / H are tested as they are in the last section.
"""

import copy

import pytest
import torch

from segment_those_things.model import (
    MLPBlock,
    build_segment_those_things_b,
    build_segment_those_things_h,
    build_segment_those_things_l,
)
from segment_those_things.tests.helpers import (
    assert_close,
    assert_valid_outputs_close,
    build_small_model,
    run,
)

DTYPES = [torch.float64, torch.float32]


@pytest.fixture(scope="module")
def small_model():
    return build_small_model()


@pytest.fixture(scope="module", params=DTYPES, ids=["float64", "float32"])
def typed_model(request, small_model):
    return copy.deepcopy(small_model).to(request.param), request.param


def random_inputs(batch, num_tokens, num_prompts, dtype=torch.float32, seed=0, padded=True):
    """Random prepared inputs; with `padded`, some tokens and prompts are marked invalid."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(batch, num_tokens, 3, 16, 16, generator=g, dtype=dtype)
    geometry = torch.rand(batch, num_tokens, 3, generator=g, dtype=dtype)
    geometry[..., 2] = torch.randint(0, 5, (batch, num_tokens), generator=g).to(dtype)
    prompts = torch.rand(batch, num_prompts, 2, generator=g, dtype=dtype)
    valid_tokens = torch.ones(batch, num_tokens, dtype=torch.bool)
    valid_prompts = torch.ones(batch, num_prompts, dtype=torch.bool)
    if padded:
        valid_tokens = torch.rand(batch, num_tokens, generator=g) > 0.3
        valid_tokens[:, 0] = True
        valid_prompts = torch.rand(batch, num_prompts, generator=g) > 0.4
        # At least one valid prompt per image, not always in the first position.
        for b in range(batch):
            valid_prompts[b, b % num_prompts] = True
    return tokens, geometry, prompts, valid_tokens, valid_prompts


# ----------------------------------------------------------- 1. shapes, variable lengths


@pytest.mark.parametrize(
    "batch,num_tokens,num_prompts", [(1, 5, 1), (2, 23, 4), (3, 9, 7), (1, 1, 1)]
)
def test_shapes_with_variable_lengths(small_model, batch, num_tokens, num_prompts):
    # The same model instance is called with every (B, N, K) of the parametrization.
    inputs = random_inputs(batch, num_tokens, num_prompts)
    logits, iou = run(small_model, inputs)
    assert logits.shape == (batch, num_prompts, 3, num_tokens, 16, 16)
    assert iou.shape == (batch, num_prompts, 3)
    assert torch.isfinite(logits).all() and torch.isfinite(iou).all()


def test_no_parameter_depends_on_sequence_lengths(small_model):
    before = {name: tuple(p.shape) for name, p in small_model.named_parameters()}
    run(small_model, random_inputs(2, 31, 5))
    run(small_model, random_inputs(1, 7, 2))
    after = {name: tuple(p.shape) for name, p in small_model.named_parameters()}
    assert before == after  # nothing created or resized in forward
    assert not hasattr(small_model, "num_tokens")
    assert isinstance(small_model.image_encoder.pos_enc, MLPBlock)
    assert isinstance(small_model.mask_decoder.pos_enc, MLPBlock)


def test_query_roles_reach_the_right_heads(small_model):
    """Per prompt the order is [IoU, mask1, mask2, mask3]: role 0 feeds the IoU head,
    roles 1..3 feed the three mask heads, for every prompt."""
    batch, num_tokens, num_prompts = 2, 6, 3
    decoder = small_model.mask_decoder
    seen = {}
    hooks = [
        decoder.transformer.register_forward_hook(
            lambda m, args, out: seen.__setitem__("queries", out[0])
        ),
        decoder.iou_prediction_head.register_forward_hook(
            lambda m, args, out: seen.__setitem__("iou_in", args[0])
        ),
        decoder.mask_heads.register_forward_hook(
            lambda m, args, out: seen.__setitem__("mask_in", args[0])
        ),
        decoder.prompt_encoder.register_forward_hook(
            lambda m, args, out: seen.__setitem__("prompt_emb", out)
        ),
        decoder.transformer.register_forward_pre_hook(
            lambda m, args: seen.__setitem__("transformer_in", args)
        ),
    ]
    try:
        inputs = random_inputs(batch, num_tokens, num_prompts)
        run(small_model, inputs)
    finally:
        for hook in hooks:
            hook.remove()

    # Input queries: base role + prompt embedding, grouped by prompt.
    queries_in, context_in, valid_queries, valid_context = seen["transformer_in"]
    assert queries_in.shape == (batch, 4 * num_prompts, 32)
    assert context_in.shape == (batch, num_tokens + 1, 32)  # one shared context, no K axis
    base = torch.cat([decoder.iou_token[None], decoder.mask_tokens])
    expected = base[None, None] + seen["prompt_emb"][:, :, None]
    torch.testing.assert_close(queries_in.unflatten(1, (num_prompts, 4)), expected)
    assert torch.equal(valid_queries.unflatten(1, (num_prompts, 4)), inputs[4][:, :, None].expand(-1, -1, 4))
    assert torch.equal(valid_context[:, :-1], inputs[3]) and valid_context[:, -1].all()

    # Output queries: role 0 -> IoU head, roles 1..3 -> mask heads (width stays 3).
    queries_out = seen["queries"].unflatten(1, (num_prompts, 4))
    torch.testing.assert_close(seen["iou_in"].reshape(batch, num_prompts, 32), queries_out[:, :, 0])
    assert seen["mask_in"].shape == (batch * num_prompts, 3, 32)
    torch.testing.assert_close(seen["mask_in"].unflatten(0, (batch, num_prompts)), queries_out[:, :, 1:])


def test_conditioning_is_differentiable(small_model):
    inputs = random_inputs(2, 5, 3)
    small_model.zero_grad()
    logits, iou = small_model(*inputs)
    (logits.sum() + iou.sum()).backward()
    decoder = small_model.mask_decoder
    for parameter in [decoder.iou_token, decoder.mask_tokens, *decoder.prompt_encoder.parameters()]:
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    small_model.zero_grad()


# ------------------------------------------------------------------ 2. token equivariance


def test_token_permutation_equivariance(typed_model):
    model, dtype = typed_model
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(2, 17, 3, dtype, seed=1)
    perm = torch.randperm(17, generator=torch.Generator().manual_seed(2))
    inverse = torch.argsort(perm)

    reference = run(model, (tokens, geometry, prompts, valid_tokens, valid_prompts))
    # Tokens, geometry and validity move together; the register is not part of the inputs.
    logits, iou = run(
        model,
        (tokens[:, perm], geometry[:, perm], prompts, valid_tokens[:, perm], valid_prompts),
    )
    # Logits follow the permutation on the N axis, IoU scores do not change.
    restored = (logits[:, :, :, inverse], iou)
    assert_valid_outputs_close(restored, reference, valid_tokens, valid_prompts)


# ----------------------------------------------------------------- 3. prompt equivariance


def test_prompt_permutation_equivariance(typed_model):
    model, dtype = typed_model
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(2, 11, 5, dtype, seed=3)
    perm = torch.randperm(5, generator=torch.Generator().manual_seed(4))
    inverse = torch.argsort(perm)

    reference = run(model, (tokens, geometry, prompts, valid_tokens, valid_prompts))
    # Same tokens and geometry: only prompts and their validity are permuted.
    logits, iou = run(
        model,
        (tokens, geometry, prompts[:, perm], valid_tokens, valid_prompts[:, perm]),
    )
    # Masks and scores follow the permutation on the K axis; the candidate axis is untouched.
    restored = (logits[:, inverse], iou[:, inverse])
    assert_valid_outputs_close(restored, reference, valid_tokens, valid_prompts)


# -------------------------------------------------------------- 4. invalid token isolation


def test_invalid_tokens_do_not_affect_valid_outputs(typed_model):
    model, dtype = typed_model
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(3, 19, 3, dtype, seed=5)
    assert (~valid_tokens).any()
    reference = run(model, (tokens, geometry, prompts, valid_tokens, valid_prompts))

    g = torch.Generator().manual_seed(6)
    invalid = ~valid_tokens
    new_tokens, new_geometry = tokens.clone(), geometry.clone()
    new_tokens[invalid] = 50 * torch.randn(int(invalid.sum()), 3, 16, 16, generator=g, dtype=dtype)
    new_geometry[invalid] = 10 * torch.randn(int(invalid.sum()), 3, generator=g, dtype=dtype)

    changed = run(model, (new_tokens, new_geometry, prompts, valid_tokens, valid_prompts))
    assert_valid_outputs_close(changed, reference, valid_tokens, valid_prompts)


def test_valid_tokens_do_affect_outputs(small_model):
    # Counterpart of the isolation test: the masks are not hiding everything.
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(1, 9, 2, padded=False)
    reference = run(small_model, (tokens, geometry, prompts, valid_tokens, valid_prompts))
    new_tokens, new_geometry = tokens.clone(), geometry.clone()
    new_tokens[0, 3] += 1.0
    assert not torch.allclose(
        run(small_model, (new_tokens, geometry, prompts, valid_tokens, valid_prompts))[0][:, :, :, 5],
        reference[0][:, :, :, 5],
    )
    new_geometry[0, 3, 0] += 0.25
    assert not torch.allclose(
        run(small_model, (tokens, new_geometry, prompts, valid_tokens, valid_prompts))[1],
        reference[1],
    )


# ------------------------------------------------------------- 5. invalid prompt isolation


def test_invalid_prompts_do_not_affect_valid_outputs(typed_model):
    model, dtype = typed_model
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(3, 13, 6, dtype, seed=7)
    assert (~valid_prompts).any()
    reference = run(model, (tokens, geometry, prompts, valid_tokens, valid_prompts))

    invalid = ~valid_prompts
    new_prompts = prompts.clone()
    new_prompts[invalid] = 10 * torch.randn(
        int(invalid.sum()), 2, generator=torch.Generator().manual_seed(8), dtype=dtype
    )
    changed = run(model, (tokens, geometry, new_prompts, valid_tokens, valid_prompts))
    assert_valid_outputs_close(changed, reference, valid_tokens, valid_prompts)


def test_valid_prompts_do_interact(small_model):
    # Free interaction is intended: changing ANOTHER valid prompt may change a prediction.
    # This is a sanity check that the decoder is joint, not a required invariance.
    tokens, geometry, prompts, valid_tokens, valid_prompts = random_inputs(1, 9, 2, padded=False)
    reference = run(small_model, (tokens, geometry, prompts, valid_tokens, valid_prompts))
    new_prompts = prompts.clone()
    new_prompts[0, 1] = 1 - new_prompts[0, 1]
    changed = run(small_model, (tokens, geometry, new_prompts, valid_tokens, valid_prompts))
    assert not torch.allclose(changed[0][0, 0], reference[0][0, 0])


# ------------------------------------------------------------------------ input validation


def _valid_call():
    return list(random_inputs(2, 6, 3, padded=False))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: a.__setitem__(0, a[0][0]),  # tokens rank
        lambda a: a.__setitem__(0, a[0][:, :, :2]),  # channels
        lambda a: a.__setitem__(0, a[0][..., :8]),  # patch size
        lambda a: a.__setitem__(1, a[1][..., :2]),  # geometry last dim
        lambda a: a.__setitem__(1, a[1][:, :5]),  # N mismatch
        lambda a: a.__setitem__(2, torch.cat([a[2], a[2][..., :1]], -1)),  # prompt last dim
        lambda a: a.__setitem__(2, a[2][:1]),  # B mismatch between tokens and prompts
        lambda a: a.__setitem__(3, a[3][:, :5]),  # token mask N mismatch
        lambda a: a.__setitem__(4, a[4][:, :2]),  # prompt mask K mismatch
        lambda a: a.__setitem__(3, a[3].float()),  # non-boolean token mask
        lambda a: a.__setitem__(4, a[4].long()),  # non-boolean prompt mask
        lambda a: a.__setitem__(1, a[1].double()),  # incompatible numeric types
        lambda a: a.__setitem__(2, (a[2] * 100).long()),  # integer prompts
        lambda a: a[0].__setitem__((0, 0, 0, 0, 0), float("nan")),  # non-finite token
        lambda a: a[1].__setitem__((1, 2, 2), float("-inf")),  # e.g. log2(0) of a fake leaf
        lambda a: a[2].__setitem__((0, 1, 0), float("inf")),  # non-finite prompt
        lambda a: a[4].__setitem__(1, False),  # an image without valid prompts
        lambda a: (a.__setitem__(2, a[2][:, :0]), a.__setitem__(4, a[4][:, :0])),  # K = 0
    ],
)
def test_forward_rejects_invalid_inputs(small_model, mutate):
    args = _valid_call()
    mutate(args)
    with pytest.raises(ValueError, match=r"\[SegmentThoseThings.forward\]"):
        run(small_model, args)


def test_non_finite_values_are_rejected_in_padded_rows_too(small_model):
    args = _valid_call()
    args[3][0, 4] = False
    args[0][0, 4] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        run(small_model, args)


def test_token_count_is_not_checked(small_model):
    # The original raised unless N == num_tokens (172).
    for n in (171, 172, 173):
        assert run(small_model, random_inputs(1, n, 1))[0].shape[3] == n


# ------------------------------------------------------------------ the three new MLPs


def _linear_shapes(mlp):
    return [(m.in_features, m.out_features) for m in mlp.modules() if isinstance(m, torch.nn.Linear)]


def _check_new_mlps(model, embedding_dim):
    encoder_pos = model.image_encoder.pos_enc
    decoder_pos = model.mask_decoder.pos_enc
    prompt_encoder = model.mask_decoder.prompt_encoder
    assert _linear_shapes(encoder_pos) == [(3, 128), (128, 128), (128, embedding_dim)]
    assert _linear_shapes(decoder_pos) == [(3, 128), (128, 128), (128, 256)]
    assert _linear_shapes(prompt_encoder) == [(2, 128), (128, 128), (128, 256)]
    for mlp in (encoder_pos, decoder_pos, prompt_encoder):
        assert isinstance(mlp, MLPBlock)
        # GELU after each of the two hidden layers, linear final projection.
        assert [type(layer[1]) for layer in mlp.layers] == [torch.nn.GELU, torch.nn.GELU]
        assert isinstance(mlp.fc, torch.nn.Linear)
    ids = [{id(p) for p in mlp.parameters()} for mlp in (encoder_pos, decoder_pos, prompt_encoder)]
    assert all(len(group) == 6 for group in ids)
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_new_mlps_have_independent_parameters(small_model):
    model = copy.deepcopy(small_model)
    encoder_pos, decoder_pos = model.image_encoder.pos_enc, model.mask_decoder.pos_enc
    prompt_encoder = model.mask_decoder.prompt_encoder
    assert encoder_pos is not decoder_pos
    geometry = torch.rand(4, 3)
    before = decoder_pos(geometry).detach().clone()
    before_prompt = prompt_encoder(geometry[:, :2]).detach().clone()
    with torch.no_grad():
        for parameter in encoder_pos.parameters():
            parameter.add_(1.0)
    # Changing one module leaves the other two untouched (no tied storage).
    assert torch.equal(decoder_pos(geometry), before)
    assert torch.equal(prompt_encoder(geometry[:, :2]), before_prompt)
    # Even the layers with identical shapes were initialized separately.
    assert not torch.equal(encoder_pos.layers[0][0].weight, decoder_pos.layers[0][0].weight)


# ------------------------------------------------------------------ production builders


def _check_builder(model, embedding_dim, depth, num_heads):
    encoder, decoder = model.image_encoder, model.mask_decoder
    assert model.patch_size == 16
    assert (encoder.patch_emb.in_features, encoder.patch_emb.out_features) == (768, embedding_dim)
    assert encoder.reg_tokens.shape == (1, embedding_dim)
    assert len(encoder.blocks) == depth
    for block in encoder.blocks:
        assert block.attn.embed_dim == embedding_dim and block.attn.num_heads == num_heads
        assert _linear_shapes(block.mlp) == [(embedding_dim, 4 * embedding_dim), (4 * embedding_dim, embedding_dim)]
        assert isinstance(block.mlp.layers[0][1], torch.nn.ReLU)
    assert _linear_shapes(encoder.neck) == [(embedding_dim, 256), (256, 256)]
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in encoder.children())  # no final norm

    assert decoder.iou_token.shape == (256,) and decoder.mask_tokens.shape == (3, 256)
    assert decoder.reg_enc.shape == (1, 256)
    assert len(decoder.transformer.layers) == 2
    for layer in decoder.transformer.layers:
        assert layer.self_attn.num_heads == 8
        assert layer.cross_attn_token_to_image.num_heads == 8
        assert layer.cross_attn_token_to_image.q_proj.out_features == 128  # downsample 2
        assert layer.cross_attn_image_to_token.kv_proj.out_features == 256
        assert _linear_shapes(layer.mlp) == [(256, 2048), (2048, 256)]
    assert decoder.transformer.final_attn_token_to_image.q_proj.out_features == 128
    convs = [m for m in decoder.output_upscaling if isinstance(m, torch.nn.ConvTranspose2d)]
    assert [(c.in_channels, c.out_channels) for c in convs] == [(256, 128), (128, 64), (64, 32), (32, 32)]
    assert all(c.kernel_size == (2, 2) and c.stride == (2, 2) for c in convs)
    assert [type(m).__name__ for m in decoder.output_upscaling] == [
        "ConvTranspose2d", "LayerNorm2d", "GELU",
        "ConvTranspose2d", "LayerNorm2d", "GELU",
        "ConvTranspose2d", "LayerNorm2d", "GELU",
        "ConvTranspose2d", "GELU",
    ]
    # Three grouped sub-networks 256 -> 256 -> 256 -> 32: width 3, not 3 * K.
    heads = [m for m in decoder.mask_heads.modules() if isinstance(m, torch.nn.Conv1d)]
    assert [(c.in_channels, c.out_channels, c.groups) for c in heads] == [
        (768, 768, 3), (768, 768, 3), (768, 96, 3),
    ]
    assert _linear_shapes(decoder.iou_prediction_head) == [(256, 256), (256, 256), (256, 3)]
    _check_new_mlps(model, embedding_dim)
    # Sequence-indexed positional tables are gone.
    assert all(172 not in p.shape for p in model.parameters())


@pytest.mark.parametrize(
    "builder,embedding_dim,depth,num_heads",
    [
        (build_segment_those_things_b, 768, 12, 12),
        (build_segment_those_things_l, 1024, 24, 16),
        (build_segment_those_things_h, 1280, 32, 16),
    ],
    ids=["B", "L", "H"],
)
def test_production_builders(builder, embedding_dim, depth, num_heads):
    torch.manual_seed(0)
    model = builder().eval()
    _check_builder(model, embedding_dim, depth, num_heads)
    # Real forward of the production configuration, on a small padded batch.
    inputs = random_inputs(2, 12, 3)
    logits, iou = run(model, inputs)
    assert logits.shape == (2, 3, 3, 12, 16, 16) and iou.shape == (2, 3, 3)
    assert torch.isfinite(logits).all() and torch.isfinite(iou).all()
