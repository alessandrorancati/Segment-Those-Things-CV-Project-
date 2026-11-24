"""
Loading of STT weights and selective freezing. The STT checkpoint is a state dict of a real
(small, random) `SegmentThisThing` built from the official `segment_this_thing` package, so the key names are the real ones.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "external" / "STT"))  # optional local copy; otherwise the installed package

from helpers import build_small_model  # noqa: E402
from segment_this_thing.model import SegmentThisThing  # noqa: E402
from segment_those_things.training.code.core.stt_weights import (  # noqa: E402
    NEW_MODULES,
    freeze_pretrained,
    load_stt_weights,
    new_parameters,
    parameter_groups,
    unfreeze_all,
)


def small_stt(embedding_dim=48, num_tokens=172):
    torch.manual_seed(1)
    return SegmentThisThing(
        num_tokens=num_tokens,
        num_registers=1,
        patch_size=16,
        encoder_depth=2,
        encoder_embedding_dim=embedding_dim,
        encoder_num_heads=4,
        feature_dim=32,
        decoder_depth=2,
        decoder_num_heads=4,
        decoder_upsample_dim_reduction_rates=[2, 4, 8, 8],
        decoder_mask_head_hidden_dim=32,
        decoder_mask_head_depth=3,
        decoder_mlp_dim=64,
        decoder_iou_head_hidden_dim=32,
    )


def test_shared_weights_copied_new_modules_untouched():
    model = build_small_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stt = small_stt().state_dict()

    report = load_stt_weights(model, stt)

    after = model.state_dict()
    assert sorted(report.dropped) == ["image_encoder.pos_enc", "mask_decoder.pos_enc"]
    assert report.new and all(k.startswith(NEW_MODULES) for k in report.new)
    for k, v in after.items():
        if k.startswith(NEW_MODULES):
            torch.testing.assert_close(v, before[k])  # random init kept
        else:
            torch.testing.assert_close(v, stt[k])  # copied from STT


def test_model_with_the_shared_mlp_position_loads_the_stt_weights_and_trains_the_mlp():
    model = build_small_model(
        decoder_shared_mlp_position=True, decoder_prompt_as_token=True, decoder_per_prompt_decoding=True
    )
    stt = small_stt().state_dict()
    report = load_stt_weights(model, stt)
    assert report.new and all(k.startswith(NEW_MODULES) for k in report.new)
    assert any(k.startswith("mask_decoder.position_mlp.") for k in report.new)
    for k, v in model.state_dict().items():
        if not k.startswith(NEW_MODULES):
            torch.testing.assert_close(v, stt[k])
    freeze_pretrained(model)
    weight = model.mask_decoder.position_mlp.layers[0][0].weight
    assert weight.requires_grad
    groups = parameter_groups(model, 1e-3, 1e-5)
    assert any(p is weight for p in groups[0]["params"])


def test_load_from_file(tmp_path):
    path = tmp_path / "stt.pth"
    torch.save(small_stt().state_dict(), path)
    report = load_stt_weights(build_small_model(), path)
    assert report.loaded


def test_wrong_size_checkpoint_raises():
    with pytest.raises(RuntimeError):
        load_stt_weights(build_small_model(), small_stt(embedding_dim=64).state_dict())


def test_missing_pretrained_key_raises():
    stt = small_stt().state_dict()
    del stt["image_encoder.neck.fc.weight"]
    with pytest.raises(RuntimeError):
        load_stt_weights(build_small_model(), stt)


def test_freeze_stage_one_trains_only_new_modules():
    model = build_small_model()
    freeze_pretrained(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(NEW_MODULES) for n in trainable)
    assert {id(p) for p in new_parameters(model)} == {
        id(p) for p in model.parameters() if p.requires_grad
    }


def test_freeze_with_last_blocks_unfrozen():
    model = build_small_model()  # encoder depth 2
    freeze_pretrained(model, unfreeze_last_encoder_blocks=1)
    for n, p in model.named_parameters():
        if n.startswith("image_encoder.blocks.0."):
            assert not p.requires_grad
        if n.startswith("image_encoder.blocks.1."):
            assert p.requires_grad
    with pytest.raises(ValueError):
        freeze_pretrained(model, unfreeze_last_encoder_blocks=3)


def test_unfreezing_the_decoder_trains_all_of_it_and_nothing_else():
    model = build_small_model()
    freeze_pretrained(model, unfreeze_decoder=True)
    for name, p in model.named_parameters():
        if name.startswith("mask_decoder."):
            assert p.requires_grad, name  # transformer, queries, upscaling, heads, new MLPs
        elif name.startswith(NEW_MODULES):
            assert p.requires_grad, name
        else:
            assert not p.requires_grad, name  # the encoder stays frozen
    freeze_pretrained(model, unfreeze_last_encoder_blocks=1, unfreeze_decoder=True)
    assert any(p.requires_grad for n, p in model.named_parameters() if n.startswith("image_encoder.blocks.1."))
    assert not any(p.requires_grad for n, p in model.named_parameters() if n.startswith("image_encoder.blocks.0."))
    groups = parameter_groups(model, 1e-4, 1e-5)
    assert [g["lr"] for g in groups] == [1e-4, 1e-5]


def test_unfreeze_all_and_parameter_groups():
    model = build_small_model()
    freeze_pretrained(model)
    assert len(parameter_groups(model, 1e-3, 1e-5)) == 1
    unfreeze_all(model)
    groups = parameter_groups(model, 1e-3, 1e-5)
    assert [g["lr"] for g in groups] == [1e-3, 1e-5]
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
