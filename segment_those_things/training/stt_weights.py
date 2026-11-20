"""
Loading of the pretrained STT weights into SegmentThoseThings, and selective freezing.

The two models share every parameter except the ones that depended on the fixed 172-token
pattern of STT:

- STT `image_encoder.pos_enc` and `mask_decoder.pos_enc` are learned tables (172, dim): they
  are DROPPED, the new geometric MLPs replace them.
- `mask_decoder.prompt_encoder` does not exist in STT.

So the three NEW modules (`image_encoder.pos_enc`, `mask_decoder.pos_enc`,
`mask_decoder.prompt_encoder`) keep their random initialisation; everything else is copied.
The STT size (B/L/H) must match the size of the model (shape mismatches raise).
"""

from pathlib import Path
from typing import Dict, List, Mapping, NamedTuple, Union

import torch

# Prefixes of the parameters that have no counterpart in STT (randomly initialised).
NEW_MODULES = (
    "image_encoder.pos_enc.",
    "mask_decoder.pos_enc.",
    "mask_decoder.prompt_encoder.",
    "mask_decoder.position_mlp.",  # the shared MLP of position (decoder_shared_mlp_position)
)

# STT parameters (tables indexed by the position in the 172-token pattern) with no use here.
STT_ONLY_KEYS = ("image_encoder.pos_enc", "mask_decoder.pos_enc")


class LoadReport(NamedTuple):
    loaded: List[str]  # keys copied from the STT checkpoint
    new: List[str]  # keys left at their random initialisation
    dropped: List[str]  # STT keys not used


def load_stt_weights(
    model: torch.nn.Module,
    weights: Union[str, Path, Mapping[str, torch.Tensor]],
) -> LoadReport:
    """
    Copy the STT weights (a path to the .pth file, or an already loaded state dict) into
    `model`. Raises if the STT checkpoint does not fit: a key missing from it other than the
    three new modules, an unexpected key other than the two STT positional tables, or a
    shape mismatch (e.g. an STT-L checkpoint into a B model).
    """
    if isinstance(weights, (str, Path)):
        weights = torch.load(weights, map_location="cpu", weights_only=True)

    state: Dict[str, torch.Tensor] = {
        k: v for k, v in weights.items() if k not in STT_ONLY_KEYS
    }
    dropped = [k for k in weights if k in STT_ONLY_KEYS]

    result = model.load_state_dict(state, strict=False)

    unexpected_new = [k for k in result.missing_keys if not k.startswith(NEW_MODULES)]
    if unexpected_new or result.unexpected_keys:
        raise RuntimeError(
            "STT checkpoint does not match the model. "
            f"Missing (not a new module): {unexpected_new}. "
            f"Unexpected: {list(result.unexpected_keys)}."
        )

    return LoadReport(
        loaded=list(state), new=list(result.missing_keys), dropped=dropped
    )


def new_parameters(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if n.startswith(NEW_MODULES)]


def freeze_pretrained(
    model: torch.nn.Module,
    unfreeze_last_encoder_blocks: int = 0,
    unfreeze_decoder: bool = False,
) -> None:
    """
    Stage 1: only the three new modules train. The pretrained STT parameters are frozen,
    optionally keeping the last `unfreeze_last_encoder_blocks` encoder blocks trainable and,
    with `unfreeze_decoder`, the whole mask decoder (two-way transformer, queries, upscaling,
    mask and IoU heads), which was trained by STT with a single prompt and a table of positions.
    """
    depth = len(model.image_encoder.blocks)
    if not 0 <= unfreeze_last_encoder_blocks <= depth:
        raise ValueError(
            f"unfreeze_last_encoder_blocks must be in [0, {depth}], "
            f"got {unfreeze_last_encoder_blocks}"
        )
    first_trainable_block = depth - unfreeze_last_encoder_blocks

    for name, p in model.named_parameters():
        trainable = name.startswith(NEW_MODULES)
        if name.startswith("image_encoder.blocks."):
            trainable = int(name.split(".")[2]) >= first_trainable_block
        if unfreeze_decoder and name.startswith("mask_decoder."):
            trainable = True
        p.requires_grad_(trainable)


def unfreeze_all(model: torch.nn.Module) -> None:
    """Stage 2: everything trains (use a lower learning rate for the pretrained part)."""
    for p in model.parameters():
        p.requires_grad_(True)


def parameter_groups(
    model: torch.nn.Module, lr_new: float, lr_pretrained: float
) -> List[dict]:
    """Optimizer groups: new modules at `lr_new`, pretrained STT parameters at `lr_pretrained`.
    Frozen parameters are left out, so this works in both stages."""
    new, old = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (new if name.startswith(NEW_MODULES) else old).append(p)
    groups = [{"params": new, "lr": lr_new}]
    if old:
        groups.append({"params": old, "lr": lr_pretrained})
    return groups
