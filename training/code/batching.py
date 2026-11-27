"""
Glue between the multi-foveal `Foveator` and the adapted `SegmentThoseThings` model: input
preparation, collate of variable-length samples, selection by predicted IoU and
reconstruction. None of this belongs to `model.py`, which only sees prepared tensors.

    sample = prepare_sample(foveator, image, prompts)      # one image, K >= 1 prompts
    batch = collate([sample, ...])                         # pads N and K separately
    mask_logits, iou_scores = model(*batch.model_inputs())
    results = select_and_reconstruct(foveator, mask_logits, iou_scores, batch)

Mask convention: True = valid, everywhere.
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import torch

from segment_those_things.adaptive_multi_foveation import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FoveationMetadata,
    Foveator,
)


def normalize_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """
    ImageNet normalization of the Foveator tokens, (tokens - mean) / std.

    - tokens (N, 3, T, T): float RGB in [0, 1], as returned by the Foveator.
    """
    mean = torch.tensor(IMAGENET_MEAN, dtype=tokens.dtype, device=tokens.device)
    std = torch.tensor(IMAGENET_STD, dtype=tokens.dtype, device=tokens.device)
    return (tokens - mean.view(3, 1, 1)) / std.view(3, 1, 1)


def encode_leaf_geometry(
    leaves: torch.Tensor, metadata: FoveationMetadata, token_size: int = 16
) -> torch.Tensor:
    """
    Geometric input of the two positional encoders, for the leaves of ONE image:

        ((x + side / 2) / Wp, (y + side / 2) / Hp, log2(side / token_size))

    with Wp, Hp the padded size of that image (not the original one, not a batch maximum).

    - leaves (N, 3): int64 rows (x, y, side) in the padded image.
    Returns (N, 3) float32.
    """
    x, y, side = leaves.to(torch.float32).unbind(-1)
    return torch.stack(
        [
            (x + side / 2) / metadata.padded_width,
            (y + side / 2) / metadata.padded_height,
            torch.log2(side / token_size),
        ],
        dim=-1,
    )


def normalize_prompts(
    prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
    metadata: FoveationMetadata,
) -> torch.Tensor:
    """
    Input of the Prompt Encoder, for the prompts of ONE image: the padding offsets are
    applied first, then the point is divided by the padded size.

    - prompts (K, 2): (x, y) in ORIGINAL image coordinates, the ones given to the Foveator
      (which translates its own copy internally and does not return it: the translation
      here is therefore the only one applied to these values).
    Returns (K, 2) float32, ((x + pad_left) / Wp, (y + pad_top) / Hp).
    """
    prompts = torch.as_tensor(prompts, dtype=torch.float64)
    offset = torch.tensor(
        [metadata.pad_left, metadata.pad_top], dtype=torch.float64, device=prompts.device
    )
    size = torch.tensor(
        [metadata.padded_width, metadata.padded_height],
        dtype=torch.float64,
        device=prompts.device,
    )
    return ((prompts + offset) / size).to(torch.float32)


@dataclass
class ModelSample:
    """
    One image prepared for the model, with what the reconstruction needs.

    - tokens (N, 3, T, T): float32, ImageNet-normalized.
    - geometry (N, 3): float32, see encode_leaf_geometry.
    - prompts (K, 2): float32, see normalize_prompts.
    - valid_mask (N): bool, the spatial validity of the Foveator.
    - leaves (N, 3): int64, the raw leaves, aligned with the tokens.
    - metadata: the FoveationMetadata of the image.
    """

    tokens: torch.Tensor
    geometry: torch.Tensor
    prompts: torch.Tensor
    valid_mask: torch.Tensor
    leaves: torch.Tensor
    metadata: FoveationMetadata


def prepare_sample(
    foveator: Foveator,
    image: torch.Tensor,
    prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
) -> ModelSample:
    """
    Tokenizes one image with the Foveator and prepares, once, everything the model expects.

    - image (3, H, W): uint8 in [0, 255] or floating point in [0, 1].
    - prompts (K, 2): K >= 1 points (x, y) in the original image.
    """
    out = foveator(image, prompts)
    device = out.tokens.device
    return ModelSample(
        tokens=normalize_tokens(out.tokens),
        geometry=encode_leaf_geometry(out.leaves, out.metadata, foveator.token_size),
        prompts=normalize_prompts(prompts, out.metadata).to(device),
        valid_mask=out.valid_mask,
        leaves=out.leaves,
        metadata=out.metadata,
    )


@dataclass
class ModelBatch:
    """
    Dense batch for `SegmentThoseThings.forward`, plus the per-image data that undo the padding.

    - tokens (B, Nmax, 3, T, T), geometry (B, Nmax, 3), prompts (B, Kmax, 2).
    - valid_token_mask (B, Nmax): spatial validity of the Foveator AND presence of the leaf
      before the batch padding. Leaves with at least one real pixel are valid; leaves of pure
      spatial padding and the rows added here are not.
    - valid_prompt_mask (B, Kmax): True for the real prompts.
    - num_tokens, num_prompts: N_b and K_b of every image (lengths before the batch padding).
    - leaves, metadata: per image, untouched, for Foveator.reconstruct.
    """

    tokens: torch.Tensor
    geometry: torch.Tensor
    prompts: torch.Tensor
    valid_token_mask: torch.Tensor
    valid_prompt_mask: torch.Tensor
    num_tokens: List[int]
    num_prompts: List[int]
    leaves: List[torch.Tensor]
    metadata: List[FoveationMetadata]

    def model_inputs(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The five positional arguments of SegmentThoseThings.forward, in order."""
        return (
            self.tokens,
            self.geometry,
            self.prompts,
            self.valid_token_mask,
            self.valid_prompt_mask,
        )


def collate(samples: Sequence[ModelSample]) -> ModelBatch:
    """
    Pads N and K, separately, to the maxima of the batch. The added rows hold finite
    values (zeros: a token of the padding color, the geometry (0, 0, 0), a prompt at the
    origin) and are marked invalid; no fake leaf of side zero is ever encoded.
    """
    if len(samples) == 0:
        raise ValueError("[collate]: Expected at least one sample.")
    for sample in samples:
        if sample.prompts.shape[0] < 1:
            raise ValueError("[collate]: Expected at least one prompt for every image.")

    batch_size = len(samples)
    num_tokens = [sample.tokens.shape[0] for sample in samples]
    num_prompts = [sample.prompts.shape[0] for sample in samples]
    max_tokens, max_prompts = max(num_tokens), max(num_prompts)

    first = samples[0]
    tokens = first.tokens.new_zeros((batch_size, max_tokens, *first.tokens.shape[1:]))
    geometry = first.geometry.new_zeros((batch_size, max_tokens, 3))
    prompts = first.prompts.new_zeros((batch_size, max_prompts, 2))
    valid_token_mask = first.valid_mask.new_zeros((batch_size, max_tokens))
    valid_prompt_mask = first.valid_mask.new_zeros((batch_size, max_prompts))

    for b, (sample, n, k) in enumerate(zip(samples, num_tokens, num_prompts)):
        tokens[b, :n] = sample.tokens
        geometry[b, :n] = sample.geometry
        prompts[b, :k] = sample.prompts
        # Rows >= n stay False: (Foveator validity) AND (leaf present before the padding).
        valid_token_mask[b, :n] = sample.valid_mask
        valid_prompt_mask[b, :k] = True

    return ModelBatch(
        tokens=tokens,
        geometry=geometry,
        prompts=prompts,
        valid_token_mask=valid_token_mask,
        valid_prompt_mask=valid_prompt_mask,
        num_tokens=num_tokens,
        num_prompts=num_prompts,
        leaves=[sample.leaves for sample in samples],
        metadata=[sample.metadata for sample in samples],
    )


def select_and_reconstruct(
    foveator: Foveator,
    mask_logits: torch.Tensor,
    iou_scores: torch.Tensor,
    batch: ModelBatch,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    For every valid prompt, picks the candidate with the highest predicted IoU and hands
    its logits to `Foveator.reconstruct`.

    Only the BATCH padding is removed (rows >= N_b, prompts >= K_b). The leaves of pure
    spatial padding are part of the Foveator output and are kept: `reconstruct` wants one
    token per leaf and crops the padding itself. No sigmoid or threshold is applied.

    - mask_logits (B, Kmax, M, Nmax, T, T), iou_scores (B, Kmax, M): the model outputs.
    Returns, for every image b, the pair
    - logits (K_b, H_b, W_b): one map per prompt at the original resolution;
    - candidate (K_b): int64, the index of the selected candidate.
    """
    results = []
    for b, (n, k) in enumerate(zip(batch.num_tokens, batch.num_prompts)):
        candidate = iou_scores[b, :k].argmax(dim=-1)  # (K_b), along the candidates only
        # (K_b, M, N_b, T, T) -> (K_b, N_b, T, T)
        selected = mask_logits[b, :k, :, :n][torch.arange(k, device=candidate.device), candidate]
        # reconstruct takes (N, C, T, T): the prompts become the channels, so the K_b maps
        # of one image share a single call and stay aligned with the leaves.
        logits = foveator.reconstruct(
            selected.permute(1, 0, 2, 3), batch.leaves[b], batch.metadata[b]
        )
        results.append((logits, candidate))
    return results
