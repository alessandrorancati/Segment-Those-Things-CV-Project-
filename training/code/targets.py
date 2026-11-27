"""
Foveated targets of the segmentation loss: the ground-truth masks of the K prompts of one image,
read through the SAME leaves and the SAME 2x2 average-pooling pyramid as the image tokens.

For every output pixel (leaf i, row u, column v), i.e. a block of the original image, with
m = mean of the (zero-padded) mask over the block and v = mean of the validity map over the block
(1 on the real image, 0 on the padding):

    target = m / v          the fraction of positive pixels among the REAL pixels of the block
    weight = (v > 0)        the block has at least one real pixel; if not, there is no target

so the padding is neither counted as positive nor as negative: without the division a block that
straddles the image border would have its target diluted towards 0. Inside the image v = 1 and
the target is the plain mean of the mask. The values m and v are averages of 0/1 numbers over
blocks of 4**j pixels, exactly representable in float32, so `v > 0` is an exact test.

    sample = prepare_sample(foveator, image, prompts)
    target, weight = build_targets(foveator, masks, sample.leaves, sample.metadata)   # (K,N,T,T), (N,T,T)
    batch_target, batch_weight = collate_targets([target, ...], [weight, ...])

Masks are at the resolution of the original image, (K, H, W): bool / uint8 {0, 1}, or float in [0, 1].
"""

from typing import Sequence, Tuple

import torch

from segment_those_things.adaptive_multi_foveation import FoveationMetadata, Foveator


def build_targets(
    foveator: Foveator,
    masks: torch.Tensor,
    leaves: torch.Tensor,
    metadata: FoveationMetadata,
    plane_chunk: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Parameters:
    - masks (K, H, W): the ground truth of the K prompts, H and W of the ORIGINAL image
      (metadata.height, metadata.width).
    - leaves (N, 3), metadata: those of the image (ModelSample.leaves / .metadata).
    - plane_chunk: masks read at a time (bounds the memory of the pyramid: every plane is a
      float32 image of the padded size).

    Returns:
    - target (K, N, T, T) float32 in [0, 1]; 0 where the weight is 0.
    - weight (N, T, T) float32, 1 where the output pixel has at least one real pixel, else 0.
      Shared by the K prompts.

    The work happens on the device of `masks`.
    """
    if masks.ndim != 3 or masks.shape[0] < 1:
        raise ValueError("[build_targets]: Expected masks of shape (K, H, W) with K >= 1.")
    if tuple(masks.shape[1:]) != (metadata.height, metadata.width):
        raise ValueError(
            f"[build_targets]: Expected masks of the original image size "
            f"{(metadata.height, metadata.width)}, got {tuple(masks.shape[1:])}."
        )
    if plane_chunk < 1:
        raise ValueError("[build_targets]: plane_chunk must be >= 1.")
    if masks.dtype != torch.bool:
        if masks.is_floating_point():
            if not ((masks >= 0) & (masks <= 1)).all():
                raise ValueError("[build_targets]: Expected float masks in [0, 1].")
        elif not ((masks == 0) | (masks == 1)).all():
            raise ValueError("[build_targets]: Expected integer masks with values 0 or 1.")

    device = masks.device
    leaves = leaves.to(device)
    rows = slice(metadata.pad_top, metadata.pad_top + metadata.height)
    cols = slice(metadata.pad_left, metadata.pad_left + metadata.width)

    validity = torch.zeros(
        (1, metadata.padded_height, metadata.padded_width),
        dtype=torch.float32,
        device=device,
    )
    validity[:, rows, cols] = 1.0
    valid_fraction = foveator.extract_foveated_planes(validity, leaves)[:, 0]  # (N, T, T)
    weight = (valid_fraction > 0).to(torch.float32)

    safe_fraction = torch.where(weight > 0, valid_fraction, torch.ones_like(valid_fraction))
    chunks = []
    for start in range(0, masks.shape[0], plane_chunk):
        chunk = masks[start : start + plane_chunk]
        planes = torch.zeros(
            (chunk.shape[0], metadata.padded_height, metadata.padded_width),
            dtype=torch.float32,
            device=device,
        )
        planes[:, rows, cols] = chunk.to(torch.float32)
        mean_mask = foveator.extract_foveated_planes(planes, leaves)  # (N, c, T, T)
        chunks.append(mean_mask.permute(1, 0, 2, 3))
    mean_mask = torch.cat(chunks, dim=0)  # (K, N, T, T)

    target = (mean_mask / safe_fraction.unsqueeze(0)).clamp(0.0, 1.0) * weight.unsqueeze(0)
    return target, weight


def collate_targets(
    targets: Sequence[torch.Tensor], weights: Sequence[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pads the targets of a batch like `collate` pads the tokens and the prompts: N and K to the
    maxima of the batch, with zeros. The added rows and prompts have weight 0 / are zeros.

    - targets: B tensors (K_b, N_b, T, T); weights: B tensors (N_b, T, T).
    Returns target (B, Kmax, Nmax, T, T) and weight (B, Nmax, T, T).
    """
    if len(targets) == 0 or len(targets) != len(weights):
        raise ValueError("[collate_targets]: Expected one weight per target, at least one.")
    batch = len(targets)
    k_max = max(t.shape[0] for t in targets)
    n_max = max(t.shape[1] for t in targets)
    t_size = targets[0].shape[-1]
    target = targets[0].new_zeros((batch, k_max, n_max, t_size, t_size))
    weight = weights[0].new_zeros((batch, n_max, t_size, t_size))
    for b, (tg, w) in enumerate(zip(targets, weights)):
        if tg.shape[1] != w.shape[0]:
            raise ValueError("[collate_targets]: target and weight disagree on N.")
        target[b, : tg.shape[0], : tg.shape[1]] = tg
        weight[b, : w.shape[0]] = w
    return target, weight
