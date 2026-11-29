"""
Segmentation + IoU loss of the fine-tuning (STT, section 4.1 and 6.2, adapted to K prompts per
image and to the multi-foveal output).

Everything lives in the foveated output space: for every prompt there is one logit map per
candidate (M = 3) over the N leaves x T x T output pixels, and a REAL-VALUED target q in [0, 1]
per output pixel (the fraction of positive pixels of the prompt's segment among the real pixels
of its receptive field). A pixel weight w (0 / 1) marks the output pixels that contain at least
one real pixel; the others have no target and are left out of every sum.

Per prompt j and candidate m (p = sigmoid(logit), sums and counts over the pixels with w = 1):

    focal[j, m] = mean_w( alpha_t * (1 - p_t)^gamma * BCE(p, q) )   p_t = p q + (1 - p)(1 - q)
                                                                     alpha_t = alpha q + (1 - alpha)(1 - q)
    dice[j, m]  = 1 - (2 sum(p q) + 1) / (sum(p) + sum(q) + 1)
    iou*[j, m]  = |{logit > 0} and {q > 0}| / max(1, |{logit > 0} or {q > 0}|)    a target: no gradient
    seg[j, m]   = w_focal * focal + w_dice * dice
    best[j]     = argmin_m seg[j, m]                  the mask loss only sees the best candidate
    L[j]        = seg[j, best] + w_iou * mean_m (iou_pred[j, m] - iou*[j, m])^2     all M candidates

The three terms are computed as in the published training code of the SAM family (SAM 2
`training/loss_fns.py`: `sigmoid_focal_loss`, `dice_loss`, `iou_loss`, the same focal and Dice as
DETR and MaskFormer), with alpha = 0.25 and gamma = 2 as there; the weights are STT's (20, 1, 0.01).
Like SAM 2 (`targets > 0`), an output pixel belongs to the true mask for the IoU target as soon as
one of its real pixels does (q > 0). With a soft target q the focal term is not 0 at p = q: this
is the SAM formula applied to the foveated targets, as it is.

and the loss of an image is the mean of L over its VALID prompts. `segmentation_loss` returns one
value per image: the caller sums them over the images of the optimizer step and divides by the
number of images of the step (not of the micro-batch), so that micro-batches of different sizes
(gradient accumulation) weigh every image the same.

Memory: for K = 100, N = 4000 the logits alone are 300M elements, and the soft focal needs several
tensors of that size. The loss is computed in float32 on chunks of prompts, and with checkpointing
the chunk intermediates are recomputed in the backward instead of being stored.
"""

from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class LossWeights(NamedTuple):
    focal: float = 20.0
    dice: float = 1.0
    iou: float = 0.01


class LossOutput(NamedTuple):
    """All (B,). `total` carries the gradient; the others are detached, for logging: the
    unweighted focal and dice of the best candidate and the unweighted IoU MSE."""

    total: torch.Tensor
    focal: torch.Tensor
    dice: torch.Tensor
    iou: torch.Tensor


def _chunk_sums(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    alpha: float,
    gamma: float,
):
    """
    Sums over the pixels (leaves x T x T) for a chunk of prompts, in float32.

    - logits (k, M, N, T, T), target (k, N, T, T), weight (N, T, T) float.
    Returns six (k, M) tensors: the weighted focal sum, sum(p q), sum(p), sum(q), and the
    intersection and union counts of the thresholded masks (logit > 0, q > 0) for the IoU target.
    """
    x = logits.float()
    q = target.float().unsqueeze(1)
    w = weight.unsqueeze(0).unsqueeze(0)
    p = torch.sigmoid(x)

    # SAM 2 / DETR sigmoid_focal_loss: BCE with logits (written stably, -[q log p + (1 - q) log(1 - p)]),
    # times (1 - p_t)^gamma and alpha_t.
    bce = q * F.softplus(-x) + (1.0 - q) * F.softplus(x)
    p_t = p * q + (1.0 - p) * (1.0 - q)
    alpha_t = alpha * q + (1.0 - alpha) * (1.0 - q)
    focal = (w * alpha_t * (1.0 - p_t).pow(gamma) * bce).sum(dim=(-3, -2, -1))

    inter = (w * p * q).sum(dim=(-3, -2, -1))
    sum_p = (w * p).sum(dim=(-3, -2, -1))
    sum_q = (w * q).sum(dim=(-3, -2, -1)).expand_as(inter)

    # SAM 2 iou_loss target: IoU of the thresholded predicted and true masks.
    predicted, truth = x > 0, q > 0
    area_i = (w * (predicted & truth)).sum(dim=(-3, -2, -1))
    area_u = (w * (predicted | truth)).sum(dim=(-3, -2, -1))
    return focal, inter, sum_p, sum_q, area_i, area_u


def segmentation_loss(
    mask_logits: torch.Tensor,
    iou_pred: torch.Tensor,
    target: torch.Tensor,
    pixel_weight: torch.Tensor,
    valid_prompt_mask: torch.Tensor,
    weights: LossWeights = LossWeights(),
    alpha: float = 0.25,
    gamma: float = 2.0,
    prompt_chunk: Optional[int] = 16,
    use_checkpoint: bool = True,
) -> LossOutput:
    """
    Parameters:
    - mask_logits (B, K, M, N, T, T): the model's mask logits, any floating dtype.
    - iou_pred (B, K, M): the model's raw IoU predictions (a regression, no sigmoid).
    - target (B, K, N, T, T): q in [0, 1] (finite everywhere, also where the weight is 0).
    - pixel_weight (B, N, T, T): 1 where the output pixel has at least one real pixel, 0 where it
      has none (pure padding, and every row added by the batch padding). Shared by the K prompts.
    - valid_prompt_mask (B, K): True for the real prompts; they must come first (the collate
      adds the padded prompts at the end). Every image needs at least one.
    - prompt_chunk: prompts per chunk (None = all at once). use_checkpoint: recompute the chunk
      intermediates in the backward.

    Values at the pixels with weight 0 (logits, target) must be finite: they are multiplied by 0.
    """
    if mask_logits.ndim != 6:
        raise ValueError("[segmentation_loss]: Expected mask_logits of shape (B, K, M, N, T, T).")
    b, k, m, n, t, t2 = mask_logits.shape
    if t != t2:
        raise ValueError("[segmentation_loss]: Expected square output patches.")
    if iou_pred.shape != (b, k, m):
        raise ValueError(f"[segmentation_loss]: Expected iou_pred of shape {(b, k, m)}.")
    if target.shape != (b, k, n, t, t):
        raise ValueError(f"[segmentation_loss]: Expected target of shape {(b, k, n, t, t)}.")
    if pixel_weight.shape != (b, n, t, t):
        raise ValueError(f"[segmentation_loss]: Expected pixel_weight of shape {(b, n, t, t)}.")
    if valid_prompt_mask.shape != (b, k):
        raise ValueError(f"[segmentation_loss]: Expected valid_prompt_mask of shape {(b, k)}.")
    if prompt_chunk is not None and prompt_chunk < 1:
        raise ValueError("[segmentation_loss]: prompt_chunk must be None or >= 1.")

    pixel_weight = pixel_weight.to(torch.float32)
    recompute = use_checkpoint and torch.is_grad_enabled() and mask_logits.requires_grad

    # The prompt counts are read once on the CPU: reading them per image from a GPU mask would
    # make the CPU wait for the GPU at every image.
    prompt_mask = valid_prompt_mask.detach().to("cpu", torch.bool)
    totals, focals, dices, ious = [], [], [], []
    for i in range(b):
        num_prompts = int(prompt_mask[i].sum())
        if num_prompts < 1 or not bool(prompt_mask[i, :num_prompts].all()):
            raise ValueError(
                "[segmentation_loss]: Every image needs >= 1 prompt and the valid prompts "
                "must come first."
            )
        weight = pixel_weight[i]
        num_pixels = weight.sum().clamp(min=1.0)

        chunk = num_prompts if prompt_chunk is None else prompt_chunk
        parts = []
        for start in range(0, num_prompts, chunk):
            stop = min(start + chunk, num_prompts)
            args = (
                mask_logits[i, start:stop],
                target[i, start:stop],
                weight,
                alpha,
                gamma,
            )
            if recompute:
                parts.append(checkpoint(_chunk_sums, *args, use_reentrant=False))
            else:
                parts.append(_chunk_sums(*args))
        focal_sum, inter, sum_p, sum_q, area_i, area_u = (torch.cat(x, dim=0) for x in zip(*parts))

        focal = focal_sum / num_pixels  # (k, M)
        dice = 1.0 - (2.0 * inter + 1.0) / (sum_p + sum_q + 1.0)
        with torch.no_grad():
            iou_target = area_i / area_u.clamp(min=1.0)  # as SAM 2: an empty union gives 0

        segmentation = weights.focal * focal + weights.dice * dice
        best = segmentation.detach().argmin(dim=1, keepdim=True)  # (k, 1)
        focal_best = focal.gather(1, best).squeeze(1)
        dice_best = dice.gather(1, best).squeeze(1)
        segmentation_best = segmentation.gather(1, best).squeeze(1)

        iou_loss = (iou_pred[i, :num_prompts].float() - iou_target).pow(2).mean(dim=1)

        totals.append((segmentation_best + weights.iou * iou_loss).mean())
        focals.append(focal_best.detach().mean())
        dices.append(dice_best.detach().mean())
        ious.append(iou_loss.detach().mean())

    return LossOutput(
        total=torch.stack(totals),
        focal=torch.stack(focals),
        dice=torch.stack(dices),
        iou=torch.stack(ious),
    )
