"""
Validation of the fine-tuning: the numbers that go in the curves, computed on a fixed set of
held-out images (items of `validation_items`: K drawn like in training, fixed prompts).

- miou: mean over the images of the mean over their prompts of the IoU, at the FULL resolution of
  the image, between the ground-truth segment and the mask the model returns for that prompt:
  the candidate with the highest predicted IoU, reconstructed with `Foveator.reconstruct`, then
  logit > 0 (sigmoid > 0.5). Comparable across rho, unlike the loss, which lives in the foveated
  output space and so depends on the tokenization.
- loss, focal, dice, iou: the training loss on the same images (mean over images), smoother than
  the training curve because the set is fixed.
"""

from typing import Dict, List

import torch

from segment_those_things.adaptive_multi_foveation import FoveationMetadata, Foveator
from .loss import LossWeights, segmentation_loss
from .sa1b import TrainBatch, batch_targets, runs_to_masks


def to_device(batch: TrainBatch, device: torch.device):
    """The five positional arguments of SegmentThoseThings.forward, on `device`."""
    return tuple(t.to(device, non_blocking=True) for t in batch.model_batch.model_inputs())


def prompt_ious(
    foveator: Foveator,
    logits: torch.Tensor,
    leaves: torch.Tensor,
    metadata: FoveationMetadata,
    gt_masks: torch.Tensor,
    chunk: int = 32,
    threshold: float = 0.0,
) -> torch.Tensor:
    """
    IoU at full resolution, one value per prompt.

    - logits (K, N, T, T): the chosen candidate of every prompt.
    - gt_masks (K, H, W) bool, on the same device.
    - threshold: a pixel is foreground if its logit is above it (0 = probability 0.5).
    The prompts are reconstructed `chunk` at a time (a (chunk, Hp, Wp) float image each).
    """
    leaves = leaves.to(logits.device)
    ious = []
    for start in range(0, logits.shape[0], chunk):
        reconstructed = foveator.reconstruct(
            logits[start : start + chunk].permute(1, 0, 2, 3).float(), leaves, metadata
        )
        ious.append(_ious(reconstructed > threshold, gt_masks[start : start + chunk]))
    return torch.cat(ious)


def _ious(predicted: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """IoU of every pair of (K, H, W) bool masks: (K,) float, 0 where both are empty."""
    intersection = (predicted & truth).sum(dim=(1, 2)).float()
    union = (predicted | truth).sum(dim=(1, 2)).float()
    return intersection / union.clamp(min=1.0)


def prompt_masks(
    foveator: Foveator,
    logits: torch.Tensor,
    leaves: torch.Tensor,
    metadata: FoveationMetadata,
    chunk: int = 32,
    threshold: float = 0.0,
) -> torch.Tensor:
    """(K, H, W) bool masks at full resolution, from the logits (K, N, T, T) of one candidate per prompt."""
    leaves = leaves.to(logits.device)
    masks = []
    for start in range(0, logits.shape[0], chunk):
        reconstructed = foveator.reconstruct(
            logits[start : start + chunk].permute(1, 0, 2, 3).float(), leaves, metadata
        )
        masks.append(reconstructed > threshold)
    return torch.cat(masks)


def prompt_specificity(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """
    Does the mask of a prompt depend on THAT prompt? pred, gt: (K, H, W) bool, K >= 2.

    - own: mean IoU of the mask predicted for a prompt with the ground truth of the same prompt;
    - other: mean over the prompts of the best IoU with the ground truth of ANOTHER prompt of the image;
    - pred_similarity / gt_similarity: mean IoU between the masks of two different prompts, predicted
      and true. A model that ignores which prompt it is answering gives similar masks for all the
      prompts (pred_similarity much larger than gt_similarity, own close to other).
    """
    k = pred.shape[0]
    p = pred.flatten(1).float()
    g = gt.flatten(1).float()

    def iou_matrix(a, b):
        inter = a @ b.T
        union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
        return inter / union.clamp(min=1.0)

    def off_diagonal_mean(m):
        return float((m.sum() - m.diagonal().sum()) / (k * (k - 1)))

    cross = iou_matrix(p, g)
    others = cross.clone()
    others.fill_diagonal_(0.0)
    return {
        "own": float(cross.diagonal().mean()),
        "other": float(others.max(dim=1).values.mean()),
        "pred_similarity": off_diagonal_mean(iou_matrix(p, p)),
        "gt_similarity": off_diagonal_mean(iou_matrix(g, g)),
    }


# Buckets of the number of prompts of an image for the per-step validation log: (key, min K, max K).
# The same limits as the diagnostic (K <= 16 is the training limit of the project).
K_BUCKETS = (("k1", 1, 1), ("k2_4", 2, 4), ("k5_16", 5, 16), ("k17_plus", 17, 10**9))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    foveator: Foveator,
    loader,
    device: torch.device,
    amp: bool = True,
    weights: LossWeights = LossWeights(),
    loss_chunk: int = 16,
) -> Dict[str, float]:
    """`loader` yields TrainStep objects (see StepCollator). Leaves the model in eval mode."""
    model.eval()
    miou, total, focal, dice, iou_loss = [], [], [], [], []
    miou_by_k = []  # (K, mIoU of the image), to split the mean by number of prompts
    for step in loader:
        for micro in step.micro_batches:
            mb = micro.model_batch
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, iou_pred = model(*to_device(micro, device))
            target, weight = batch_targets(foveator, micro, device)
            out = segmentation_loss(
                logits,
                iou_pred,
                target,
                weight,
                mb.valid_prompt_mask,
                weights=weights,
                prompt_chunk=loss_chunk,
                use_checkpoint=False,
            )
            total.append(out.total)
            focal.append(out.focal)
            dice.append(out.dice)
            iou_loss.append(out.iou)

            chosen = iou_pred.float().argmax(dim=-1)  # (B, K)
            for b in range(len(micro.keys)):
                k, n = mb.num_prompts[b], mb.num_tokens[b]
                index = chosen[b, :k].view(k, 1, 1, 1, 1).expand(k, 1, n, *logits.shape[-2:])
                selected = logits[b, :k, :, :n].gather(1, index).squeeze(1)  # (K, N, T, T)
                metadata = mb.metadata[b]
                gt = runs_to_masks(micro.mask_runs[b], metadata.height, metadata.width, device)
                miou.append(
                    prompt_ious(foveator, selected, mb.leaves[b], metadata, gt).mean()
                )
                miou_by_k.append((k, float(miou[-1])))
    mean = lambda xs: float(torch.cat([x.reshape(-1) for x in xs]).mean())  # noqa: E731
    by_k = {}
    for key, low, high in K_BUCKETS:
        values = [m for k, m in miou_by_k if low <= k <= high]
        if values:  # a bucket without images is left out, not logged as NaN
            by_k["miou_" + key] = sum(values) / len(values)
            by_k["images_" + key] = len(values)
    return {
        **by_k,
        "miou": mean(miou),
        "loss": mean(total),
        "focal": mean(focal),
        "dice": mean(dice),
        "iou_loss": mean(iou_loss),
        "images": int(sum(x.numel() for x in miou)),
    }


@torch.no_grad()
def evaluate_detailed(
    model: torch.nn.Module,
    foveator: Foveator,
    loader,
    device: torch.device,
    amp: bool = True,
    thresholds=(0.0,),
    weights: LossWeights = LossWeights(),
    loss_chunk: int = 16,
    max_spec_prompts: int = 16,
    chunk: int = 32,
) -> List[dict]:
    """
    One record per image, for the diagnostics (not for the training curves):

    - k: the number of prompts of the image;
    - miou: {threshold: mean IoU of the candidate chosen by the predicted IoU};
    - oracle: mean over the prompts of the IoU of the BEST of the 3 candidates (threshold 0);
    - dice, loss: the soft Dice and the loss of the training objective (best candidate);
    - spec: for 2 <= k <= max_spec_prompts, the prompt_specificity of the chosen masks, else None.

    `chunk`: prompts reconstructed at once at full resolution (as in prompt_ious). The chosen masks are reconstructed
    once for all the thresholds and the specificity, each candidate once for the oracle.
    """
    model.eval()
    records = []
    for step in loader:
        for micro in step.micro_batches:
            mb = micro.model_batch
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, iou_pred = model(*to_device(micro, device))
            target, weight = batch_targets(foveator, micro, device)
            out = segmentation_loss(
                logits, iou_pred, target, weight, mb.valid_prompt_mask,
                weights=weights, prompt_chunk=loss_chunk, use_checkpoint=False,
            )
            chosen = iou_pred.float().argmax(dim=-1)  # (B, K)
            for b in range(len(micro.keys)):
                k, n = mb.num_prompts[b], mb.num_tokens[b]
                metadata = mb.metadata[b]
                gt = runs_to_masks(micro.mask_runs[b], metadata.height, metadata.width, device)
                per_candidate = logits[b, :k, :, :n]  # (K, M, N, T, T)
                index = chosen[b, :k].view(k, 1, 1, 1, 1).expand(k, 1, n, *logits.shape[-2:])
                selected = per_candidate.gather(1, index).squeeze(1)
                # The chosen masks are reconstructed once, `chunk` prompts at a time as in prompt_ious, and that
                # reconstruction is thresholded for every threshold and for the specificity.
                leaves = mb.leaves[b].to(selected.device)
                with_spec = 2 <= k <= max_spec_prompts
                ious = {float(t): [] for t in thresholds}
                pred = []
                for start in range(0, k, chunk):
                    reconstructed = foveator.reconstruct(
                        selected[start : start + chunk].permute(1, 0, 2, 3).float(), leaves, metadata
                    )
                    truth = gt[start : start + chunk]
                    for t in ious:
                        ious[t].append(_ious(reconstructed > t, truth))
                    if with_spec:
                        pred.append(reconstructed > 0.0)
                miou = {t: float(torch.cat(values).mean()) for t, values in ious.items()}
                best = torch.stack(
                    [
                        prompt_ious(foveator, per_candidate[:, m], leaves, metadata, gt, chunk)
                        for m in range(per_candidate.shape[1])
                    ]
                ).max(dim=0).values
                spec = prompt_specificity(torch.cat(pred), gt) if with_spec else None
                records.append({
                    "k": k, "miou": miou, "oracle": float(best.mean()),
                    "dice": float(out.dice[b]), "loss": float(out.total[b]), "spec": spec,
                })
    return records
