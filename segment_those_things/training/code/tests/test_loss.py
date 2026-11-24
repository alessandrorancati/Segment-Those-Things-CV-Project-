"""
Tests of `training/loss.py`: against a plain-Python reference of the formulas, and the
properties that matter (pixels without target ignored, padded prompts ignored, best candidate
only, IoU target without gradient, chunking / checkpointing invariance).
"""

import math

import pytest
import torch

from segment_those_things.training.code.core.loss import LossWeights, segmentation_loss

T = 4


def make_inputs(b=2, k=3, m=3, n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, k, m, n, T, T, generator=g) * 2
    iou_pred = torch.rand(b, k, m, generator=g)
    target = torch.rand(b, k, n, T, T, generator=g)
    weight = (torch.rand(b, n, T, T, generator=g) > 0.2).float()
    valid = torch.ones(b, k, dtype=torch.bool)
    return logits, iou_pred, target, weight, valid


def reference(logits, iou_pred, target, weight, valid, w, alpha=0.25, gamma=2.0):
    """Plain loops, python floats: one total per image."""
    out = []
    for i in range(logits.shape[0]):
        prompts = [j for j in range(logits.shape[1]) if valid[i, j]]
        n_w = max(1.0, float(weight[i].sum()))
        per_prompt = []
        for j in prompts:
            cands = []
            for c in range(logits.shape[2]):
                focal = inter = sp = sq = 0.0
                for u in range(logits.shape[3]):
                    for y in range(T):
                        for x in range(T):
                            if weight[i, u, y, x] == 0:
                                continue
                            z = float(logits[i, j, c, u, y, x])
                            q = float(target[i, j, u, y, x])
                            p = 1 / (1 + math.exp(-z))
                            bce = -(q * math.log(p) + (1 - q) * math.log(1 - p))
                            at = alpha * q + (1 - alpha) * (1 - q)
                            focal += at * abs(q - p) ** gamma * bce
                            inter += p * q
                            sp += p
                            sq += q
                focal /= n_w
                dice = 1 - (2 * inter + 1) / (sp + sq + 1)
                iou = inter / (sp + sq - inter + 1e-6)
                cands.append((w.focal * focal + w.dice * dice, float(iou_pred[i, j, c]), iou))
            best = min(cands, key=lambda t: t[0])
            mse = sum((p - e) ** 2 for _, p, e in cands) / len(cands)
            per_prompt.append(best[0] + w.iou * mse)
        out.append(sum(per_prompt) / len(per_prompt))
    return torch.tensor(out)


def test_matches_reference():
    inputs = make_inputs()
    w = LossWeights()
    out = segmentation_loss(*inputs, weights=w)
    torch.testing.assert_close(out.total, reference(*inputs, w), rtol=1e-4, atol=1e-5)


def test_matches_reference_with_other_weights():
    inputs = make_inputs(seed=3)
    w = LossWeights(focal=2.0, dice=0.5, iou=1.0)
    out = segmentation_loss(*inputs, weights=w)
    torch.testing.assert_close(out.total, reference(*inputs, w), rtol=1e-4, atol=1e-5)


def test_perfect_prediction_gives_zero_loss():
    logits, iou_pred, target, weight, valid = make_inputs()
    target = (target > 0.5).float()
    logits = 30.0 * (2 * target - 1).unsqueeze(2).expand_as(logits).contiguous()
    iou_pred = torch.ones_like(iou_pred)
    out = segmentation_loss(logits, iou_pred, target, weight, valid)
    assert out.focal.max() < 1e-6 and out.dice.max() < 1e-3 and out.iou.max() < 1e-3


def test_pixels_without_weight_are_ignored():
    logits, iou_pred, target, weight, valid = make_inputs()
    logits.requires_grad_(True)
    base = segmentation_loss(logits, iou_pred, target, weight, valid)
    base.total.sum().backward()
    grad = logits.grad.clone()

    off = weight == 0
    assert off.any()
    logits2 = logits.detach().clone()
    target2 = target.clone()
    mask = off[:, None, None].expand_as(logits2)
    logits2[mask] = 7.0
    target2[off[:, None].expand_as(target2)] = 0.9
    logits2.requires_grad_(True)
    other = segmentation_loss(logits2, iou_pred, target2, weight, valid)
    other.total.sum().backward()

    torch.testing.assert_close(other.total, base.total)
    assert (grad[mask] == 0).all() and (logits2.grad[mask] == 0).all()


def test_padded_prompts_and_rows_are_ignored():
    logits, iou_pred, target, weight, valid = make_inputs(b=2, k=3, n=5)
    valid[1, 1:] = False  # image 1 has a single real prompt
    weight[1, 3:] = 0  # image 1 has 3 real leaves (rows 3, 4 are batch padding)
    logits.requires_grad_(True)
    out = segmentation_loss(logits, iou_pred, target, weight, valid)
    out.total.sum().backward()

    single = segmentation_loss(
        logits[1:2, :1, :, :3].detach(),
        iou_pred[1:2, :1],
        target[1:2, :1, :3],
        weight[1:2, :3],
        valid[1:2, :1],
    )
    torch.testing.assert_close(out.total[1], single.total[0])
    assert (logits.grad[1, 1:] == 0).all()
    assert (logits.grad[1, :, :, 3:] == 0).all()


def test_only_the_best_candidate_gets_mask_gradient():
    logits, iou_pred, target, weight, valid = make_inputs(b=1, k=1, n=4)
    target = (target > 0.5).float()
    logits = torch.randn_like(logits)
    logits[0, 0, 1] = 8.0 * (2 * target[0, 0] - 1)  # candidate 1 is nearly perfect
    logits.requires_grad_(True)
    w = LossWeights(iou=0.0)
    out = segmentation_loss(logits, iou_pred, target, weight, valid, weights=w)
    out.total.sum().backward()
    assert (logits.grad[0, 0, 0] == 0).all() and (logits.grad[0, 0, 2] == 0).all()
    assert (logits.grad[0, 0, 1] != 0).any()

    alone = segmentation_loss(
        logits[:, :, 1:2].detach(), iou_pred[:, :, 1:2], target, weight, valid, weights=w
    )
    torch.testing.assert_close(out.total, alone.total)


def test_iou_target_has_no_gradient_and_all_candidates_get_iou_gradient():
    logits, iou_pred, target, weight, valid = make_inputs(b=1, k=2)
    logits.requires_grad_(True)
    iou_pred.requires_grad_(True)
    w = LossWeights(focal=0.0, dice=0.0, iou=1.0)
    out = segmentation_loss(logits, iou_pred, target, weight, valid, weights=w)
    out.total.sum().backward()
    assert (logits.grad == 0).all()  # the expected IoU is a label
    assert (iou_pred.grad != 0).all()  # every candidate of every prompt is regressed


@pytest.mark.parametrize("chunk,ckpt", [(1, True), (2, True), (None, True), (1, False)])
def test_chunking_and_checkpointing_do_not_change_loss_or_gradients(chunk, ckpt):
    inputs = make_inputs(b=2, k=5, n=6, seed=5)

    def run(**kw):
        logits = inputs[0].clone().requires_grad_(True)
        out = segmentation_loss(logits, *inputs[1:], **kw)
        out.total.sum().backward()
        return out.total.detach(), logits.grad

    ref_total, ref_grad = run(prompt_chunk=None, use_checkpoint=False)
    total, grad = run(prompt_chunk=chunk, use_checkpoint=ckpt)
    torch.testing.assert_close(total, ref_total, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-4, atol=1e-7)


def test_bfloat16_logits_are_accepted():
    logits, iou_pred, target, weight, valid = make_inputs()
    out = segmentation_loss(logits.bfloat16(), iou_pred.bfloat16(), target, weight, valid)
    assert out.total.dtype == torch.float32 and torch.isfinite(out.total).all()


def test_validation_errors():
    logits, iou_pred, target, weight, valid = make_inputs()
    with pytest.raises(ValueError):
        segmentation_loss(logits, iou_pred, target[:, :, :4], weight, valid)
    bad = valid.clone()
    bad[0, 0] = False  # a hole before a valid prompt
    with pytest.raises(ValueError):
        segmentation_loss(logits, iou_pred, target, weight, bad)
    with pytest.raises(ValueError):
        segmentation_loss(logits, iou_pred, target, weight, valid, prompt_chunk=0)
