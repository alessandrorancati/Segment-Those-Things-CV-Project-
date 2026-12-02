"""
Diagnostics of a run from a checkpoint: where is the quality lost?

    python -m training.rho_analysis.diagnostics runs/v1_rho0.2 [--images 200]

It re-evaluates the validation images of the run (same ones, same prompts) and prints:

  1. the mIoU for several thresholds on the logit: if it is much higher for a negative threshold the
     model is right but too cautious (it produces masks that are too small);
  2. the mIoU of the candidate chosen by the model against the best of its 3 candidates: if the
     second is much higher, the problem is the choice (the predicted IoU), not the masks;
  3. the results by number of prompts K: where the model fails (many prompts? few?);
  4. whether the model tells the prompts apart: the mask of a prompt against its own target and against
     the targets of the other prompts.

It needs a GPU (a few minutes); it changes nothing. The text it prints is read back by `compare_rho.py`.
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np  # noqa: F401  (before torch: OMP error on some Anaconda setups)
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from ..code.evaluate import evaluate_detailed
from ..code.sa1b import SA1BDataset, StepCollator, validation_items
from ..code.stt_weights import load_stt_weights
from ..code.train import MODELS, load_trainable, single_thread_worker

THRESHOLDS = (-3.0, -2.0, -1.0, 0.0, 1.0)
# K <= 16 is the training limit of the project, so it is split finely (5-8, 9-12, 13-16); larger K are kept coarse.
BUCKETS = ((1, 1), (2, 4), (5, 8), (9, 12), (13, 16), (17, 64), (65, 100))
SPEC_BUCKETS = ((2, 2), (3, 4), (5, 16))


def summarize(records: List[dict]) -> Dict[str, object]:
    """Aggregates the per-image records (see evaluate_detailed)."""
    thresholds = sorted(records[0]["miou"])
    out: Dict[str, object] = {
        "images": len(records),
        "miou_by_threshold": {
            t: float(np.mean([r["miou"][t] for r in records])) for t in thresholds
        },
        "oracle": float(np.mean([r["oracle"] for r in records])),
        "dice": float(np.mean([r["dice"] for r in records])),
        "by_k": {},
    }
    specs = [r["spec"] for r in records if r.get("spec")]
    if specs:
        out["specificity"] = {
            key: float(np.mean([s[key] for s in specs]))
            for key in ("own", "other", "pred_similarity", "gt_similarity")
        }
        out["specificity"]["images"] = len(specs)
        out["specificity_by_k"] = {}
        for lo, hi in SPEC_BUCKETS:
            sel = [r["spec"] for r in records if r.get("spec") and lo <= r["k"] <= hi]
            if sel:
                out["specificity_by_k"][(lo, hi)] = {
                    key: float(np.mean([s[key] for s in sel]))
                    for key in ("own", "other", "pred_similarity", "gt_similarity")
                }
                out["specificity_by_k"][(lo, hi)]["images"] = len(sel)
    for lo, hi in BUCKETS:
        sel = [r for r in records if lo <= r["k"] <= hi]
        if sel:
            out["by_k"][(lo, hi)] = {
                "images": len(sel),
                "miou": float(np.mean([r["miou"][0.0] for r in sel])),
                "oracle": float(np.mean([r["oracle"] for r in sel])),
                "dice": float(np.mean([r["dice"] for r in sel])),
            }
    return out


def report(summary: Dict[str, object]) -> List[str]:
    lines = [f"Images evaluated: {summary['images']}", ""]
    lines.append("1) mIoU as a function of the logit threshold (0 = probability 0.5)")
    for t, v in summary["miou_by_threshold"].items():
        lines.append("   threshold %+.0f   mIoU %.3f" % (t, v))
    lines += ["", "2) Candidate chosen by the model and best of the 3 (threshold 0)"]
    lines.append("   chosen by the model   mIoU %.3f" % summary["miou_by_threshold"][0.0])
    lines.append("   best of the 3         mIoU %.3f" % summary["oracle"])
    lines += ["", "3) By number of prompts K (threshold 0)"]
    lines.append("   %-9s %7s %8s %9s %8s" % ("K", "images", "mIoU", "best", "Dice"))
    for (lo, hi), v in summary["by_k"].items():
        name = str(lo) if lo == hi else f"{lo}-{hi}"
        lines.append("   %-9s %7d %8.3f %9.3f %8.3f" % (name, v["images"], v["miou"], v["oracle"], v["dice"]))
    lines.append("")
    spec = summary.get("specificity")
    if spec:
        lines.append("4) Does the model tell the prompts apart? (%d images with 2-16 prompts, threshold 0)" % spec["images"])
        lines.append("   IoU of the mask of a prompt with ITS OWN target:                %.3f" % spec["own"])
        lines.append("   IoU with the best of the targets of the OTHER prompts:          %.3f" % spec["other"])
        lines.append("   similarity between the PREDICTED masks of different prompts:    %.3f" % spec["pred_similarity"])
        lines.append("   similarity between the TRUE masks of different prompts (reference): %.3f" % spec["gt_similarity"])
        lines.append("   (if the model ignored which prompt it is solving: the predicted similarity would be")
        lines.append("    much higher than the true one, and the two IoU above almost equal)")
        lines.append("")
        lines.append("   By band of K:      %-7s %7s %10s %10s %12s %12s" % (
            "K", "images", "own", "others", "pred.sim.", "true sim."))
        for (lo, hi), v in summary.get("specificity_by_k", {}).items():
            name = str(lo) if lo == hi else f"{lo}-{hi}"
            lines.append("                      %-7s %7d %10.3f %10.3f %12.3f %12.3f" % (
                name, v["images"], v["own"], v["other"], v["pred_similarity"], v["gt_similarity"]))
        lines.append("")
    lines.append("Dice (mask loss, best candidate) on all the images: %.3f" % summary["dice"])
    return lines


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run", help="folder of the run (with config.json and the checkpoint)")
    p.add_argument("--checkpoint", default="last.pt")
    p.add_argument("--images", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    with open(os.path.join(args.run, "config.json"), encoding="utf8") as f:
        cfg = json.load(f)
    device = torch.device(args.device)
    amp = device.type == "cuda"

    foveator = Foveator(rho=cfg["rho"])
    val_max_prompts = cfg.get("val_max_prompts") or cfg["max_prompts"]
    dataset = SA1BDataset(
        cfg["tars"], foveator, max_prompts=max(cfg["max_prompts"], val_max_prompts)
    )
    val_indices = list(range(cfg["val_images"]))
    items = validation_items(val_indices, val_max_prompts, cfg["val_seed"])[: args.images]
    chunks = [items[i : i + 16] for i in range(0, len(items), 16)]
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=chunks, collate_fn=StepCollator(cfg["budget"], cfg["max_images"]),
        num_workers=args.workers, worker_init_fn=single_thread_worker,
    )

    model = MODELS[cfg["model"]](
        decoder_prompt_as_token=cfg.get("prompt_as_token", False),
        decoder_per_prompt_decoding=cfg.get("per_prompt_decoding", False),
        decoder_shared_mlp_position=cfg.get("shared_mlp_position", False),
    )
    load_stt_weights(model, cfg["stt_weights"])
    checkpoint = torch.load(os.path.join(args.run, args.checkpoint), map_location="cpu", weights_only=False)
    load_trainable(model, checkpoint["trainable"])
    model.to(device)
    print(f"Run {args.run}, checkpoint {args.checkpoint}, step {checkpoint['step']}")

    records = evaluate_detailed(model, foveator, loader, device, amp, thresholds=THRESHOLDS)
    print("\n".join(report(summarize(records))))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
