"""
Qualitative example for the notebook: ONE TimberSeg segment on which every model does mediocre work, with the mask each
model predicts (same protocol as run_single_prompt.py: the prompt is the center point of the segment, top-1 mask).

    python -m utilities.make_timberseg_example --root ~/eval_data --ours-v1 <run folder>@<checkpoint file> \\
        --ours-v2 <run folder>@<checkpoint file> --device cpu [--stt-weights stt-b.pth] [--reuse-baselines]

(run it from code/) writes ../results/timberseg_example.npz (a crop of the image at half resolution, the masks and the IoUs, computed at the
native resolution), which the notebook only plots: it needs neither the dataset nor the models.
--reuse-baselines takes the masks and IoUs of the five baselines from the npz already there (they do not change when our
models are retrained) and only runs our two models.
The segment (image images/000185.png, segment 15) was picked from results/cluster_single_prompt/*.jsonl: the five baselines have an
IoU between 0.53 and 0.60 on it and our two final models about 0.64; all of them segment only the lower part of a long
log.
"""

import argparse
import os

import numpy as np  # before torch: OMP error on some Anaconda setups

from utilities.dataset_loaders import load_dataset
from utilities.eval_protocol import center_point, mask_iou

IMAGE, SEGMENT, PAD, SCALE = "images/000185.png", 15, 250, 2
BASELINES = ("sam-b", "mobile-sam", "efficient-sam-s", "efficient-sam-ti", "stt-b")
OURS = ("ours-v1", "ours-v2")
MODELS = BASELINES + OURS
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "timberseg_example.npz")


def save_example(image, truth, point, predictions, path=OUT, kept=None):
    """predictions: {model: (H, W) bool}. Crops around the segment (PAD pixels around it), halves the resolution.
    kept: {model: (cropped mask, IoU)} taken from an earlier npz, stored as they are."""
    rows, cols = np.where(truth)
    y0, y1 = max(rows.min() - PAD, 0), min(rows.max() + PAD, truth.shape[0])
    x0, x1 = max(cols.min() - PAD, 0), min(cols.max() + PAD, truth.shape[1])
    crop = lambda a: np.ascontiguousarray(a[y0:y1:SCALE, x0:x1:SCALE])
    entries = dict(kept or {})
    entries.update({k: (crop(p), mask_iou(p, truth)) for k, p in predictions.items()})
    names = [m for m in MODELS if m in entries]
    np.savez_compressed(
        path,
        image=crop(image), truth=crop(truth), point=np.array([(point[0] - x0) / SCALE, (point[1] - y0) / SCALE]),
        models=np.array(names), iou=np.array([entries[m][1] for m in names]),
        **{f"mask_{m}": entries[m][0] for m in names},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--ours-v1", required=True, help="as in run_single_prompt.py: <run folder>@<checkpoint>")
    parser.add_argument("--ours-v2", required=True, help="as in run_single_prompt.py: <run folder>@<checkpoint>")
    parser.add_argument("--stt-weights", default=None, help="STT-B .pth for our models (downloaded if omitted)")
    parser.add_argument("--reuse-baselines", action="store_true", help="keep the baseline masks of the existing npz")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from runners.run_single_prompt import load_model

    item = {i.name: i for i in load_dataset("timberseg", args.root)}[IMAGE]
    image, masks = item.load()
    truth = masks[SEGMENT]
    point = center_point(truth)
    kept = {}
    if args.reuse_baselines:
        old = np.load(OUT)
        kept = {str(m): (old["mask_" + str(m)], float(i)) for m, i in zip(old["models"], old["iou"]) if str(m) in BASELINES}
        missing = set(BASELINES) - set(kept)
        assert not missing, f"baselines missing from {OUT}: {missing}"
    ours = {"ours-v1": args.ours_v1, "ours-v2": args.ours_v2}
    predictions = {}
    for name in MODELS:
        if name in kept:
            continue
        spec = "ours:" + ours[name] if name in ours else name
        model = load_model(spec, args.device, stt_weights=args.stt_weights)
        predictions[name] = model.predict(image, [point])[0]
        del model
    save_example(image, truth, point, predictions, kept=kept)
    print("saved", OUT, {m: round(mask_iou(p, truth), 4) for m, p in predictions.items()})


if __name__ == "__main__":
    main()
