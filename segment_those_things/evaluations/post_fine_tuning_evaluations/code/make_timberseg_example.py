"""
Qualitative example for the notebook: ONE TimberSeg segment on which every model does mediocre work, with the mask each
model predicts (same protocol as run_evaluation.py: the prompt is the center point of the segment, top-1 mask).

    python make_timberseg_example.py --root ~/eval_data --ours <run folder>@<checkpoint file> --device cpu

writes results/timberseg_example.npz (a crop of the image at half resolution, the masks and the IoUs, computed at the
native resolution), which the notebook only plots: it needs neither the dataset nor the models.
The segment (image images/000185.png, segment 15) was picked from results/cluster/*.jsonl: the six models have an IoU
between 0.53 and 0.60 on it, all of them segment only the lower part of a long log.
"""

import argparse
import os

import numpy as np  # before torch: OMP error on some Anaconda setups

from datasets_eval import load_dataset
from eval_protocol import center_point, mask_iou

IMAGE, SEGMENT, PAD, SCALE = "images/000185.png", 15, 250, 2
MODELS = ("sam-b", "mobile-sam", "efficient-sam-s", "efficient-sam-ti", "stt-b", "ours-v2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "timberseg_example.npz")


def save_example(image, truth, point, predictions, path=OUT):
    """predictions: {model: (H, W) bool}. Crops around the segment (PAD pixels around it), halves the resolution."""
    rows, cols = np.where(truth)
    y0, y1 = max(rows.min() - PAD, 0), min(rows.max() + PAD, truth.shape[0])
    x0, x1 = max(cols.min() - PAD, 0), min(cols.max() + PAD, truth.shape[1])
    crop = lambda a: np.ascontiguousarray(a[y0:y1:SCALE, x0:x1:SCALE])
    np.savez_compressed(
        path,
        image=crop(image), truth=crop(truth), point=np.array([(point[0] - x0) / SCALE, (point[1] - y0) / SCALE]),
        models=np.array(list(predictions)), iou=np.array([mask_iou(p, truth) for p in predictions.values()]),
        **{f"mask_{k}": crop(p) for k, p in predictions.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--ours", required=True, help="our model as in run_evaluation.py: <run folder>@<checkpoint>")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from run_evaluation import load_model

    item = {i.name: i for i in load_dataset("timberseg", args.root)}[IMAGE]
    image, masks = item.load()
    truth = masks[SEGMENT]
    point = center_point(truth)
    predictions = {}
    for name in MODELS:
        model = load_model("ours:" + args.ours if name == "ours-v2" else name, args.device)
        predictions[name] = model.predict(image, [point])[0]
        del model
    save_example(image, truth, point, predictions)
    print("saved", OUT)


if __name__ == "__main__":
    main()
