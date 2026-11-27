"""
Interference between two prompts as a function of their distance (only our models: they take several prompts at once).

    python -m runners.run_distance_interference --root /path/to/eval_data --out results_pairs.jsonl \\
        --models ours:runs/v1@best.pt=ours-v1 ours:runs/v2@best.pt=ours-v2 --datasets lvis ndispark bbbc038 timberseg

For every image with at least 2 segments:

- the ANCHORS are the first `--anchors` segments of the same random order (fixed seed) used by run_multi_prompt.py;
- for an anchor A, every other segment B of the image is a candidate PARTNER. The distance between their prompts (the
  center points of the two segments) is measured relative to the longest side L of the image, d / L, and the
  candidates are grouped in the bands of DISTANCE_EDGES (< 0.1, 0.1-0.2, 0.2-0.4, > 0.4). In every band
  that has candidates ONE partner is drawn at random (fixed seed): so each anchor is seen with partners at increasing
  distance, as far as the image allows (distances cannot be chosen freely: they are those of the annotations);
- the model segments A alone (its point only) and B alone, and then A and B together, in one pass with the two points.
  The quantity of interest is the change of the IoU of A: IoU(A with B) - IoU(A alone), on the same segment A.

One JSON line per (anchor, partner) pair with both IoUs of A and of B, their sizes, the distance (in pixels and relative
to the longest side) and whether the prompt of one lies inside the other segment (ambiguous pair).
A run that stops is resumed where it stopped (an image is skipped if the model already has records for it).
"""

import argparse
import json
import math
import random
import sys
import time
from typing import Dict, List

import numpy as np  # before torch: OMP error on some Anaconda setups

from utilities.dataset_loaders import load_dataset
from utilities.eval_protocol import center_point, mask_iou
from runners.run_single_prompt import load_model, split_alias
from runners.run_multi_prompt import read_records, segment_order

DEFAULT_DATASETS = ("lvis", "ndispark", "bbbc038", "timberseg")
DISTANCE_EDGES = (0.0, 0.1, 0.2, 0.4, math.inf)  # distance between the two prompts / longest side of the image


def distance_band(distance_rel: float) -> int:
    for band in range(len(DISTANCE_EDGES) - 1):
        if DISTANCE_EDGES[band] <= distance_rel < DISTANCE_EDGES[band + 1]:
            return band
    raise ValueError(distance_rel)


def choose_pairs(masks, points, dataset: str, name: str, anchors: int, seed: int) -> List[tuple]:
    """
    [(anchor, partner, band)]: for each of the first `anchors` segments of the random order, one partner per
    distance band that has candidates. `points[i]` is the center point of segment i.
    """
    height, width = masks[0].shape
    longest = max(height, width)
    order = segment_order(dataset, name, len(masks), len(masks), seed)
    pairs = []
    for a in order[:anchors]:
        bands: Dict[int, List[int]] = {}
        for b in range(len(masks)):
            if b != a:
                d = math.dist(points[a], points[b]) / longest
                bands.setdefault(distance_band(d), []).append(b)
        for band in sorted(bands):
            partner = random.Random(f"{seed}/{dataset}/{name}/{a}/{band}").choice(bands[band])
            pairs.append((a, partner, band))
    return pairs


def evaluate_pairs(model, rho: float, dataset: str, name: str, image, masks, anchors: int, seed: int) -> List[dict]:
    """The records of one image: [] if it has fewer than 2 segments."""
    if len(masks) < 2:
        return []
    points = [center_point(m) for m in masks]
    pairs = choose_pairs(masks, points, dataset, name, anchors, seed)
    height, width = image.shape[:2]
    longest = max(height, width)
    involved = sorted({i for a, b, _ in pairs for i in (a, b)})
    alone = dict(zip(involved, model.predict(image, [points[i] for i in involved])))  # each segment with its point only

    def size(i):
        return math.sqrt(float(masks[i].sum())) / longest

    rows = []
    for a, b, band in pairs:
        together = model.predict_joint(image, [points[a], points[b]])
        distance = math.dist(points[a], points[b])
        (ax, ay), (bx, by) = points[a], points[b]
        rows.append({
            "model": None, "dataset": dataset, "image": name, "height": int(height), "width": int(width), "rho": rho,
            "anchor": a, "partner": b, "band": band,
            "distance_px": distance, "distance_rel": distance / longest,
            "size_a": size(a), "size_b": size(b), "area_a": int(masks[a].sum()), "area_b": int(masks[b].sum()),
            "point_a": [ax, ay], "point_b": [bx, by],
            "ambiguous": bool(masks[b][ay, ax]) or bool(masks[a][by, bx]),
            "iou_a_alone": mask_iou(alone[a], masks[a]), "iou_a_pair": mask_iou(together[0], masks[a]),
            "iou_b_alone": mask_iou(alone[b], masks[b]), "iou_b_pair": mask_iou(together[1], masks[b]),
        })
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="folder prepared by download_datasets.py")
    parser.add_argument("--out", default="results_pairs.jsonl")
    parser.add_argument("--models", nargs="+", required=True, help="our models: ours:<run>@<checkpoint>=<alias>")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--anchors", type=int, default=4, help="anchor segments per image")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None, help="a random sample of N images per dataset")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="stop cleanly after this time (exit code 3): the same command resumes where it stopped")
    parser.add_argument("--stt-weights", default=None, help="STT-B .pth for our models (downloaded if omitted)")
    args = parser.parse_args(argv)

    done = {(r["model"], r["dataset"], r["image"]) for r in read_records(args.out)}
    all_items = {}
    for dataset in args.datasets:
        items = [i for i in load_dataset(dataset, args.root) if i.n_masks >= 2]
        if args.max_images:
            items = random.Random(args.seed).sample(items, len(items))[: args.max_images]
        all_items[dataset] = items
    deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
    for spec in args.models:
        spec, name = split_alias(spec)
        model = load_model(spec, args.device, args.stt_weights)
        if not hasattr(model, "predict_joint"):
            raise SystemExit(f"{name} cannot take several prompts at once: this analysis is for our models")
        rho = float(model.predictor.foveator.rho)
        for dataset, items in all_items.items():
            print(f"{name} (rho {rho}) on {dataset}: {len(items)} images", flush=True)
            started = time.time()
            with open(args.out, "a", encoding="utf8") as out:
                for i, item in enumerate(items):
                    if (name, dataset, item.name) in done:
                        continue
                    if deadline is not None and time.time() > deadline:
                        print("time limit reached: run the same command again to resume", flush=True)
                        sys.exit(3)
                    image, masks = item.load()
                    rows = evaluate_pairs(model, rho, dataset, item.name, image, masks, args.anchors, args.seed)
                    for r in rows:
                        r["model"] = name
                    out.write("".join(json.dumps(r) + "\n" for r in rows))
                    out.flush()
                    if (i + 1) % 50 == 0:
                        print(f"  {name} {dataset}: {i + 1}/{len(items)} images, {time.time() - started:.0f}s",
                              flush=True)
        del model


if __name__ == "__main__":
    main()
