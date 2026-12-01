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
A run that stops is resumed where it stopped (an image is skipped if the model already has records for it). As in
run_single_prompt.py, all the models are loaded at once, every image is loaded and prepared (center points, pairs) once
for all of them, and every record says which weights and short side it was made with. Each model prepares an image once
for all its passes (OursWrapper.session).
"""

import argparse
import math
import random
import sys
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np  # before torch: OMP error on some Anaconda setups

from stt_tools.dataset_loaders import load_dataset
from utilities.eval_protocol import center_point, mask_iou
from runners.run_single_prompt import load_model, split_alias
from runners.run_multi_prompt import read_records, segment_order
from stt_tools.image_loop import TimeLimit, evaluate_images
from stt_tools.options import Option, make_parser
from stt_tools.runner_options import SHARED, datasets_option, out_option

DEFAULT_DATASETS = ("lvis", "ndispark", "bbbc038", "timberseg")
DISTANCE_EDGES = (0.0, 0.1, 0.2, 0.4, math.inf)  # distance between the two prompts / longest side of the image

OPTIONS = [
    SHARED["root"].but(required=True),
    out_option("results_pairs.jsonl"),
    SHARED["models"].but(required=True, help="our models: ours:<run>@<checkpoint>=<alias>"),
    datasets_option(DEFAULT_DATASETS),
    Option("anchors", 4, help="anchor segments per image"),
    SHARED["device"],
    SHARED["seed"],
    SHARED["max-images"],
    SHARED["max-minutes"],
    SHARED["stt-weights"],
]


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


class ImageData(NamedTuple):
    """What every model of the run gets for one image: the center points of all its segments and the chosen pairs."""

    dataset: str
    name: str
    image: np.ndarray
    masks: List[np.ndarray]
    points: List[Tuple[int, int]]
    pairs: List[tuple]


def prepare_image(dataset: str, name: str, image, masks, anchors: int, seed: int) -> Optional[ImageData]:
    """None if the image has fewer than 2 segments."""
    if len(masks) < 2:
        return None
    points = [center_point(m) for m in masks]
    return ImageData(dataset, name, image, masks, points, choose_pairs(masks, points, dataset, name, anchors, seed))


def evaluate_pairs(model, data: Optional[ImageData]) -> List[dict]:
    """The records of one model on one image: [] if it has fewer than 2 segments."""
    if data is None:
        return []
    rho = float(model.predictor.foveator.rho)
    masks, points, pairs = data.masks, data.points, data.pairs
    height, width = data.image.shape[:2]
    longest = max(height, width)
    involved = sorted({i for a, b, _ in pairs for i in (a, b)})
    session = model.session(data.image)  # the image is prepared once for all its passes
    alone = dict(zip(involved, session.predict([points[i] for i in involved])))  # each segment with its point only

    def size(i):
        return math.sqrt(float(masks[i].sum())) / longest

    rows = []
    for a, b, band in pairs:
        together = session.predict_joint([points[a], points[b]])
        distance = math.dist(points[a], points[b])
        (ax, ay), (bx, by) = points[a], points[b]
        rows.append({
            "dataset": data.dataset, "image": data.name, "height": int(height), "width": int(width), "rho": rho,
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
    parser = make_parser(OPTIONS, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args = parser.parse_args(argv)

    all_items = {}
    for dataset in args.datasets:
        items = [i for i in load_dataset(dataset, args.root) if i.n_masks >= 2]
        if args.max_images:
            items = random.Random(args.seed).sample(items, len(items))[: args.max_images]
        all_items[dataset] = items
    deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
    models = []
    for spec, name in map(split_alias, args.models):
        model = load_model(spec, args.device, args.stt_weights)
        if not hasattr(model, "predict_joint"):
            raise SystemExit(f"{name} cannot take several prompts at once: this analysis is for our models")
        print(f"{name}: rho {float(model.predictor.foveator.rho)}", flush=True)
        models.append((name, model))

    def prepare(dataset, name, image, masks):
        return prepare_image(dataset, name, image, masks, args.anchors, args.seed)

    try:
        evaluate_images(models, all_items, args.out, read_records(args.out), prepare, evaluate_pairs, deadline)
    except TimeLimit:
        print("time limit reached: run the same command again to resume", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
