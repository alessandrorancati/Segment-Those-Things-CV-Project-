"""
Multi-prompt evaluation: mIoU when an image is prompted with k points, k = 1 ... 16, each point on a DIFFERENT segment.

    python -m runners.run_multi_prompt --root /path/to/eval_data --out results_multi.jsonl \\
        --models sam-b mobile-sam efficient-sam-ti efficient-sam-s ours:runs/x@best.pt=ours-v2 \\
        --datasets lvis ndispark bbbc038 timberseg
    python -m runners.run_multi_prompt --out results_multi.jsonl --table          # only the table, from the records

STT-B is left out: it cannot take more than one prompt. The protocol:

- an image takes part if it has at least 2 segments; for each image the segments are put in a random order (fixed
  seed, the same for every model), and the first k of that order are the ones prompted at k. The sets are nested: the
  segments at k are those at k-1 plus one;
- the prompt of a segment is its center point (eval_protocol.center_point), as in the single-prompt evaluation;
- a model with `predict_joint` (ours) gets the k points ALL AT ONCE, in one pass, for k = 2 ... (mode "joint"); every
  prompted segment is also evaluated ALONE, with its point only (k = 1, mode "alone"): these records are the
  reference of the paired analyses of the notebook (the same segment alone and together with other prompts) and the
  data of the analysis by object size. A model that handles one point per object (SAM, MobileSAM, EfficientSAM)
  answers every point on its own, so its mask of a segment does not depend on k: it is evaluated once per segment
  (records with k = 1, mode "indep") and the curve for k is built afterwards;
- the score at k is the IoU with the whole ground-truth segment, averaged over the k segments of every image that has
  at least k segments. Different k therefore use different sets of images (fewer and fewer: the curve of a model that
  does not depend on k is not flat, because the images change); `curves` shows the number of images and can restrict
  every k to the images that reach `kmax` (`fixed_images=True`).

One JSON line per (image, k, segment); a run that stops is resumed where it stopped (an image is skipped if the model
already has records for it).
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np  # before torch: OMP error on some Anaconda setups

from utilities.dataset_loaders import load_dataset
from utilities.eval_protocol import center_point, mask_iou
from runners.run_single_prompt import load_model, split_alias

DEFAULT_DATASETS = ("lvis", "ndispark", "bbbc038", "timberseg")
KMAX = 16
MIN_IMAGES = 50  # a point of a curve is shown only if at least this many images stand behind it


def read_records(path: str) -> List[dict]:
    """The records of a file; a last line cut by an interruption is skipped."""
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def segment_order(dataset: str, image: str, n: int, kmax: int, seed: int) -> List[int]:
    """The first kmax segments of a random order of 0..n-1 that depends only on (seed, dataset, image)."""
    order = list(range(n))
    random.Random(f"{seed}/{dataset}/{image}").shuffle(order)
    return order[:kmax]


def evaluate_image(model, joint: bool, dataset: str, name: str, image, masks, kmax: int, seed: int) -> List[dict]:
    """The records of one image: [] if it has fewer than 2 segments."""
    if len(masks) < 2:
        return []
    chosen = segment_order(dataset, name, len(masks), kmax, seed)
    points = [center_point(masks[i]) for i in chosen]
    # A prompt is ambiguous when its point also lies inside another of the prompted segments. `inside_of` lists the
    # positions (in the order) of the segments that contain the point: at k it matters only for the positions < k.
    inside_of = [[p for p, o in enumerate(chosen) if o != i and bool(masks[o][y, x])]
                 for i, (x, y) in zip(chosen, points)]
    base = {"model": None, "dataset": dataset, "image": name, "n_segments": len(masks),
            "height": int(image.shape[0]), "width": int(image.shape[1])}

    def record(k, j, mask, mode):
        truth = masks[chosen[j]]
        return {
            **base, "k": k, "segment": j, "mode": mode, "point": list(points[j]), "area": int(truth.sum()),
            "point_in_other": bool(inside_of[j]), "inside_of": inside_of[j], "iou": mask_iou(mask, truth),
        }

    rows = []
    if joint:
        alone = model.predict(image, points)  # every segment with its own point only (one pass per point)
        rows += [record(1, j, alone[j], "alone") for j in range(len(chosen))]
        for k in range(2, len(chosen) + 1):
            predicted = model.predict_joint(image, points[:k])
            rows += [record(k, j, predicted[j], "joint") for j in range(k)]
    else:
        predicted = model.predict(image, points)
        rows += [record(1, j, predicted[j], "indep") for j in range(len(chosen))]
    return rows


def curves(records: Sequence[dict], dataset: str, models: Sequence[str], kmax: int = KMAX,
           min_images: int = MIN_IMAGES, fixed_images: bool = False) -> Dict[str, Dict[int, tuple]]:
    """
    {model: {k: (mIoU, number of images)}} for k = 2 ... kmax, only the k with at least `min_images` images.
    Only the images that EVERY model has finished count, so that the models are compared on the same images. With
    `fixed_images` every k uses only the images that have at least `kmax` segments.
    """
    per_model = {m: [r for r in records if r["model"] == m and r["dataset"] == dataset] for m in models}
    done = [{r["image"] for r in rows} for rows in per_model.values() if rows]
    common = set.intersection(*done) if done else set()
    n_segments = {r["image"]: r["n_segments"] for rows in per_model.values() for r in rows}
    out: Dict[str, Dict[int, tuple]] = {}
    for model, rows in per_model.items():
        joint = any(r["mode"] == "joint" for r in rows)
        by_image: Dict[str, Dict[tuple, float]] = defaultdict(dict)
        for r in rows:
            # a joint model's curve uses its joint records; the "alone" ones are for the paired analyses
            if r["image"] in common and r["mode"] == ("joint" if joint else "indep"):
                by_image[r["image"]][(r["k"], r["segment"])] = r["iou"]
        points = {}
        for k in range(2, kmax + 1):
            values, images = [], 0
            for image, iou in by_image.items():
                n = min(n_segments[image], kmax)
                if n < k or (fixed_images and n < kmax):
                    continue
                if joint:
                    got = [iou.get((k, j)) for j in range(k)]
                else:
                    got = [iou.get((1, j)) for j in range(k)]
                if any(v is None for v in got):
                    continue
                values += got
                images += 1
            if images >= min_images:
                points[k] = (float(np.mean(values)), images)
        out[model] = points
    return out


def format_curves(records, dataset: str, models: Sequence[str], **kwargs) -> str:
    table = curves(records, dataset, models, **kwargs)
    ks = sorted({k for pts in table.values() for k in pts})
    if not ks:
        return f"{dataset}: no k with enough images"
    lines = [f"{dataset}: mIoU by number of prompts k (images behind each k in the last row)"]
    lines.append("%-18s" % "model" + "".join("%7d" % k for k in ks))
    for model, pts in table.items():
        lines.append("%-18s" % model + "".join("%7s" % ("%.3f" % pts[k][0] if k in pts else "-") for k in ks))
    counts = [max((pts[k][1] for pts in table.values() if k in pts), default=0) for k in ks]
    lines.append("%-18s" % "images" + "".join("%7d" % c for c in counts))
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", help="folder prepared by download_datasets.py")
    parser.add_argument("--out", default="results_multi.jsonl")
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kmax", type=int, default=KMAX)
    parser.add_argument("--seed", type=int, default=0, help="seed of the order of the segments (and of --max-images)")
    parser.add_argument("--max-images", type=int, default=None, help="a random sample of N images per dataset")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="stop cleanly after this time (exit code 3): the same command resumes where it stopped")
    parser.add_argument("--stt-weights", default=None, help="STT-B .pth for our models (downloaded if omitted)")
    parser.add_argument("--min-images", type=int, default=MIN_IMAGES, help="images needed to show a k in the table")
    parser.add_argument("--ours-short-side", type=int, default=None,
                        help="our models only: bring every image to this length of its short side (the training scale, "
                             "1500 for SA-1B) before the model; masks come back to the native size. Default: native")
    parser.add_argument("--table", action="store_true", help="print the table of the records in --out and exit")
    args = parser.parse_args(argv)

    if not args.table:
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
            if name.startswith("stt"):
                raise SystemExit("STT-B cannot take several prompts: it is not part of the multi-prompt evaluation")
            model = load_model(spec, args.device, args.stt_weights, args.ours_short_side)
            joint = hasattr(model, "predict_joint")
            for dataset, items in all_items.items():
                print(f"{name} on {dataset}: {len(items)} images", flush=True)
                started = time.time()
                with open(args.out, "a", encoding="utf8") as out:
                    for i, item in enumerate(items):
                        if (name, dataset, item.name) in done:
                            continue
                        if deadline is not None and time.time() > deadline:
                            print("time limit reached: run the same command again to resume", flush=True)
                            sys.exit(3)
                        image, masks = item.load()
                        rows = evaluate_image(model, joint, dataset, item.name, image, masks, args.kmax, args.seed)
                        for r in rows:
                            r["model"] = name
                        out.write("".join(json.dumps(r) + "\n" for r in rows))
                        out.flush()
                        if (i + 1) % 50 == 0:
                            print(f"  {name} {dataset}: {i + 1}/{len(items)} images, {time.time() - started:.0f}s",
                                  flush=True)
            del model
    records = read_records(args.out)
    models = list(dict.fromkeys(r["model"] for r in records))
    for dataset in args.datasets:
        print(format_curves(records, dataset, models, kmax=args.kmax, min_images=args.min_images))
        print()


if __name__ == "__main__":
    main()
