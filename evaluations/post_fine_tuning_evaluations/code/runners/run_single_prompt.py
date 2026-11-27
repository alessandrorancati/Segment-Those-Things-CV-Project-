"""
Zero-shot single point valid mask evaluation: one table of mIoU, models x datasets, in the style of the table of STT.

    python -m runners.run_single_prompt --root /path/to/eval_data --out results.jsonl \\
        --models stt-b sam-b mobile-sam efficient-sam-ti efficient-sam-s ours:runs/rho0.1@last.pt=ours-v2 \\
        --datasets ndd20 timberseg egohos zerowaste
    python -m runners.run_single_prompt --out results.jsonl --table          # only the table, from the records

For every segment of every image: the prompt is its center point (eval_protocol.center_point), the model answers with
its own top-1 mask, the score is the IoU with the whole ground-truth segment at native resolution. The mIoU of a
dataset is the mean over ALL its segments (not over images). One JSON line per segment is appended to --out; a run
that stops is resumed where it stopped (an image is skipped if all its segments of that model are already there).
Use --max-images for a quick check, and a GPU for the real run.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np  # before torch: OMP error on some Anaconda setups

from utilities.dataset_loaders import load_dataset, subsample
from utilities.eval_protocol import center_point, mask_iou

DEFAULT_DATASETS = ("ndd20", "timberseg", "egohos", "zerowaste")


def read_records(path: str):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(records):
    """{model: {dataset: (mIoU, number of segments)}}, the mean over the segments of each dataset."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in records:
        scores[r["model"]][r["dataset"]].append(r["iou"])
    return {m: {d: (float(np.mean(v)), len(v)) for d, v in by.items()} for m, by in scores.items()}


def table_frame(records, datasets=None):
    """The same table as format_table, as a pandas DataFrame: one row per model, one column per dataset plus the
    mean (NaN where a model lacks a dataset), and a last row 'segments' with the number of segments per dataset."""
    import pandas as pd

    table = summarize(records)
    datasets = list(datasets or sorted({d for by in table.values() for d in by}))
    df = pd.DataFrame(
        {d: {m: by[d][0] for m, by in table.items() if d in by} for d in datasets}, index=list(table), columns=datasets
    )
    df["mean"] = df[datasets].mean(axis=1, skipna=False)
    df.index.name = "model"
    df.loc["segments"] = [max((by[d][1] for by in table.values() if d in by), default=0) for d in datasets] + [float("nan")]
    return df


def format_table(records, datasets=None) -> str:
    table = summarize(records)
    datasets = list(datasets or sorted({d for by in table.values() for d in by}))
    header = ["model"] + datasets + ["mean"]
    rows = []
    for model, by in table.items():
        values = [by[d][0] if d in by else None for d in datasets]
        present = [v for v in values if v is not None]
        rows.append(
            [model]
            + ["%.3f" % v if v is not None else "-" for v in values]
            + ["%.3f" % np.mean(present) if len(present) == len(datasets) else "-"]
        )
    counts = ["segments"] + [
        str(max((by[d][1] for by in table.values() if d in by), default=0)) for d in datasets
    ]
    widths = [max(len(str(c)) for c in col) for col in zip(header, counts, *rows)]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(row, widths)) for row in [header, *rows, counts]]
    return "\n".join(lines)


def split_alias(name: str):
    """'ours:<run>@<checkpoint>=ours-v2' -> ('ours:<run>@<checkpoint>', 'ours-v2'): the records carry the alias."""
    spec, _, alias = name.partition("=")
    return spec, alias or spec


def load_model(name: str, device: str, stt_weights=None, ours_short_side=None):
    if name.startswith("ours:"):
        from wrappers.ours_wrapper import load_ours

        run_dir, _, checkpoint = name[len("ours:"):].partition("@")  # ours:<run folder>[@<checkpoint file>]
        return load_ours(run_dir, checkpoint or "last.pt", device, stt_weights=stt_weights, name=name,
                         short_side=ours_short_side)
    from wrappers.baselines_wrapper import load_baseline

    return load_baseline(name, device)


class TimeLimit(Exception):
    """Raised between two images when --max-minutes has passed: everything written so far is kept."""


def evaluate_model(model, name, dataset, items, out_path, done, log_every=50, deadline=None):
    started = time.time()
    with open(out_path, "a", encoding="utf8") as out:
        for i, item in enumerate(items):
            if (name, dataset, item.name) in done:
                continue
            if deadline is not None and time.time() > deadline:
                raise TimeLimit
            image, masks = item.load()
            points = [center_point(m) for m in masks]
            predicted = model.predict(image, points) if points else []
            for k, (mask, truth, point) in enumerate(zip(predicted, masks, points)):
                out.write(
                    json.dumps(
                        {
                            "model": name, "dataset": dataset, "image": item.name, "segment": k,
                            "point": list(point), "area": int(truth.sum()),
                            "height": image.shape[0], "width": image.shape[1],
                            "iou": mask_iou(mask, truth),
                        }
                    )
                    + "\n"
                )
            out.flush()
            if (i + 1) % log_every == 0:
                print(f"  {name} {dataset}: {i + 1}/{len(items)} images, {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", help="folder prepared by download_datasets.py")
    parser.add_argument("--out", default="results.jsonl")
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-images", type=int, default=None, help="a random sample of N images of each dataset (quick check, fixed seed)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the subsample of the large datasets")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="stop cleanly after this time (exit code 3): the same command resumes where it stopped")
    parser.add_argument("--stt-weights", default=None, help="STT-B .pth for our models (downloaded if omitted)")
    parser.add_argument("--ours-short-side", type=int, default=None,
                        help="our models only: bring every image to this length of its short side (the training scale, "
                             "1500 for SA-1B) before the model; masks come back to the native size. Default: native")
    parser.add_argument("--table", action="store_true", help="print the table of the records in --out and exit")
    args = parser.parse_args()

    if not args.table:
        done = {(r["model"], r["dataset"], r["image"]) for r in read_records(args.out)}
        all_items = {}  # the lists are built once, not once per model (EgoHOS reads thousands of label files)
        for dataset in args.datasets:
            items = subsample(load_dataset(dataset, args.root), seed=args.seed)
            if args.max_images:  # a random sample with a fixed seed, nested: the first N of the same shuffle
                items = random.Random(args.seed).sample(items, len(items))[: args.max_images]
            all_items[dataset] = items
        deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
        for spec in args.models:
            spec, name = split_alias(spec)          # name = what the records are called (the alias, if any)
            model = load_model(spec, args.device, args.stt_weights, args.ours_short_side)
            for dataset, items in all_items.items():
                print(f"{name} on {dataset}: {len(items)} images", flush=True)
                try:
                    evaluate_model(model, name, dataset, items, args.out, done, deadline=deadline)
                except TimeLimit:
                    print("time limit reached: run the same command again to resume", flush=True)
                    sys.exit(3)
            del model
    print(format_table(read_records(args.out), args.datasets if not args.table else None))


if __name__ == "__main__":
    main()
