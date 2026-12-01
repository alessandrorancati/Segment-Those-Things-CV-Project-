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

All the models are loaded at once and every image is loaded, and its center points computed, once for all of them
(stt_tools.image_loop), so the lines of the models alternate image by image. Every record also says which weights
("weights", the start of the sha256 of our checkpoints; null for the baselines) and which --ours-short-side
("short_side") it was made with: a run that finds records of the same alias made with others stops.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import List, NamedTuple, Tuple

import numpy as np  # before torch: OMP error on some Anaconda setups

from stt_tools.dataset_loaders import load_dataset, subsample
from utilities.eval_protocol import center_point, mask_iou
from stt_tools.image_loop import TimeLimit, evaluate_images
from stt_tools.options import make_parser
from stt_tools.runner_options import SHARED, datasets_option, out_option

DEFAULT_DATASETS = ("ndd20", "timberseg", "egohos", "zerowaste")

OPTIONS = [
    SHARED["root"],
    out_option("results.jsonl"),
    SHARED["models"],
    datasets_option(DEFAULT_DATASETS),
    SHARED["device"],
    SHARED["max-images"].but(help="a random sample of N images of each dataset (quick check, fixed seed)"),
    SHARED["seed"].but(help="seed of the subsample of the large datasets"),
    SHARED["max-minutes"],
    SHARED["stt-weights"],
    SHARED["ours-short-side"],
    SHARED["table"],
]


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


class ImageData(NamedTuple):
    """What every model of the run gets for one image: its segments and their center points (the prompts)."""

    dataset: str
    name: str
    image: np.ndarray
    masks: List[np.ndarray]
    points: List[Tuple[int, int]]


def prepare_image(dataset: str, name: str, image, masks) -> ImageData:
    return ImageData(dataset, name, image, masks, [center_point(m) for m in masks])


def evaluate_image(model, data: ImageData) -> List[dict]:
    """The records of one model on one image: one per segment, with the IoU of the mask returned for its point."""
    predicted = model.predict(data.image, data.points) if data.points else []
    return [
        {
            "dataset": data.dataset, "image": data.name, "segment": k,
            "point": list(point), "area": int(truth.sum()),
            "height": data.image.shape[0], "width": data.image.shape[1],
            "iou": mask_iou(mask, truth),
        }
        for k, (mask, truth, point) in enumerate(zip(predicted, data.masks, data.points))
    ]


def main() -> None:
    parser = make_parser(OPTIONS, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args = parser.parse_args()

    if not args.table:
        all_items = {}  # the lists are built once, not once per model (EgoHOS reads thousands of label files)
        for dataset in args.datasets:
            items = subsample(load_dataset(dataset, args.root), seed=args.seed)
            if args.max_images:  # a random sample with a fixed seed, nested: the first N of the same shuffle
                items = random.Random(args.seed).sample(items, len(items))[: args.max_images]
            all_items[dataset] = items
        deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
        # name = what the records are called (the alias, if any)
        models = [(name, load_model(spec, args.device, args.stt_weights, args.ours_short_side))
                  for spec, name in map(split_alias, args.models)]
        try:
            evaluate_images(models, all_items, args.out, read_records(args.out), prepare_image, evaluate_image,
                            deadline)
        except TimeLimit:
            print("time limit reached: run the same command again to resume", flush=True)
            sys.exit(3)
    print(format_table(read_records(args.out), args.datasets if not args.table else None))


if __name__ == "__main__":
    main()
