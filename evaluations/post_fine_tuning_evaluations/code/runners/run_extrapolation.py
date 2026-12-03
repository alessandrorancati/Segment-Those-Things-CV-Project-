"""
Extrapolation beyond the 16 prompts of the training: mIoU of our models when an image of SA-1B is prompted with
k = 1, 2, 4, 8, 16, 20, 30, ..., 100 points, each on a different segment.

    python -m runners.run_extrapolation --tar sa_000002.tar --out ../results/cluster_extrapolation/v1.jsonl --models ours:../../../weights/v1@v1_step_150000.pt=ours-v1
    python -m runners.run_extrapolation --table --out ../results/cluster_extrapolation/v1.jsonl   # from the records

The protocol:

- the shard must be one NOT used in the fine-tuning; only the images with at least 100 (= the largest k) non-empty
  masks take part, so all the values of k are measured on the same images (--max-images: a random sample of them);
- for each image the segments are put in a random order (fixed seed, the same for every model) and the first k of
  that order are prompted at k: the sets are nested;
- the prompt of a segment is its center point (eval_protocol.center_point); the image enters at its native resolution;
- the k points go ALL AT ONCE, in one pass; the mask is the candidate with the highest predicted IoU, thresholded at
  logit 0, and the IoU is computed with the whole ground-truth segment at native resolution (on the device).

The images are processed in a random order (same seed), so the records of a run stopped early are a random sample of
the shard. One JSON line per image: {model, image, n_masks, height, width, seed, ks, tokens, iou}, with tokens[i] the
number of tokens at ks[i] and iou[i] the ks[i] IoUs, plus the weights and short side of the model (as in
run_single_prompt.py: a run that finds records of the same alias made with other weights stops). A run that stops is
resumed where it stopped. Every image is prepared once for all its values of k (OursWrapper.session).
"""

import argparse
import json
import os
import random
import sys
import time
from typing import List, Sequence

import numpy as np  # before torch: OMP error on some Anaconda setups

from stt_tools.dataset_loaders import sa1b_items
from utilities.eval_protocol import center_point
from runners.run_multi_prompt import read_records, segment_order
from runners.run_single_prompt import load_model, split_alias
from stt_tools.cache import check_records, model_key
from stt_tools.options import Option, make_parser
from stt_tools.runner_options import SHARED, out_option

# torch is imported inside the functions that need it: the notebook only reads the records.

KS = (1, 2, 4, 8, 16, 20, 30, 40, 50, 60, 70, 80, 90, 100)
DATASET = "sa1b"  # part of the seed of the order of the segments
CHUNK = 16  # masks reconstructed at once at full resolution

OPTIONS = [
    Option("tar", help="uncompressed SA-1B shard, not used in the fine-tuning"),
    out_option("results_extrapolation.jsonl"),
    SHARED["models"].but(help="ours:<run folder>@<checkpoint>=<name>"),
    SHARED["device"],
    Option("ks", list(KS), type=int, nargs="+"),
    SHARED["seed"].but(help="seed of the order of the images and of the segments"),
    SHARED["max-images"].but(help="a random sample of N of the eligible images (the notebook uses 1000)"),
    SHARED["max-minutes"],
    SHARED["stt-weights"].but(help="STT-B .pth (downloaded if omitted)"),
    SHARED["table"],
]


def evaluate_image(model, name: str, image: np.ndarray, runs: Sequence[np.ndarray], ks: Sequence[int], seed: int):
    """(tokens, iou) of one image: for every k, the number of tokens and the list of the k IoUs."""
    import torch

    from training.code.evaluate import prompt_masks
    from training.code.sa1b import runs_to_masks

    height, width = image.shape[:2] #selec
    chosen = segment_order(DATASET, name, len(runs), max(ks), seed)
    truth = runs_to_masks([runs[i] for i in chosen], height, width, model.device)  # (Kmax, H, W) bool
    points = [center_point(m) for m in truth.cpu().numpy()]

    session = model.session(image, rescale=False)  # native resolution; prepared once for all the values of k
    tokens, ious = [], []
    for k in ks:
        logits, foveation = session.joint_logits(points[:k])
        values = []
        for start in range(0, k, CHUNK):
            predicted = prompt_masks(model.predictor.foveator, logits[start : start + CHUNK], foveation.leaves,
                                     foveation.metadata)
            target = truth[start : min(start + CHUNK, k)]
            intersection = (predicted & target).flatten(1).sum(1)
            union = (predicted | target).flatten(1).sum(1)
            values.append(intersection.double() / union.clamp(min=1))
        tokens.append(int(foveation.tokens.shape[0]))
        ious.append([round(v, 5) for v in torch.cat(values).tolist()])
        del logits
    return tokens, ious


def evaluate_model(model, name: str, items, out_path: str, ks=KS, seed: int = 0, deadline=None) -> bool:
    """Appends one line per image to `out_path`. Return 0 or 1 based on the classification."""
    records = read_records(out_path)
    key = model_key(model)
    check_records(records, name, key)
    done = {r["image"] for r in records if r["model"] == name}
    #Unpacking elements to evaluate
    todo = [item for item in items if item.name not in done]
    print(f"{name}: {len(items)} images, {len(items) - len(todo)} already done", flush=True)
    # A line cut by an interruption must not be glued to the first new record.
    cut = False
    if os.path.exists(out_path) and os.path.getsize(out_path):
        with open(out_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            cut = f.read(1) != b"\n"
    started, evaluated = time.time(), 0
    with open(out_path, "a", encoding="utf8", newline="\n") as out:
        if cut:
            out.write("\n")
        for i, item in enumerate(todo):
            if deadline is not None and time.time() > deadline:
                return False
            image, runs = item.load()
            runs = [r for r in runs if r[1::2].sum() > 0]
            if len(runs) < max(ks):
                print(f"  {item.name}: only {len(runs)} non-empty masks, skipped", flush=True)
                continue
            tokens, ious = evaluate_image(model, item.name, image, runs, ks, seed)
            out.write(json.dumps({"model": name, "image": item.name, "n_masks": len(runs),
                                  "height": int(image.shape[0]), "width": int(image.shape[1]), "seed": seed,
                                  "ks": list(ks), "tokens": tokens, "iou": ious, **key}) + "\n")
            out.flush()
            evaluated += 1
            if evaluated <= 5 or evaluated % 25 == 0 or i + 1 == len(todo):
                per_image = (time.time() - started) / evaluated
                print(f"  {name}: {i + 1}/{len(todo)} images, {per_image:.1f} s/image, "
                      f"about {per_image * (len(todo) - i - 1) / 3600:.1f} h left", flush=True)
    return True


def summarize(records: Sequence[dict], models: Sequence[str]):
    """
    (table, n_images), with table = {model: {k: (mIoU, mean number of tokens)}}. Only the images that EVERY model has
    finished count. The mIoU is the mean over the images of the mean over their k segments.
    """
    per_model = {m: {r["image"]: r for r in records if r["model"] == m} for m in models}
    per_model = {m: rows for m, rows in per_model.items() if rows}
    if not per_model:
        return {}, 0
    common = sorted(set.intersection(*[set(rows) for rows in per_model.values()]))
    if not common:
        return {}, 0
    table = {}
    for model, rows in per_model.items():
        ks = rows[common[0]]["ks"]
        assert all(rows[i]["ks"] == ks for i in common), "records with different values of k"
        table[model] = {
            k: (float(np.mean([np.mean(rows[i]["iou"][j]) for i in common])),
                float(np.mean([rows[i]["tokens"][j] for i in common])))
            for j, k in enumerate(ks)
        }
    return table, len(common)


def format_table(records: Sequence[dict]) -> str:
    models = list(dict.fromkeys(r["model"] for r in records))
    table, n_images = summarize(records, models)
    if not n_images:
        return "no image finished by every model"
    ks = list(next(iter(table.values())))
    lines = [f"{n_images} images", "%-22s" % "k" + "".join("%7d" % k for k in ks)]
    for model, values in table.items():
        lines.append("%-22s" % f"{model} mIoU" + "".join("%7.3f" % values[k][0] for k in ks))
        lines.append("%-22s" % f"{model} tokens" + "".join("%7.0f" % values[k][1] for k in ks))
    return "\n".join(lines)


def main(argv: List[str] = None) -> None:
    parser = make_parser(OPTIONS, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args = parser.parse_args(argv)

    if not args.table:
        if not args.tar or not args.models:
            parser.error("--tar and --models are required")
        if any(not spec.startswith("ours:") for spec in args.models):
            parser.error("only our models take part in this evaluation (ours:<run folder>@<checkpoint>)")
        deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
        ks = sorted(set(args.ks))
        print(f"reading the annotations of {args.tar} ...", flush=True)
        items = sa1b_items(args.tar, min_masks=max(ks))
        #Picking item randomly, thus ensuring consistency 
        random.Random(args.seed).shuffle(items)
        print(f"{len(items)} images with at least {max(ks)} masks", flush=True)
        if args.max_images:
            items = items[: args.max_images]  # the first of the random order: the same images for every model
            print(f"keeping {len(items)} of them", flush=True)
        for spec in args.models:
            spec, name = split_alias(spec)
            model = load_model(spec, args.device, args.stt_weights)
            if not evaluate_model(model, name, items, args.out, ks, args.seed, deadline):
                print("time limit reached: run the same command again to resume", flush=True)
                sys.exit(3)
            del model
    print(format_table(read_records(args.out)))


if __name__ == "__main__":
    main()
