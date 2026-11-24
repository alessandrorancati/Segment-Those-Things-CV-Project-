"""
Progress of the evaluation runs, for every results file.

    python stato_valutazione.py <folder of the datasets> <folder of the results> [uno|multi|coppie]

- uno (section 1): the segments evaluated against the segments expected per dataset (the expected numbers come from
  the loaders, so they are the real ones, subsample included);
- multi (sections 2, 5, 6) and coppie (section 7): the images done against the images expected per dataset (those
  with at least 2 segments). The results of these two live in the sub-folders `multi` and `coppie`.
"""

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np  # before torch: OMP error on some Anaconda setups

from datasets_eval import load_dataset, subsample

DATASETS = {
    "uno": ("ndd20", "timberseg", "egohos", "zerowaste"),
    "multi": ("lvis", "ndispark", "bbbc038", "timberseg"),
    "coppie": ("lvis", "ndispark", "bbbc038", "timberseg"),
}


def expected(root: str, cache_path: str, experiment: str) -> dict:
    """{dataset: segments (uno) or images with at least 2 segments (multi, coppie)}; cached: EgoHOS is slow to list."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf8") as f:
            return json.load(f)
    counts = {}
    for d in DATASETS[experiment]:
        items = load_dataset(d, root)
        if experiment == "uno":
            counts[d] = sum(i.n_masks for i in subsample(items))
        else:
            counts[d] = sum(1 for i in items if i.n_masks >= 2)
    with open(cache_path, "w", encoding="utf8") as f:
        json.dump(counts, f)
    return counts


def progress_of(path: str, experiment: str) -> Counter:
    """Segments (uno) or distinct images (multi, coppie) done, by dataset; a line cut by an interruption is skipped."""
    segments, images = Counter(), defaultdict(set)
    with open(path, encoding="utf8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            segments[r["dataset"]] += 1
            images[r["dataset"]].add(r["image"])
    return segments if experiment == "uno" else Counter({d: len(v) for d, v in images.items()})


def main(root: str, results: str, experiment: str = "uno") -> None:
    folder = results if experiment == "uno" else os.path.join(results, experiment)
    files = sorted(f for f in os.listdir(folder) if f.endswith(".jsonl")) if os.path.isdir(folder) else []
    if not files:
        print("nessun risultato ancora")
        return
    names = DATASETS[experiment]
    attesi = expected(root, os.path.join(folder, "attesi.json"), experiment)
    unit = "segmenti" if experiment == "uno" else "immagini"
    print(f"({unit} fatti / attesi)")
    print("%-34s" % "modello" + "".join("%12s" % d for d in names) + "   stato")
    for name in files:
        done = progress_of(os.path.join(folder, name), experiment)
        complete = os.path.exists(os.path.join(folder, name[: -len(".jsonl")] + ".completato"))
        cells = "".join("%12s" % ("%d/%d" % (done[d], attesi[d])) for d in names)
        print("%-34s" % name[: -len(".jsonl")][:33] + cells + ("   COMPLETATO" if complete else "   in corso / da rilanciare"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "uno")
