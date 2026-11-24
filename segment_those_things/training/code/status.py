"""
State of the fine-tuning runs of this account, in Italian, for the people who launch the jobs.

    python -m segment_those_things.training.code.status runs/*

For every run directory: steps done / to do, whether it is finished or must be launched again,
the best validation mIoU so far, and the steps skipped because the GPU ran out of memory.
"""

import json
import os
import sys
import time
from typing import List, Sequence


def run_state(path: str, steps: int = None) -> dict:
    """`steps`: the steps the run must reach (default: those it was launched with). A run
    launched again with more steps (to make it longer) is not finished until it reaches them."""
    config_path = os.path.join(path, "config.json")
    metrics_path = os.path.join(path, "metrics.jsonl")
    if not os.path.exists(config_path):
        return {"run": path, "stato": "non avviata (manca config.json)"}
    with open(config_path) as f:
        config = json.load(f)
    rows = []
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    train = [r for r in rows if r["type"] == "train"]
    evals = [r for r in rows if r["type"] == "eval"]
    skips = [r for r in rows if r["type"] == "skip"]
    done = train[-1]["step"] if train else 0
    total = int(steps) if steps is not None else int(config["steps"])
    best = max(evals, key=lambda e: e["miou"]) if evals else None
    finished = done >= total and os.path.exists(os.path.join(path, "best.pt"))
    updated = os.path.getmtime(metrics_path) if os.path.exists(metrics_path) else None
    return {
        "run": os.path.basename(os.path.normpath(path)),
        "passi": f"{done}/{total}",
        "stato": "COMPLETATA" if finished else "da rilanciare / in corso",
        "miglior_mIoU": f"{best['miou']:.4f} (passo {best['step']})" if best else "-",
        "passi_saltati_OOM": len(skips),
        "secondi_per_passo": (
            f"{sum(r['seconds'] for r in train[-200:]) / len(train[-200:]):.2f}" if train else "-"
        ),
        "ultimo_aggiornamento": (
            time.strftime("%d/%m %H:%M", time.localtime(updated)) if updated else "-"
        ),
    }


def main(paths: Sequence[str]) -> List[dict]:
    states = [run_state(p) for p in paths if os.path.isdir(p)]
    if not states:
        print("Nessuna run trovata.")
    for s in states:
        print(" | ".join(f"{k}: {v}" for k, v in s.items()))
    return states


if __name__ == "__main__":
    main(sys.argv[1:])
