"""
Compares the runs of the two variants at the same steps: L0 (the run "k4", the reference) and L4-MLP
(the run "l4mlp"). The older diagnostic runs (base, decoder, encoder, ...) are hidden by default.

    python segment_those_things/training/code/compare_runs.py [runs_folder] [--all] [--up-to STEPS] [--only L0,L4MLP] [--rho]

The table stops at 8000 steps (the budget of the comparison; --up-to changes it). With --all every run is
shown again (phase 1 and all the runs/prova_*). The table has one column per run, each cell is
"loss dice mIoU" of the validation set; below, the state of the training of every run.
--rho shows only the runs of the choice of rho (prova_*_rho*_k16), one column per variant and rho (pass
--up-to 12000 or more: the default limit of steps would cut them).
Reads only the metrics.jsonl files: nothing is launched.
"""

import glob
import json
import os
import re
import sys
from typing import Dict, List, Tuple

BASE = "fase1_rho0.1"

# The runs of the comparison: prova_k4_rho0.1 (L0) and prova_l4mlp_rho0.1_k4 (rho 0.1, K <= 4).
COMPARISON = re.compile(r"^prova_(k4|l4mlp)_rho0\.1(_k4)?$")
# The runs of the choice of rho: prova_entrambi_rho<rho>_k16 (L0) and prova_l4mlp_rho<rho>_k16 (L4-MLP).
RHO_K16 = re.compile(r"^prova_(entrambi|l4mlp)_rho([0-9.]+)_k16$")
ORDER = ("L0 (k4)", "L4MLP")


def load(folder: str) -> Tuple[List[dict], Dict[int, dict]]:
    """(train rows, {step: eval row}) of a run folder; empty if it has no metrics yet."""
    path = os.path.join(folder, "metrics.jsonl")
    if not os.path.exists(path):
        return [], {}
    with open(path) as f:
        rows = [json.loads(r) for r in f if r.strip()]
    return (
        [r for r in rows if r["type"] == "train"],
        {r["step"]: r for r in rows if r["type"] == "eval"},
    )


def short_name(name: str) -> str:
    if name == BASE:
        return "base"
    choice = RHO_K16.match(name)
    if choice:
        return ("L0" if choice.group(1) == "entrambi" else "L4MLP") + " r" + choice.group(2)
    found = COMPARISON.match(name)
    if found:
        return "L0 (k4)" if found.group(1) == "k4" else found.group(1).upper()
    return re.sub(r"_rho[0-9.]+", "", name.replace("prova_", ""))


def table_lines(runs_dir: str, all_runs: bool = False, up_to: int = 8000, only=None, rho: bool = False) -> List[str]:
    runs = {BASE: load(os.path.join(runs_dir, BASE))} if all_runs and not rho else {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "prova_*"))):
        name = os.path.basename(d)
        if rho:
            if RHO_K16.match(name):
                runs[name] = load(d)
        elif all_runs or COMPARISON.match(name) or RHO_K16.match(name):
            runs[name] = load(d)
    if not runs:
        return ["No runs of the comparison found in %s (--all shows every run)." % runs_dir]
    if only:
        runs = {n: c for n, c in runs.items() if short_name(n).split()[0].upper() in only}
        if not runs:
            return ["No runs among %s in %s." % (", ".join(sorted(only)), runs_dir)]

    # L0 first, then L4-MLP; the others (only with --all) after them
    def sort_key(name: str):
        short = short_name(name)
        return (ORDER.index(short), "") if short in ORDER else (len(ORDER), short)

    runs = {n: runs[n] for n in sorted(runs, key=sort_key)}
    names = list(runs)
    steps = sorted({s for _, ev in runs.values() for s in ev if s <= up_to})
    width = 18
    out = ["Evaluations: each cell is  loss  Dice  mIoU  (validation)"]
    out.append("%6s | " % "step" + " | ".join("%-*s" % (width, short_name(n)[:width]) for n in names))
    for s in steps:
        cells = []
        for n in names:
            r = runs[n][1].get(s)
            cells.append("%.3f %.3f %.3f" % (r["loss"], r["dice"], r["miou"]) if r else "-")
        out.append("%6d | " % s + " | ".join("%-*s" % (width, c) for c in cells))
    # mIoU per number of prompts, at the last evaluation of each run (only the runs that log it)
    bands = (("k1", "K=1"), ("k2_4", "K=2-4"), ("k5_16", "K=5-16"))
    last = {}
    for n in names:
        ev = {s: r for s, r in runs[n][1].items() if s <= up_to and "miou_k1" in r}
        if ev:
            last[n] = ev[max(ev)]
            last[n]["_step"] = max(ev)
    if last:
        out.append("")
        out.append("mIoU by number of prompts, at the last evaluation (step in brackets)")
        out.append("%-12s | " % "" + " | ".join("%-8s" % label for _, label in bands))
        for n, r in last.items():
            out.append("%-12s | " % ("%s (%d)" % (short_name(n), r["_step"]))[:12] + " | ".join(
                "%-8s" % ("%.3f" % r["miou_" + k] if "miou_" + k in r else "-") for k, _ in bands))
    out.append("")
    out.append("Training (mean of the last 100 steps)")
    for n in names:
        train, _ = runs[n]
        if not train:
            out.append("%-26s no step yet" % short_name(n))
            continue
        tail = train[-100:]
        out.append("%-26s last step %5d   loss %.3f   dice %.3f   %.2f s/step" % (
            short_name(n), train[-1]["step"],
            sum(t["total"] for t in tail) / len(tail),
            sum(t["dice"] for t in tail) / len(tail),
            sum(t["seconds"] for t in tail) / len(tail),
        ))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    up_to = 8000
    if "--up-to" in args:
        i = args.index("--up-to")
        up_to = int(args[i + 1])
        del args[i : i + 2]
    only = None
    if "--only" in args:
        i = args.index("--only")
        only = {x.strip().upper() for x in args[i + 1].split(",")}
        del args[i : i + 2]
    positional = [a for a in args if a not in ("--all", "--rho")]
    folder = os.path.expanduser(positional[0] if positional else "~/progetto/runs")
    print(chr(10).join(table_lines(folder, all_runs="--all" in args, up_to=up_to, only=only, rho="--rho" in args)))
