"""
Compares the diagnostic runs (runs/prova_*) with the reference phase-1 run at the same steps.

    python segment_those_things/training/traccia.py [cartella_runs]

The table has one column per run, each cell is "loss dice mIoU" of the validation set; below, the
state of the training of every run. Reads only the metrics.jsonl files: nothing is launched.
"""

import glob
import json
import os
import re
import sys
from typing import Dict, List, Tuple

BASE = "fase1_rho0.1"


def carica(cartella: str) -> Tuple[List[dict], Dict[int, dict]]:
    percorso = os.path.join(cartella, "metrics.jsonl")
    if not os.path.exists(percorso):
        return [], {}
    with open(percorso) as f:
        righe = [json.loads(r) for r in f if r.strip()]
    return (
        [r for r in righe if r["type"] == "train"],
        {r["step"]: r for r in righe if r["type"] == "eval"},
    )


def nome_breve(nome: str) -> str:
    if nome == BASE:
        return "base"
    return re.sub(r"_rho[0-9.]+", "", nome.replace("prova_", ""))


def righe_tabella(runs_dir: str) -> List[str]:
    corse = {BASE: carica(os.path.join(runs_dir, BASE))}
    for d in sorted(glob.glob(os.path.join(runs_dir, "prova_*"))):
        corse[os.path.basename(d)] = carica(d)
    nomi = list(corse)
    passi = sorted({s for _, ev in corse.values() for s in ev})
    larg = 18
    out = ["Valutazioni: ogni cella è  loss  Dice  mIoU  (validazione)"]
    out.append("%6s | " % "passo" + " | ".join("%-*s" % (larg, nome_breve(n)[:larg]) for n in nomi))
    for s in passi:
        celle = []
        for n in nomi:
            r = corse[n][1].get(s)
            celle.append("%.3f %.3f %.3f" % (r["loss"], r["dice"], r["miou"]) if r else "-")
        out.append("%6d | " % s + " | ".join("%-*s" % (larg, c) for c in celle))
    out.append("")
    out.append("Training (media degli ultimi 100 passi)")
    for n in nomi:
        train, _ = corse[n]
        if not train:
            out.append("%-26s nessun passo ancora" % nome_breve(n))
            continue
        coda = train[-100:]
        out.append("%-26s ultimo passo %5d   loss %.3f   dice %.3f   %.2f s/passo" % (
            nome_breve(n), train[-1]["step"],
            sum(t["total"] for t in coda) / len(coda),
            sum(t["dice"] for t in coda) / len(coda),
            sum(t["seconds"] for t in coda) / len(coda),
        ))
    return out


if __name__ == "__main__":
    cartella = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/progetto/runs")
    print("\n".join(righe_tabella(cartella)))
