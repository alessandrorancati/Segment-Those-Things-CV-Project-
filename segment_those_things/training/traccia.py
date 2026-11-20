"""
Compares the runs of the two variants at the same steps: L0 (the run "k4", the reference) and L4-MLP
(the run "l4mlp"). The older diagnostic runs (base, decoder, encoder, ...) are hidden by default.

    python segment_those_things/training/traccia.py [cartella_runs] [--tutto] [--fino-a PASSI] [--solo L0,L4MLP] [--rho]

The table stops at 8000 steps (the budget of the comparison; --fino-a changes it). With --tutto every run is shown again (phase 1 and all the runs/prova_*). The table has one column per
run, each cell is "loss dice mIoU" of the validation set; below, the state of the training of every run.
--rho shows only the runs of the choice of rho (prova_*_rho*_k16), one column per variant and rho (no limit
of steps needed: pass --fino-a 12000 or more).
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
LIVELLI = re.compile(r"^prova_(k4|l4mlp)_rho0\.1(_k4)?$")
# The runs of the choice of rho: prova_entrambi_rho<rho>_k16 (L0) and prova_l4mlp_rho<rho>_k16 (L4-MLP).
RHO_K16 = re.compile(r"^prova_(entrambi|l4mlp)_rho([0-9.]+)_k16$")
ORDINE = ("L0 (k4)", "L4MLP")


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
    scelta = RHO_K16.match(nome)
    if scelta:
        return ("L0" if scelta.group(1) == "entrambi" else "L4MLP") + " r" + scelta.group(2)
    trovato = LIVELLI.match(nome)
    if trovato:
        return "L0 (k4)" if trovato.group(1) == "k4" else trovato.group(1).upper()
    return re.sub(r"_rho[0-9.]+", "", nome.replace("prova_", ""))


def righe_tabella(runs_dir: str, tutto: bool = False, fino_a: int = 8000, solo=None, rho: bool = False) -> List[str]:
    corse = {BASE: carica(os.path.join(runs_dir, BASE))} if tutto and not rho else {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "prova_*"))):
        nome = os.path.basename(d)
        if rho:
            if RHO_K16.match(nome):
                corse[nome] = carica(d)
        elif tutto or LIVELLI.match(nome) or RHO_K16.match(nome):
            corse[nome] = carica(d)
    if not corse:
        return ["Nessuna run dei livelli trovata in %s (con --tutto si vedono tutte le run)." % runs_dir]
    if solo:
        corse = {n: c for n, c in corse.items() if nome_breve(n).split()[0].upper() in solo}
        if not corse:
            return ["Nessuna run tra %s in %s." % (", ".join(sorted(solo)), runs_dir)]
    # L0 first, then L4-MLP; the others (only with --tutto) after them
    def chiave(nome: str):
        breve = nome_breve(nome)
        return (ORDINE.index(breve), "") if breve in ORDINE else (len(ORDINE), breve)

    corse = {n: corse[n] for n in sorted(corse, key=chiave)}
    nomi = list(corse)
    passi = sorted({s for _, ev in corse.values() for s in ev if s <= fino_a})
    larg = 18
    out = ["Valutazioni: ogni cella è  loss  Dice  mIoU  (validazione)"]
    out.append("%6s | " % "passo" + " | ".join("%-*s" % (larg, nome_breve(n)[:larg]) for n in nomi))
    for s in passi:
        celle = []
        for n in nomi:
            r = corse[n][1].get(s)
            celle.append("%.3f %.3f %.3f" % (r["loss"], r["dice"], r["miou"]) if r else "-")
        out.append("%6d | " % s + " | ".join("%-*s" % (larg, c) for c in celle))
    # mIoU per number of prompts, at the last evaluation of each run (only the runs that log it)
    fasce = (("k1", "K=1"), ("k2_4", "K=2-4"), ("k5_16", "K=5-16"))
    ultime = {}
    for n in nomi:
        ev = {s: r for s, r in corse[n][1].items() if s <= fino_a and "miou_k1" in r}
        if ev:
            ultime[n] = ev[max(ev)]
            ultime[n]["_passo"] = max(ev)
    if ultime:
        out.append("")
        out.append("mIoU per numero di prompt, all'ultima valutazione (passo tra parentesi)")
        out.append("%-12s | " % "" + " | ".join("%-8s" % nome for _, nome in fasce))
        for n, r in ultime.items():
            out.append("%-12s | " % ("%s (%d)" % (nome_breve(n), r["_passo"]))[:12] + " | ".join(
                "%-8s" % ("%.3f" % r["miou_" + k] if "miou_" + k in r else "-") for k, _ in fasce))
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
    args = sys.argv[1:]
    fino_a = 8000
    if "--fino-a" in args:
        i = args.index("--fino-a")
        fino_a = int(args[i + 1])
        del args[i : i + 2]
    solo = None
    if "--solo" in args:
        i = args.index("--solo")
        solo = {x.strip().upper() for x in args[i + 1].split(",")}
        del args[i : i + 2]
    argomenti = [a for a in args if a not in ("--tutto", "--rho")]
    cartella = os.path.expanduser(argomenti[0] if argomenti else "~/progetto/runs")
    print(chr(10).join(righe_tabella(cartella, tutto="--tutto" in args, fino_a=fino_a, solo=solo, rho="--rho" in args)))
