"""
Comparison of the values of rho for each variant (L0 and L4-MLP), from the `config.json` and
`metrics.jsonl` of the runs `prova_entrambi_rho<rho>_k16` (L0) and `prova_l4mlp_rho<rho>_k16` (L4-MLP).
Used by the notebook `risultati_rho.ipynb`; nothing is launched here, files are only read.

The rho is chosen on the validation mIoU at full resolution (the loss lives in the foveated space, which
depends on the tokenization: it is not comparable between different rho). To lower the noise of a single
evaluation the mIoU of a run is the mean of its last evaluations, taken at the same step for every rho of
the variant (the largest step that all of them reached).
"""

import glob
import json
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

VARIANTI = {"entrambi": "L0", "l4mlp": "L4-MLP"}
NOME_RUN = re.compile(r"^prova_(entrambi|l4mlp)_rho([0-9.]+)_k16$")
FASCE = (("miou_k1", "K = 1"), ("miou_k2_4", "K = 2-4"), ("miou_k5_16", "K = 5-16"))


class Corsa:
    def __init__(self, cartella: str):
        self.cartella = cartella
        self.nome = os.path.basename(os.path.normpath(cartella))
        trovato = NOME_RUN.match(self.nome)
        self.variante = VARIANTI[trovato.group(1)]
        self.rho = float(trovato.group(2))
        with open(os.path.join(cartella, "config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(cartella, "metrics.jsonl")) as f:
            righe = [json.loads(r) for r in f if r.strip()]
        self.train = [r for r in righe if r["type"] == "train"]
        self.evals = sorted((r for r in righe if r["type"] == "eval"), key=lambda r: r["step"])

    @property
    def passo(self) -> int:
        return self.evals[-1]["step"] if self.evals else 0

    def secondi_per_passo(self) -> float:
        coda = self.train[-200:]
        return float(np.mean([t["seconds"] for t in coda])) if coda else float("nan")


def carica_corse(radice: str) -> Dict[str, List[Corsa]]:
    """All the runs found under `radice` (at any depth), grouped by variant, sorted by rho.
    If the same run appears twice (the two accounts hand in the same folders) the one with more steps wins."""
    trovate: Dict[str, Corsa] = {}
    for percorso in glob.glob(os.path.join(radice, "**", "metrics.jsonl"), recursive=True):
        cartella = os.path.dirname(percorso)
        if not NOME_RUN.match(os.path.basename(cartella)):
            continue
        if not os.path.exists(os.path.join(cartella, "config.json")):
            continue
        corsa = Corsa(cartella)
        if not corsa.evals:
            continue
        precedente = trovate.get(corsa.nome)
        if precedente is None or corsa.passo > precedente.passo:
            trovate[corsa.nome] = corsa
    gruppi: Dict[str, List[Corsa]] = {}
    for corsa in trovate.values():
        gruppi.setdefault(corsa.variante, []).append(corsa)
    return {v: sorted(c, key=lambda x: x.rho) for v, c in sorted(gruppi.items())}


def avvisi(corse: Sequence[Corsa]) -> List[str]:
    """Things that make the comparison of the runs of a variant unfair."""
    out = []
    ids = {c.config.get("val_set_id") for c in corse}
    if len(ids) > 1:
        out.append("ATTENZIONE: le run sono state validate su insiemi diversi (%s): le mIoU non sono confrontabili." % sorted(map(str, ids)))
    for chiave in ("max_prompts", "val_max_prompts", "lr_new", "lr_blocks", "images_per_step", "seed"):
        valori = {str(c.config.get(chiave)) for c in corse}
        if len(valori) > 1:
            out.append("ATTENZIONE: '%s' diverso tra le run: %s" % (chiave, sorted(valori)))
    return out


def passo_comune(corse: Sequence[Corsa]) -> int:
    """The largest step reached by every run of the variant (the comparison is made there)."""
    return min(c.passo for c in corse)


def tabella(corse: Sequence[Corsa], ultime: int = 5) -> List[dict]:
    """One row per rho, best first. mIoU = mean of the last `ultime` evaluations up to the common step."""
    limite = passo_comune(corse)
    righe = []
    for c in corse:
        ev = [e for e in c.evals if e["step"] <= limite][-ultime:]
        riga = {
            "rho": c.rho,
            "passi_fatti": c.passo,
            "passo_confronto": limite,
            "miou": float(np.mean([e["miou"] for e in ev])),
            "miou_migliore_singola": max(e["miou"] for e in c.evals if e["step"] <= limite),
            "dice": float(np.mean([e["dice"] for e in ev])),
            "secondi_per_passo": c.secondi_per_passo(),
        }
        for chiave, _ in FASCE:
            valori = [e[chiave] for e in ev if chiave in e]
            riga[chiave] = float(np.mean(valori)) if valori else float("nan")
        righe.append(riga)
    return sorted(righe, key=lambda r: -r["miou"])


def rho_migliore(corse: Sequence[Corsa], ultime: int = 5) -> float:
    return tabella(corse, ultime)[0]["rho"]


def _liscia(valori: Sequence[float], finestra: int) -> np.ndarray:
    v = np.asarray(valori, dtype=float)
    if finestra <= 1 or len(v) == 0:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    idx = np.arange(1, len(v) + 1)
    lo = np.maximum(0, idx - finestra)
    return (c[idx] - c[lo]) / (idx - lo)


def grafico_miou(corse: Sequence[Corsa], finestra: int = 3, ax=None):
    """mIoU of validation against the step, one curve per rho (moving average of `finestra` evaluations)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.2))
    for c in corse:
        ax.plot([e["step"] for e in c.evals], _liscia([e["miou"] for e in c.evals], finestra), label="rho = %g" % c.rho)
    ax.set_xlabel("passo")
    ax.set_ylabel("mIoU di validazione (piena risoluzione)")
    ax.set_title("%s: scelta di rho" % corse[0].variante)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def grafico_per_fasce(corse: Sequence[Corsa], finestra: int = 3):
    """One panel per band of the number of prompts K."""
    import matplotlib.pyplot as plt

    fig, assi = plt.subplots(1, len(FASCE), figsize=(5 * len(FASCE), 4), sharex=True)
    for ax, (chiave, titolo) in zip(assi, FASCE):
        for c in corse:
            ev = [e for e in c.evals if chiave in e]
            if ev:
                ax.plot([e["step"] for e in ev], _liscia([e[chiave] for e in ev], finestra), label="rho = %g" % c.rho)
        ax.set_title("%s - %s" % (corse[0].variante, titolo))
        ax.set_xlabel("passo")
        ax.grid(alpha=0.3)
    assi[0].set_ylabel("mIoU di validazione")
    if assi[0].get_legend_handles_labels()[0]:
        assi[0].legend()
    fig.tight_layout()
    return fig


def salva_figure(gruppi: Dict[str, List[Corsa]], cartella: str, ultime: int = 5) -> List[str]:
    """PNG for the paper: for every variant the curves of rho and the curves by band of K."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(cartella, exist_ok=True)
    fatti = []
    for variante, corse in gruppi.items():
        nome = variante.lower().replace("-", "")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        grafico_miou(corse, ax=ax)
        p = os.path.join(cartella, "rho_%s_miou.png" % nome)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        fatti.append(p)
        fig = grafico_per_fasce(corse)
        p = os.path.join(cartella, "rho_%s_per_K.png" % nome)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        fatti.append(p)
    return fatti
