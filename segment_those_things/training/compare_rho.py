"""
Comparison of the values of rho for each variant (L0 and L4-MLP), from the `config.json` and
`metrics.jsonl` of the runs `prova_entrambi_rho<rho>_k16` (L0) and `prova_l4mlp_rho<rho>_k16` (L4-MLP), and from
the end-of-run diagnostics (`diagnostics.py`). Used by the notebook `rho_results.ipynb`; nothing is launched
here, files are only read. It does not need torch.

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

# `lancia.sh prova entrambi ...` is L0 (everything unfrozen, the original decoder), `prova l4mlp ...` is L4-MLP.
VARIANTS = {"entrambi": "L0", "l4mlp": "L4-MLP"}
RUN_NAME = re.compile(r"^prova_(entrambi|l4mlp)_rho([0-9.]+)_k16$")
BANDS = (("miou_k1", "K = 1"), ("miou_k2_4", "K = 2-4"), ("miou_k5_16", "K = 5-16"))


class Run:
    def __init__(self, folder: str):
        self.folder = folder
        self.name = os.path.basename(os.path.normpath(folder))
        found = RUN_NAME.match(self.name)
        self.variant = VARIANTS[found.group(1)]
        self.rho = float(found.group(2))
        with open(os.path.join(folder, "config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(folder, "metrics.jsonl")) as f:
            rows = [json.loads(r) for r in f if r.strip()]
        self.train = [r for r in rows if r["type"] == "train"]
        self.evals = sorted((r for r in rows if r["type"] == "eval"), key=lambda r: r["step"])

    @property
    def step(self) -> int:
        """The step of the last evaluation."""
        return self.evals[-1]["step"] if self.evals else 0

    def seconds_per_step(self) -> float:
        tail = self.train[-200:]
        return float(np.mean([t["seconds"] for t in tail])) if tail else float("nan")


def load_runs(root: str) -> Dict[str, List[Run]]:
    """All the runs found under `root` (at any depth), grouped by variant, sorted by rho.
    If the same run appears twice (the two accounts hand in the same folders) the one with more steps wins."""
    found: Dict[str, Run] = {}
    for path in glob.glob(os.path.join(root, "**", "metrics.jsonl"), recursive=True):
        folder = os.path.dirname(path)
        if not RUN_NAME.match(os.path.basename(folder)):
            continue
        if not os.path.exists(os.path.join(folder, "config.json")):
            continue
        run = Run(folder)
        if not run.evals:
            continue
        previous = found.get(run.name)
        if previous is None or run.step > previous.step:
            found[run.name] = run
    groups: Dict[str, List[Run]] = {}
    for run in found.values():
        groups.setdefault(run.variant, []).append(run)
    return {v: sorted(r, key=lambda x: x.rho) for v, r in sorted(groups.items())}


def warnings(runs: Sequence[Run]) -> List[str]:
    """Things that make the comparison of the runs of a variant unfair."""
    out = []
    ids = {r.config.get("val_set_id") for r in runs}
    if len(ids) > 1:
        out.append("WARNING: the runs were validated on different sets (%s): their mIoU are not comparable." % sorted(map(str, ids)))
    for key in ("max_prompts", "val_max_prompts", "lr_new", "lr_blocks", "images_per_step", "seed"):
        values = {str(r.config.get(key)) for r in runs}
        if len(values) > 1:
            out.append("WARNING: '%s' differs between the runs: %s" % (key, sorted(values)))
    return out


def common_step(runs: Sequence[Run]) -> int:
    """The largest step reached by every run of the variant (the comparison is made there)."""
    return min(r.step for r in runs)


def summary_table(runs: Sequence[Run], last: int = 5) -> List[dict]:
    """One row per rho, best first. mIoU = mean of the last `last` evaluations up to the common step."""
    limit = common_step(runs)
    rows = []
    for r in runs:
        ev = [e for e in r.evals if e["step"] <= limit][-last:]
        row = {
            "rho": r.rho,
            "steps_done": r.step,
            "comparison_step": limit,
            "miou": float(np.mean([e["miou"] for e in ev])),
            "best_single_miou": max(e["miou"] for e in r.evals if e["step"] <= limit),
            "dice": float(np.mean([e["dice"] for e in ev])),
            "seconds_per_step": r.seconds_per_step(),
        }
        for key, _ in BANDS:
            values = [e[key] for e in ev if key in e]
            row[key] = float(np.mean(values)) if values else float("nan")
        rows.append(row)
    return sorted(rows, key=lambda row: -row["miou"])


def best_rho(runs: Sequence[Run], last: int = 5) -> float:
    return summary_table(runs, last)[0]["rho"]


def _smooth(values: Sequence[float], window: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if window <= 1 or len(v) == 0:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    idx = np.arange(1, len(v) + 1)
    lo = np.maximum(0, idx - window)
    return (c[idx] - c[lo]) / (idx - lo)


def plot_miou(runs: Sequence[Run], window: int = 3, ax=None):
    """Validation mIoU against the step, one curve per rho (moving average of `window` evaluations)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.2))
    for r in runs:
        ax.plot([e["step"] for e in r.evals], _smooth([e["miou"] for e in r.evals], window), label="rho = %g" % r.rho)
    ax.set_xlabel("step")
    ax.set_ylabel("validation mIoU (full resolution)")
    ax.set_title("%s: choice of rho" % runs[0].variant)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_by_band(runs: Sequence[Run], window: int = 3):
    """One panel per band of the number of prompts K."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(BANDS), figsize=(5 * len(BANDS), 4), sharex=True)
    for ax, (key, title) in zip(axes, BANDS):
        for r in runs:
            ev = [e for e in r.evals if key in e]
            if ev:
                ax.plot([e["step"] for e in ev], _smooth([e[key] for e in ev], window), label="rho = %g" % r.rho)
        ax.set_title("%s - %s" % (runs[0].variant, title))
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation mIoU")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend()
    fig.tight_layout()
    return fig


def save_figures(groups: Dict[str, List[Run]], folder: str, last: int = 5,
                 diagnostics: Optional[Dict[str, Sequence["Diagnostics"]]] = None) -> List[str]:
    """PNG for the paper: for every variant the curves of rho and the curves by band of K, and the
    figure of the diagnostics when they are given."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(folder, exist_ok=True)
    done = []
    for variant, runs in groups.items():
        name = variant.lower().replace("-", "")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        plot_miou(runs, ax=ax)
        p = os.path.join(folder, "rho_%s_miou.png" % name)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        done.append(p)
        fig = plot_by_band(runs)
        p = os.path.join(folder, "rho_%s_per_K.png" % name)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        done.append(p)
    for variant, diag in (diagnostics or {}).items():
        fig = plot_diagnostics(diag)
        p = os.path.join(folder, "rho_%s_diagnostics.png" % variant.lower().replace("-", ""))
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        done.append(p)
    return done


# --------------------------------------------------------------------------- end-of-run diagnostics
# The text printed by `diagnostics.py` (one file per run, saved with `| tee`) is read back here. The files
# written by the first version of the script, in Italian, are still understood.

RUN_LINE = re.compile(r"^Run (\S+?), checkpoint (\S+), (?:step|passo) (\d+)")
NUMBER = r"([0-9]+\.[0-9]+)"
K3_LINE = re.compile(r"^\s+(\d+(?:-\d+)?)\s+(\d+)\s+" + NUMBER + r"\s+" + NUMBER + r"\s+" + NUMBER + r"\s*$")
K4_LINE = re.compile(
    r"^\s+(\d+(?:-\d+)?)\s+(\d+)\s+" + NUMBER + r"\s+" + NUMBER + r"\s+" + NUMBER + r"\s+" + NUMBER + r"\s*$"
)
SPECIFICITY = (
    ("own", r"(?:ITS OWN|con il SUO bersaglio)[a-z ]*:\s+" + NUMBER),
    ("others", r"(?:OTHER prompts|ALTRI prompt):\s+" + NUMBER),
    ("pred_similarity", r"(?:PREDICTED masks|PREDETTE) [a-z ]*:\s+" + NUMBER),
    ("true_similarity", r"\((?:reference|riferimento)\):\s+" + NUMBER),
)


class Diagnostics:
    def __init__(self, text: str):
        first = text.splitlines()[0] if text.strip() else ""
        found = RUN_LINE.match(first)
        if not found:
            raise ValueError("not the output of diagnostics.py")
        name = os.path.basename(found.group(1).rstrip("/"))
        run = RUN_NAME.match(name)
        if not run:
            raise ValueError("run not recognized: %s" % name)
        self.variant, self.rho = VARIANTS[run.group(1)], float(run.group(2))
        self.checkpoint, self.step = found.group(2), int(found.group(3))
        self.miou_by_threshold: Dict[int, float] = {}
        self.chosen = self.best = float("nan")
        self.by_k: List[dict] = []
        self.specificity: Dict[str, float] = {}
        self.specificity_by_k: List[dict] = []
        section = ""
        for line in text.splitlines():
            if re.match(r"^[1-4]\) ", line):
                section = line[0]
                continue
            if section == "1":
                m = re.search(r"(?:threshold|soglia) ([+-]?\d+)\s+mIoU " + NUMBER, line)
                if m:
                    self.miou_by_threshold[int(m.group(1))] = float(m.group(2))
            elif section == "2":
                m = re.search(r"(chosen by the model|scelta dal modello|best of the 3|migliore delle 3)\s+mIoU " + NUMBER, line)
                if m:
                    if m.group(1) in ("chosen by the model", "scelta dal modello"):
                        self.chosen = float(m.group(2))
                    else:
                        self.best = float(m.group(2))
            elif section == "3":
                m = K3_LINE.match(line)
                if m:
                    self.by_k.append({"k": m.group(1), "images": int(m.group(2)), "miou": float(m.group(3)),
                                      "best": float(m.group(4)), "dice": float(m.group(5))})
            elif section == "4":
                for key, regex in SPECIFICITY:
                    m = re.search(regex, line)
                    if m:
                        self.specificity[key] = float(m.group(1))
                m = K4_LINE.match(line)
                if m:
                    self.specificity_by_k.append({
                        "k": m.group(1), "images": int(m.group(2)), "own": float(m.group(3)),
                        "others": float(m.group(4)), "pred_similarity": float(m.group(5))})

    @property
    def miou(self) -> float:
        """The mIoU with the threshold 0 (the one used in the comparison)."""
        return self.miou_by_threshold.get(0, float("nan"))


def load_diagnostics(root: str) -> Dict[str, List[Diagnostics]]:
    """Every text file under `root` that is the output of diagnostics.py, grouped by variant, sorted by rho.
    If the same run, step and checkpoint appear twice, the first is kept."""
    seen, groups = set(), {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
        try:
            with open(path, encoding="utf-8") as f:
                d = Diagnostics(f.read())
        except (ValueError, UnicodeDecodeError):
            continue
        key = (d.variant, d.rho, d.step, d.checkpoint)
        if key in seen:
            continue
        seen.add(key)
        groups.setdefault(d.variant, []).append(d)
    return {v: sorted(g, key=lambda x: x.rho) for v, g in sorted(groups.items())}


def diagnostics_table(diagnostics: Sequence[Diagnostics]) -> List[dict]:
    """One row per rho: mIoU (threshold 0), best of the three candidates, mIoU per band of K, and the specificity."""
    rows = []
    for d in diagnostics:
        row = {"rho": d.rho, "step": d.step, "miou": d.miou, "best_of_3": d.best}
        for r in d.by_k:
            row["K=" + r["k"]] = r["miou"]
        row.update({k: d.specificity.get(k, float("nan")) for k, _ in SPECIFICITY})
        rows.append(row)
    return rows


def plot_diagnostics(diagnostics: Sequence[Diagnostics]):
    """Left: mIoU per band of K, one group of bars per band, one bar per rho. Right: the mask of a prompt against
    its own target and against the targets of the other prompts (a model that ignores the prompt has them equal)."""
    import matplotlib.pyplot as plt

    bands = [r["k"] for r in diagnostics[0].by_k]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    width = 0.8 / len(diagnostics)
    for i, d in enumerate(diagnostics):
        values = {r["k"]: r["miou"] for r in d.by_k}
        x = [j + (i - (len(diagnostics) - 1) / 2) * width for j in range(len(bands))]
        a.bar(x, [values.get(f, float("nan")) for f in bands], width, label="rho = %g" % d.rho)
    a.set_xticks(range(len(bands)))
    a.set_xticklabels(["K = " + f for f in bands])
    a.set_ylabel("mIoU (threshold 0)")
    a.set_title("%s: mIoU by number of prompts" % diagnostics[0].variant)
    a.grid(axis="y", alpha=0.3)
    a.legend(loc="upper right")
    x = np.arange(len(diagnostics))
    b.bar(x - 0.2, [d.specificity.get("own", float("nan")) for d in diagnostics], 0.4, label="own target")
    b.bar(x + 0.2, [d.specificity.get("others", float("nan")) for d in diagnostics], 0.4, label="targets of the others")
    b.set_xticks(x)
    b.set_xticklabels(["rho = %g" % d.rho for d in diagnostics])
    b.set_ylabel("IoU")
    b.set_title("Does the model tell the prompts apart?")
    b.set_ylim(0, max(0.05, np.nanmax([d.specificity.get("own", 0.0) for d in diagnostics])) * 1.35)  # room for the legend
    b.grid(axis="y", alpha=0.3)
    b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
