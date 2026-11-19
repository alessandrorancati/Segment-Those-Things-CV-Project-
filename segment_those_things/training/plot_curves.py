"""
Curves and summary of the fine-tuning runs, from the `config.json` and `metrics.jsonl` that
`train.py` writes in each run directory. Used by the results notebook
(`risultati_finetuning.ipynb`), or from the command line:

    python -m segment_those_things.training.plot_curves \
        --phase1 runs/fase1_rho0.05 runs/fase1_rho0.1 runs/fase1_rho0.2 \
        --phase2 runs/fase2_n0 runs/fase2_n2 runs/fase2_n4 runs/fase2_n8 runs/fase2_n12 --out figures

Figures (PNG) and `summary_phase1.csv`, `summary_phase2.csv`:
  1_train_loss     training loss vs optimizer step: phase 1 (one curve per rho), phase 2 (per n)
  2_validation     validation mIoU and validation loss vs step; phase 2 starts at the step of the
                   phase-1 checkpoint it was started from, so the curves branch from the trunk
  3_blocks         best validation mIoU (and the one at the last step) vs number of unfrozen blocks
  4_delta_control  mIoU of every variant minus that of n = 0 (the MLPs alone, same schedule and
                   data) at the same steps: what the encoder blocks add beyond longer MLP training
The training loss of different rho is not comparable (it lives in the foveated output space, which
depends on the tokenization): rho is chosen on the validation mIoU, which is at full resolution.
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class Run:
    path: str
    config: dict
    train: List[dict]
    evals: List[dict]

    @property
    def name(self) -> str:
        return os.path.basename(os.path.normpath(self.path))

    @property
    def n_blocks(self) -> int:
        return int(self.config["unfrozen_blocks"])

    @property
    def decoder(self) -> bool:
        return bool(self.config.get("unfreeze_decoder", False))

    @property
    def is_control(self) -> bool:
        """The control: the MLPs alone (no encoder block, no decoder)."""
        return self.n_blocks == 0 and not self.decoder

    @property
    def offset(self) -> int:
        return int(self.config.get("offset_steps", 0))


def load_run(path: str) -> Run:
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(path, "metrics.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return Run(
        path=path,
        config=config,
        train=[r for r in rows if r["type"] == "train"],
        evals=sorted((r for r in rows if r["type"] == "eval"), key=lambda r: r["step"]),
    )


def smooth(values: Sequence[float], window: int) -> np.ndarray:
    """Trailing moving average (the first points average what exists)."""
    v = np.asarray(values, dtype=float)
    if window <= 1 or len(v) == 0:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    idx = np.arange(1, len(v) + 1)
    lo = np.maximum(0, idx - window)
    return (c[idx] - c[lo]) / (idx - lo)


def check_same_validation(runs: Sequence[Run]) -> Optional[str]:
    """A warning if the runs were validated on different sets (their mIoU are not comparable)."""
    ids = {r.config.get("val_set_id") for r in runs}
    if len(ids) > 1:
        return (
            f"WARNING: the runs were validated on different sets {sorted(map(str, ids))}: "
            "their mIoU are not comparable. Every run must be given the same first shard."
        )
    return None


def _cost(run: Run) -> dict:
    tail = run.train[-200:]
    return {
        "torch": run.config.get("torch_version", ""),
        "seconds_per_step": float(np.mean([t["seconds"] for t in tail])) if tail else float("nan"),
        "mean_tokens": float(np.mean([t["mean_n"] for t in run.train])) if run.train else float("nan"),
        "steps_done": run.train[-1]["step"] if run.train else 0,
    }


def summarize_phase1(phase1: Sequence[Run]) -> List[dict]:
    """One row per rho, sorted by best validation mIoU (the first row is the rho to keep)."""
    rows = []
    for run in phase1:
        best = max(run.evals, key=lambda e: e["miou"])
        rows.append({
            "run": run.name,
            "rho": run.config["rho"],
            "best_miou": best["miou"],
            "best_step": best["step"],
            "final_miou": run.evals[-1]["miou"],
            **_cost(run),
        })
    return sorted(rows, key=lambda r: -r["best_miou"])


def summarize(phase2: Sequence[Run]) -> List[dict]:
    """Best / final mIoU per run and the delta against the control (n = 0) of phase 2."""
    controls = [r for r in phase2 if r.is_control]
    control = controls[0] if controls else None
    control_by_step = {e["step"]: e["miou"] for e in control.evals} if control else {}
    rows = []
    for run in phase2:
        best = max(run.evals, key=lambda e: e["miou"])
        final = run.evals[-1]
        row = {
            "run": run.name,
            "unfrozen_blocks": run.n_blocks,
            "decoder": run.decoder,
            "best_miou": best["miou"],
            "best_step": best["step"],
            "final_miou": final["miou"],
            "final_step": final["step"],
            "delta_best": "",
            "delta_final": "",
        }
        if control and run is not control:
            row["delta_best"] = best["miou"] - max(e["miou"] for e in control.evals)
            if final["step"] in control_by_step:
                row["delta_final"] = final["miou"] - control_by_step[final["step"]]
        row.update(_cost(run))
        rows.append(row)
    return sorted(rows, key=lambda r: (r["unfrozen_blocks"], r["decoder"]))


# ------------------------------------------------------------------------------ figures


def _label1(r: Run) -> str:
    return f"rho = {r.config['rho']}"


def _label2(r: Run) -> str:
    label = f"n = {r.n_blocks}" + (" + decoder" if r.decoder else "")
    return label + (" (control)" if r.is_control else "")


def fig_train_loss(phase1: Sequence[Run], phase2: Sequence[Run], window: int = 100):
    import matplotlib.pyplot as plt

    groups = [
        ("Phase 1: the 3 MLPs", phase1, _label1),
        ("Phase 2: MLPs + last n blocks", phase2, _label2),
    ]
    groups = [g for g in groups if g[1]]
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4), squeeze=False)
    for ax, (title, runs, label) in zip(axes[0], groups):
        for r in runs:
            steps = [t["step"] for t in r.train]
            loss = [t["total"] for t in r.train]
            (line,) = ax.plot(steps, smooth(loss, window), label=label(r))
            ax.plot(steps, loss, color=line.get_color(), alpha=0.12, linewidth=0.7)
        ax.set(title=title, xlabel="optimizer step (of the run)", ylabel="training loss")
        ax.legend()
    fig.tight_layout()
    return fig


def fig_validation(phase1: Sequence[Run], phase2: Sequence[Run]):
    import matplotlib.pyplot as plt

    fig, (ax_m, ax_l) = plt.subplots(1, 2, figsize=(12, 4))
    for r in phase1:
        x = [e["step"] for e in r.evals]
        ax_m.plot(x, [e["miou"] for e in r.evals], marker="o", ms=3, label=f"phase 1, {_label1(r)}")
        ax_l.plot(x, [e["loss"] for e in r.evals], marker="o", ms=3, label=f"phase 1, {_label1(r)}")
    for r in phase2:
        x = [r.offset + e["step"] for e in r.evals]
        ax_m.plot(x, [e["miou"] for e in r.evals], marker="o", ms=3, linestyle="--",
                  label=f"phase 2, {_label2(r)}")
        ax_l.plot(x, [e["loss"] for e in r.evals], marker="o", ms=3, linestyle="--",
                  label=f"phase 2, {_label2(r)}")
    ax_m.set(title="Validation mIoU", ylabel="mIoU",
             xlabel="optimizer step (phase 2 from the phase-1 checkpoint)")
    ax_l.set(title="Validation loss", xlabel="optimizer step", ylabel="loss")
    ax_m.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_blocks(phase2: Sequence[Run]):
    import matplotlib.pyplot as plt

    all_rows = summarize(phase2)
    rows = [r for r in all_rows if not r["decoder"]]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    n = [r["unfrozen_blocks"] for r in rows]
    ax.plot(n, [r["best_miou"] for r in rows], marker="o", label="best")
    ax.plot(n, [r["final_miou"] for r in rows], marker="s", linestyle="--", label="last step")
    with_decoder = [r for r in all_rows if r["decoder"]]
    if with_decoder:
        ax.scatter([r["unfrozen_blocks"] for r in with_decoder], [r["best_miou"] for r in with_decoder],
                   marker="D", color="k", zorder=3, label="best, with decoder")
    ax.set(title="Validation mIoU vs unfrozen encoder blocks",
           xlabel="unfrozen blocks n", ylabel="mIoU")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_delta(phase2: Sequence[Run]):
    """None if there is no control run (n = 0)."""
    import matplotlib.pyplot as plt

    controls = [r for r in phase2 if r.is_control]
    if not controls:
        return None
    control = {e["step"]: e["miou"] for e in controls[0].evals}
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in phase2:
        if r.is_control:
            continue
        common = [e for e in r.evals if e["step"] in control]
        ax.plot([e["step"] for e in common], [e["miou"] - control[e["step"]] for e in common],
                marker="o", ms=3, label=_label2(r))
    ax.axhline(0, color="k", linewidth=0.6)
    ax.set(title="Validation mIoU minus the control (n = 0)",
           xlabel="optimizer step of phase 2", ylabel="delta mIoU")
    ax.legend()
    fig.tight_layout()
    return fig


def _write_csv(rows: List[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(
    phase1: Sequence[Run], phase2: Sequence[Run], out_dir: str, window: int = 100
) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    warning = check_same_validation(list(phase1) + list(phase2))
    if warning:
        print(warning)
    written = []

    def save(fig, name):
        if fig is None:
            return
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path)

    save(fig_train_loss(phase1, phase2, window), "1_train_loss.png")
    save(fig_validation(phase1, phase2), "2_validation.png")
    if phase2:
        save(fig_blocks(phase2), "3_blocks.png")
        save(fig_delta(phase2), "4_delta_control.png")
    if phase1:
        path = os.path.join(out_dir, "summary_phase1.csv")
        _write_csv(summarize_phase1(phase1), path)
        written.append(path)
    if phase2:
        path = os.path.join(out_dir, "summary_phase2.csv")
        _write_csv(summarize(phase2), path)
        written.append(path)
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--phase1", nargs="*", default=[])
    p.add_argument("--phase2", nargs="*", default=[])
    p.add_argument("--out", default="figures")
    p.add_argument("--window", type=int, default=100, help="moving average of the training loss")
    args = p.parse_args(argv)
    written = make_figures(
        [load_run(d) for d in args.phase1], [load_run(d) for d in args.phase2], args.out, args.window
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
