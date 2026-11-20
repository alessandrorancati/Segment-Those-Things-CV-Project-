"""Tests of `training/plot_curves.py` and `training/status.py` on synthetic run directories."""

import csv
import json

import numpy as np
import pytest

from segment_those_things.training import status
from segment_those_things.training.plot_curves import (
    check_same_validation,
    load_run,
    make_figures,
    smooth,
    summarize,
    summarize_phase1,
)


def fake_run(root, name, rho=0.1, n=0, offset=0, gain=0.0, steps=4000, every=1000, val_id="v"):
    d = root / name
    d.mkdir()
    with open(d / "config.json", "w") as f:
        json.dump({"rho": rho, "unfrozen_blocks": n, "offset_steps": offset, "steps": steps,
                   "val_set_id": val_id}, f)
    with open(d / "metrics.jsonl", "w") as f:
        for s in range(1, steps + 1):
            f.write(json.dumps({"type": "train", "step": s, "total": 1.0 / (1 + s / 500),
                                "dice": 0.8, "seconds": 0.5, "mean_n": 1000 * (1 + rho)}) + "\n")
        for s in range(0, steps + 1, every):
            row = {"type": "eval", "step": s, "loss": 1.0 / (1 + s / 1000), "dice": 0.8,
                   "miou": 0.5 + 0.1 * s / steps + gain * s / steps}
            f.write(json.dumps(row) + "\n")
    (d / "best.pt").write_bytes(b"x")
    return str(d)


def test_smooth_is_a_trailing_moving_average():
    assert np.allclose(smooth([1, 2, 3, 4], window=2), [1, 1.5, 2.5, 3.5])
    assert np.allclose(smooth([1, 2, 3], window=1), [1, 2, 3])


def test_summary_delta_against_the_control(tmp_path):
    runs = [load_run(fake_run(tmp_path, f"n{n}", n=n, gain=0.02 * n)) for n in (0, 2, 4)]
    rows = {r["unfrozen_blocks"]: r for r in summarize(runs)}
    assert rows[0]["delta_best"] == "" and rows[0]["delta_final"] == ""
    assert rows[2]["delta_final"] == pytest.approx(0.04)
    assert rows[4]["delta_best"] == pytest.approx(0.08)
    assert rows[4]["best_step"] == 4000 and rows[4]["seconds_per_step"] == pytest.approx(0.5)


def test_phase1_summary_puts_the_best_rho_first(tmp_path):
    runs = [load_run(fake_run(tmp_path, f"r{r}", rho=r, gain=g)) for r, g in ((0.05, 0.0), (0.1, 0.05), (0.2, 0.02))]
    rows = summarize_phase1(runs)
    assert [r["rho"] for r in rows] == [0.1, 0.2, 0.05]
    assert rows[0]["mean_tokens"] == pytest.approx(1100)
    assert rows[0]["torch"] == ""  # runs launched before the version was logged


def test_figures_and_csv_are_written(tmp_path):
    p1 = [load_run(fake_run(tmp_path, f"p1_{r}", rho=r)) for r in (0.05, 0.1, 0.2)]
    p2 = [load_run(fake_run(tmp_path, f"p2_{n}", n=n, offset=4000, gain=0.01 * n)) for n in (0, 2, 4)]
    make_figures(p1, p2, str(tmp_path / "fig"), window=50)
    names = sorted(p.name for p in (tmp_path / "fig").iterdir())
    assert names == ["1_train_loss.png", "2_validation.png", "3_blocks.png",
                     "4_delta_control.png", "summary_phase1.csv", "summary_phase2.csv"]
    assert all((tmp_path / "fig" / n).stat().st_size > 0 for n in names)
    rows = list(csv.DictReader(open(tmp_path / "fig" / "summary_phase2.csv")))
    assert [r["unfrozen_blocks"] for r in rows] == ["0", "2", "4"]


def fake_decoder_run(tmp_path, name, gain):
    path = fake_run(tmp_path, name, n=0, offset=4000, gain=gain)
    cfg = json.load(open(path + "/config.json"))
    cfg["unfreeze_decoder"] = True
    json.dump(cfg, open(path + "/config.json", "w"))
    return path


def test_decoder_variant_is_not_mistaken_for_the_control(tmp_path):
    control = load_run(fake_run(tmp_path, "c", n=0, offset=4000, gain=0.0))
    dec = load_run(fake_decoder_run(tmp_path, "d", gain=0.05))
    assert control.is_control and not dec.is_control and dec.n_blocks == 0 and dec.decoder
    rows = {(r["unfrozen_blocks"], r["decoder"]): r for r in summarize([dec, control])}
    assert rows[(0, False)]["delta_best"] == "" and rows[(0, True)]["delta_final"] == pytest.approx(0.05)
    make_figures([], [control, dec], str(tmp_path / "dec"))
    names = sorted(p.name for p in (tmp_path / "dec").iterdir())
    assert "4_delta_control.png" in names and "3_blocks.png" in names


def test_phase1_only_and_no_control(tmp_path):
    p1 = [load_run(fake_run(tmp_path, "p1", rho=0.1))]
    make_figures(p1, [], str(tmp_path / "a"))
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == [
        "1_train_loss.png", "2_validation.png", "summary_phase1.csv"]
    p2 = [load_run(fake_run(tmp_path, "p2", n=2))]
    make_figures([], p2, str(tmp_path / "b"))
    names = sorted(p.name for p in (tmp_path / "b").iterdir())
    assert "4_delta_control.png" not in names and "3_blocks.png" in names


def test_warns_when_the_validation_sets_differ(tmp_path):
    a = load_run(fake_run(tmp_path, "a", rho=0.1, val_id="x"))
    b = load_run(fake_run(tmp_path, "b", rho=0.2, val_id="y"))
    assert "WARNING" in check_same_validation([a, b])
    assert check_same_validation([a]) is None


def test_status_reports_finished_and_unfinished_runs(tmp_path):
    done = fake_run(tmp_path, "done", steps=100, every=50)
    half = tmp_path / "half"
    half.mkdir()
    json.dump({"steps": 100}, open(half / "config.json", "w"))
    with open(half / "metrics.jsonl", "w") as f:
        f.write(json.dumps({"type": "train", "step": 40, "seconds": 1.0}) + "\n")
        f.write(json.dumps({"type": "skip", "step": 40}) + "\n")
    states = {s["run"]: s for s in status.main([done, str(half), str(tmp_path / "missing")])}
    assert states["done"]["stato"] == "COMPLETATA" and states["done"]["passi"] == "100/100"
    assert states["half"]["stato"] != "COMPLETATA" and states["half"]["passi_saltati_OOM"] == 1
    assert len(states) == 2


def test_status_of_a_run_made_longer(tmp_path):
    done = fake_run(tmp_path, "done", steps=100, every=50)
    assert status.run_state(done)["stato"] == "COMPLETATA"
    longer = status.run_state(done, steps=200)
    assert longer["stato"] != "COMPLETATA" and longer["passi"] == "100/200"


def test_traccia_compares_the_diagnostic_runs_with_the_reference(tmp_path):
    from segment_those_things.training import traccia

    fake_run(tmp_path, "fase1_rho0.1", steps=1000, every=500)
    fake_run(tmp_path, "prova_k4_rho0.1_lr5e-5", steps=500, every=250)
    lines = traccia.righe_tabella(str(tmp_path), tutto=True)
    out = chr(10).join(lines)
    assert "base" in out and "k4_lr5e-5" in out  # short names
    assert "ultimo passo  1000" in out and "ultimo passo   500" in out
    line_250 = [ln for ln in out.splitlines() if ln.strip().startswith("250 |")][0]
    assert line_250.split("|")[1].strip() == "-"  # the reference has no evaluation at step 250


def test_traccia_shows_by_default_only_the_runs_of_the_two_variants_up_to_8000_steps(tmp_path):
    from segment_those_things.training import traccia

    fake_run(tmp_path, "fase1_rho0.1", steps=1000, every=500)
    fake_run(tmp_path, "prova_entrambi_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_k4_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.1_k4", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.2_k4", steps=500, every=250)  # another rho: not a run of the comparison
    out = chr(10).join(traccia.righe_tabella(str(tmp_path)))
    header = [ln for ln in out.splitlines() if ln.strip().startswith("passo")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 (k4)", "L4MLP"]
    assert "entrambi" not in out and "base" not in out
    assert "Nessuna run dei livelli" in chr(10).join(traccia.righe_tabella(str(tmp_path / "vuoto")))
    # the table stops at the budget of the comparison, and --solo keeps only some columns
    fake_run(tmp_path, "prova_k4_rho0.1_long", steps=9000, every=3000)
    later = chr(10).join(traccia.righe_tabella(str(tmp_path), fino_a=500, solo={"L0"}))
    header = [ln for ln in later.splitlines() if ln.strip().startswith("passo")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 (k4)"]


def test_traccia_rho_shows_only_the_runs_of_the_choice_of_rho(tmp_path):
    from segment_those_things.training import traccia

    fake_run(tmp_path, "prova_k4_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.1_k4", steps=500, every=250)
    for rho in ("0.2", "0.05", "0.1"):
        fake_run(tmp_path, "prova_l4mlp_rho%s_k16" % rho, steps=500, every=250)
    fake_run(tmp_path, "prova_entrambi_rho0.1_k16", steps=500, every=250)
    out = chr(10).join(traccia.righe_tabella(str(tmp_path), rho=True, fino_a=12000))
    header = [ln for ln in out.splitlines() if ln.strip().startswith("passo")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 r0.1", "L4MLP r0.05", "L4MLP r0.1", "L4MLP r0.2"]
    assert "k4" not in out
    # without --rho the new runs are also in the default table
    default = chr(10).join(traccia.righe_tabella(str(tmp_path), fino_a=12000))
    assert "L4MLP r0.05" in default and "L0 (k4)" in default
