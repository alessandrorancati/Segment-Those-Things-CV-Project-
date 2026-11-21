"""Tests of `training/compare_runs.py` and `training/status.py` on synthetic run directories."""

import json

from segment_those_things.training import status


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


def test_compare_runs_compares_the_diagnostic_runs_with_the_reference(tmp_path):
    from segment_those_things.training import compare_runs

    fake_run(tmp_path, "fase1_rho0.1", steps=1000, every=500)
    fake_run(tmp_path, "prova_k4_rho0.1_lr5e-5", steps=500, every=250)
    lines = compare_runs.table_lines(str(tmp_path), all_runs=True)
    out = chr(10).join(lines)
    assert "base" in out and "k4_lr5e-5" in out  # short names
    assert "last step  1000" in out and "last step   500" in out
    line_250 = [ln for ln in out.splitlines() if ln.strip().startswith("250 |")][0]
    assert line_250.split("|")[1].strip() == "-"  # the reference has no evaluation at step 250


def test_compare_runs_shows_by_default_only_the_runs_of_the_two_variants_up_to_8000_steps(tmp_path):
    from segment_those_things.training import compare_runs

    fake_run(tmp_path, "fase1_rho0.1", steps=1000, every=500)
    fake_run(tmp_path, "prova_entrambi_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_k4_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.1_k4", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.2_k4", steps=500, every=250)  # another rho: not a run of the comparison
    out = chr(10).join(compare_runs.table_lines(str(tmp_path)))
    header = [ln for ln in out.splitlines() if ln.strip().startswith("step")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 (k4)", "L4MLP"]
    assert "entrambi" not in out and "base" not in out
    assert "No runs of the comparison" in chr(10).join(compare_runs.table_lines(str(tmp_path / "empty")))
    # the table stops at the budget of the comparison, and --only keeps only some columns
    fake_run(tmp_path, "prova_k4_rho0.1_long", steps=9000, every=3000)
    later = chr(10).join(compare_runs.table_lines(str(tmp_path), up_to=500, only={"L0"}))
    header = [ln for ln in later.splitlines() if ln.strip().startswith("step")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 (k4)"]


def test_compare_runs_rho_shows_only_the_runs_of_the_choice_of_rho(tmp_path):
    from segment_those_things.training import compare_runs

    fake_run(tmp_path, "prova_k4_rho0.1", steps=500, every=250)
    fake_run(tmp_path, "prova_l4mlp_rho0.1_k4", steps=500, every=250)
    for rho in ("0.2", "0.05", "0.1"):
        fake_run(tmp_path, "prova_l4mlp_rho%s_k16" % rho, steps=500, every=250)
    fake_run(tmp_path, "prova_entrambi_rho0.1_k16", steps=500, every=250)
    out = chr(10).join(compare_runs.table_lines(str(tmp_path), rho=True, up_to=12000))
    header = [ln for ln in out.splitlines() if ln.strip().startswith("step")][0]
    assert [c.strip() for c in header.split("|")[1:]] == ["L0 r0.1", "L4MLP r0.05", "L4MLP r0.1", "L4MLP r0.2"]
    assert "k4" not in out
    # without --rho the new runs are also in the default table
    default = chr(10).join(compare_runs.table_lines(str(tmp_path), up_to=12000))
    assert "L4MLP r0.05" in default and "L0 (k4)" in default
