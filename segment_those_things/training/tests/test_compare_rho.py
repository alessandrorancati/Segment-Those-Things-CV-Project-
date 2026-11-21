import json
import os

import numpy as np  # first (OpenMP conflict on Windows)

from segment_those_things.training import compare_rho as cr


def _run(root, name, rho, steps, base, per_k=True, val_set="v1"):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({"rho": rho, "val_set_id": val_set, "max_prompts": 16, "val_max_prompts": 16,
                   "lr_new": 1e-3, "lr_blocks": 1e-5, "images_per_step": 32, "seed": 0}, f)
    with open(os.path.join(folder, "metrics.jsonl"), "w") as f:
        for s in range(250, steps + 1, 250):
            f.write(json.dumps({"type": "train", "step": s, "seconds": 1.0}) + "\n")
            ev = {"type": "eval", "step": s, "loss": 1.0, "dice": 0.7, "miou": base + s / 1e6}
            if per_k:
                ev.update({"miou_k1": base + 0.1, "miou_k2_4": base, "miou_k5_16": base - 0.1})
            f.write(json.dumps(ev) + "\n")


def test_loads_groups_by_variant_and_ignores_other_runs(tmp_path):
    r = str(tmp_path)
    _run(r, "prova_entrambi_rho0.1_k16", 0.1, 2000, 0.20)
    _run(r, "prova_entrambi_rho0.05_k16", 0.05, 2000, 0.25)
    _run(r, "prova_l4mlp_rho0.1_k16", 0.1, 1000, 0.15)
    _run(r, "prova_k4_rho0.1", 0.1, 1000, 0.5)  # not one of the runs of the comparison
    g = cr.load_runs(r)
    assert list(g) == ["L0", "L4-MLP"]
    assert [c.rho for c in g["L0"]] == [0.05, 0.1]
    assert len(g["L4-MLP"]) == 1


def test_compares_at_the_common_step_and_picks_the_best_rho(tmp_path):
    r = str(tmp_path)
    _run(r, "prova_entrambi_rho0.1_k16", 0.1, 4000, 0.20)
    _run(r, "prova_entrambi_rho0.2_k16", 0.2, 2000, 0.30)  # still running: only 2000 steps
    g = cr.load_runs(r)["L0"]
    assert cr.common_step(g) == 2000
    t = cr.summary_table(g, last=3)
    assert t[0]["rho"] == 0.2 and all(row["comparison_step"] == 2000 for row in t)
    # the evaluations after the common step are not used for the run that went further
    assert t[1]["miou"] < 0.20 + 2000 / 1e6 + 1e-9
    assert cr.best_rho(g) == 0.2
    assert abs(t[0]["miou_k1"] - 0.4) < 1e-9


def test_warns_when_the_runs_are_not_comparable(tmp_path):
    r = str(tmp_path)
    _run(r, "prova_entrambi_rho0.1_k16", 0.1, 1000, 0.2, val_set="a")
    _run(r, "prova_entrambi_rho0.2_k16", 0.2, 1000, 0.2, val_set="b")
    assert any("different sets" in a for a in cr.warnings(cr.load_runs(r)["L0"]))


def test_same_run_handed_in_twice_keeps_the_longer_one(tmp_path):
    _run(str(tmp_path / "a"), "prova_l4mlp_rho0.1_k16", 0.1, 1000, 0.2)
    _run(str(tmp_path / "b"), "prova_l4mlp_rho0.1_k16", 0.1, 3000, 0.2)
    assert cr.load_runs(str(tmp_path))["L4-MLP"][0].step == 3000


def test_runs_without_the_log_by_k_do_not_break_the_table_or_the_figures(tmp_path):
    _run(str(tmp_path), "prova_entrambi_rho0.1_k16", 0.1, 1000, 0.2, per_k=False)
    g = cr.load_runs(str(tmp_path))
    assert np.isnan(cr.summary_table(g["L0"])[0]["miou_k1"])
    assert len(cr.save_figures(g, str(tmp_path / "fig"))) == 2
    assert os.path.getsize(str(tmp_path / "fig" / "rho_l0_miou.png")) > 0


DIAGNOSTICS = """Run runs/prova_l4mlp_rho0.2_k16, checkpoint last.pt, step 12000
Images evaluated: 500

1) mIoU as a function of the logit threshold (0 = probability 0.5)
   threshold -1   mIoU 0.444
   threshold +0   mIoU 0.444
   threshold +1   mIoU 0.390

2) Candidate chosen by the model and best of the 3 (threshold 0)
   chosen by the model   mIoU 0.444
   best of the 3         mIoU 0.556

3) By number of prompts K (threshold 0)
   K         images     mIoU      best     Dice
   1             156    0.505     0.635    0.269
   2-4           161    0.428     0.548    0.337
   5-8            91    0.432     0.516    0.351
   9-12           53    0.382     0.479    0.376
   13-16          39    0.378     0.476    0.395

4) Does the model tell the prompts apart? (344 images with 2-16 prompts, threshold 0)
   IoU of the mask of a prompt with ITS OWN target:                0.416
   IoU with the best of the targets of the OTHER prompts:          0.030
   similarity between the PREDICTED masks of different prompts:    0.012
   similarity between the TRUE masks of different prompts (reference): 0.003

   By band of K:      K        images        own     others    pred.sim.    true sim.
                      2            86      0.440      0.003        0.008        0.000
                      5-16        183      0.406      0.049        0.013        0.004

Dice (mask loss, best candidate) on all the images: 0.327
"""

# The same run as printed by the first version of the script, in Italian: the files already collected stay readable.
DIAGNOSTICS_ITALIAN = """Run runs/prova_l4mlp_rho0.2_k16, checkpoint last.pt, passo 12000
Immagini valutate: 500

1) mIoU in funzione della soglia sul logit (0 = probabilità 0,5)
   soglia -1   mIoU 0.444
   soglia +0   mIoU 0.444
   soglia +1   mIoU 0.390

2) Candidata scelta dal modello e migliore delle 3 (soglia 0)
   scelta dal modello   mIoU 0.444
   migliore delle 3     mIoU 0.556

3) Per numero di prompt K (soglia 0)
   K         immagini     mIoU  migliore     Dice
   1             156    0.505     0.635    0.269
   2-4           161    0.428     0.548    0.337
   5-8            91    0.432     0.516    0.351
   9-12           53    0.382     0.479    0.376
   13-16          39    0.378     0.476    0.395

4) Il modello distingue i prompt? (344 immagini con 2-16 prompt, soglia 0)
   IoU della maschera di un prompt con il SUO bersaglio:          0.416
   IoU con il migliore tra i bersagli degli ALTRI prompt:          0.030
   somiglianza tra le maschere PREDETTE di prompt diversi:         0.012
   somiglianza tra le maschere VERE di prompt diversi (riferimento): 0.003

   Per fascia di K:   K       immagini    proprio      altri sim.predetta     sim.vera
                      2            86      0.440      0.003        0.008        0.000
                      5-16        183      0.406      0.049        0.013        0.004

Dice (loss di maschera, migliore candidata) su tutte le immagini: 0.327
"""


def _check(d):
    assert (d.variant, d.rho, d.step, d.checkpoint) == ("L4-MLP", 0.2, 12000, "last.pt")
    assert d.miou == 0.444 and d.miou_by_threshold[1] == 0.39 and d.chosen == 0.444 and d.best == 0.556
    assert [r["k"] for r in d.by_k] == ["1", "2-4", "5-8", "9-12", "13-16"]
    assert d.by_k[2] == {"k": "5-8", "images": 91, "miou": 0.432, "best": 0.516, "dice": 0.351}
    assert d.specificity == {"own": 0.416, "others": 0.03, "pred_similarity": 0.012, "true_similarity": 0.003}
    assert [r["k"] for r in d.specificity_by_k] == ["2", "5-16"] and d.specificity_by_k[1]["own"] == 0.406


def test_the_text_of_the_diagnostics_is_read_back():
    _check(cr.Diagnostics(DIAGNOSTICS))


def test_the_first_italian_version_of_the_text_is_still_read():
    _check(cr.Diagnostics(DIAGNOSTICS_ITALIAN))


def test_diagnostics_are_found_anywhere_and_other_text_files_are_ignored(tmp_path):
    (tmp_path / "a" / "diag_rho").mkdir(parents=True)
    (tmp_path / "a" / "diag_rho" / "x.txt").write_text(DIAGNOSTICS, encoding="utf-8")
    (tmp_path / "a" / "note.txt").write_text("not a diagnostics", encoding="utf-8")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "copy.txt").write_text(DIAGNOSTICS_ITALIAN, encoding="utf-8")  # the same run handed in twice
    other = DIAGNOSTICS.replace("prova_l4mlp_rho0.2", "prova_entrambi_rho0.1")
    (tmp_path / "b" / "l0.txt").write_text(other, encoding="utf-8")
    g = cr.load_diagnostics(str(tmp_path))
    assert list(g) == ["L0", "L4-MLP"] and len(g["L4-MLP"]) == 1
    row = cr.diagnostics_table(g["L4-MLP"])[0]
    assert row["K=9-12"] == 0.382 and row["own"] == 0.416
    assert len(cr.save_figures({}, str(tmp_path / "fig"), diagnostics=g)) == 2
