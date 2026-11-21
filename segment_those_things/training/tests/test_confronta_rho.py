import json
import os

import numpy as np  # first (OpenMP conflict on Windows)

from segment_those_things.training import confronta_rho as cr


def _run(radice, nome, rho, passi, base, per_k=True, val_set="v1"):
    cartella = os.path.join(radice, nome)
    os.makedirs(cartella)
    with open(os.path.join(cartella, "config.json"), "w") as f:
        json.dump({"rho": rho, "val_set_id": val_set, "max_prompts": 16, "val_max_prompts": 16,
                   "lr_new": 1e-3, "lr_blocks": 1e-5, "images_per_step": 32, "seed": 0}, f)
    with open(os.path.join(cartella, "metrics.jsonl"), "w") as f:
        for s in range(250, passi + 1, 250):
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
    g = cr.carica_corse(r)
    assert list(g) == ["L0", "L4-MLP"]
    assert [c.rho for c in g["L0"]] == [0.05, 0.1]
    assert len(g["L4-MLP"]) == 1


def test_compares_at_the_common_step_and_picks_the_best_rho(tmp_path):
    r = str(tmp_path)
    _run(r, "prova_entrambi_rho0.1_k16", 0.1, 4000, 0.20)
    _run(r, "prova_entrambi_rho0.2_k16", 0.2, 2000, 0.30)  # still running: only 2000 steps
    g = cr.carica_corse(r)["L0"]
    assert cr.passo_comune(g) == 2000
    t = cr.tabella(g, ultime=3)
    assert t[0]["rho"] == 0.2 and all(row["passo_confronto"] == 2000 for row in t)
    # the evaluations after the common step are not used for the run that went further
    assert t[1]["miou"] < 0.20 + 2000 / 1e6 + 1e-9
    assert cr.rho_migliore(g) == 0.2
    assert abs(t[0]["miou_k1"] - 0.4) < 1e-9


def test_warns_when_the_runs_are_not_comparable(tmp_path):
    r = str(tmp_path)
    _run(r, "prova_entrambi_rho0.1_k16", 0.1, 1000, 0.2, val_set="a")
    _run(r, "prova_entrambi_rho0.2_k16", 0.2, 1000, 0.2, val_set="b")
    assert any("insiemi diversi" in a for a in cr.avvisi(cr.carica_corse(r)["L0"]))


def test_same_run_handed_in_twice_keeps_the_longer_one(tmp_path):
    _run(str(tmp_path / "a"), "prova_l4mlp_rho0.1_k16", 0.1, 1000, 0.2)
    _run(str(tmp_path / "b"), "prova_l4mlp_rho0.1_k16", 0.1, 3000, 0.2)
    assert cr.carica_corse(str(tmp_path))["L4-MLP"][0].passo == 3000


def test_runs_without_the_log_by_k_do_not_break_the_table_or_the_figures(tmp_path):
    _run(str(tmp_path), "prova_entrambi_rho0.1_k16", 0.1, 1000, 0.2, per_k=False)
    g = cr.carica_corse(str(tmp_path))
    assert np.isnan(cr.tabella(g["L0"])[0]["miou_k1"])
    assert len(cr.salva_figure(g, str(tmp_path / "fig"))) == 2
    assert os.path.getsize(str(tmp_path / "fig" / "rho_l0_miou.png")) > 0


DIAGNOSTICA = """Run runs/prova_l4mlp_rho0.2_k16, checkpoint last.pt, passo 12000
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


def test_the_text_of_the_diagnostic_is_read_back(tmp_path):
    d = cr.Diagnostica(DIAGNOSTICA)
    assert (d.variante, d.rho, d.passo, d.checkpoint) == ("L4-MLP", 0.2, 12000, "last.pt")
    assert d.miou == 0.444 and d.miou_soglia[1] == 0.39 and d.scelta == 0.444 and d.migliore == 0.556
    assert [r["k"] for r in d.per_k] == ["1", "2-4", "5-8", "9-12", "13-16"]
    assert d.per_k[2] == {"k": "5-8", "immagini": 91, "miou": 0.432, "migliore": 0.516, "dice": 0.351}
    assert d.specificita == {"proprio": 0.416, "altri": 0.03, "somiglianza_predetta": 0.012, "somiglianza_vera": 0.003}
    assert [r["k"] for r in d.specificita_per_k] == ["2", "5-16"] and d.specificita_per_k[1]["proprio"] == 0.406


def test_diagnostics_are_found_anywhere_and_other_text_files_are_ignored(tmp_path):
    (tmp_path / "a" / "diag_rho").mkdir(parents=True)
    (tmp_path / "a" / "diag_rho" / "x.txt").write_text(DIAGNOSTICA, encoding="utf-8")
    (tmp_path / "a" / "note.txt").write_text("not a diagnostic", encoding="utf-8")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "copia.txt").write_text(DIAGNOSTICA, encoding="utf-8")  # the same run handed in twice
    other = DIAGNOSTICA.replace("prova_l4mlp_rho0.2", "prova_entrambi_rho0.1")
    (tmp_path / "b" / "l0.txt").write_text(other, encoding="utf-8")
    g = cr.carica_diagnostiche(str(tmp_path))
    assert list(g) == ["L0", "L4-MLP"] and len(g["L4-MLP"]) == 1
    row = cr.tabella_diagnostica(g["L4-MLP"])[0]
    assert row["K=9-12"] == 0.382 and row["proprio"] == 0.416
    assert len(cr.salva_figure({}, str(tmp_path / "fig"), diagnostiche=g)) == 2
