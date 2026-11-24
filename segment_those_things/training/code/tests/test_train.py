"""
Smoke tests of the fine-tuning loop on a tiny model and a synthetic shard, on the CPU: the files
it writes, the freezing of the two phases, and that a stopped run resumed gives the same result.
"""

import json

import pytest
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from segment_those_things.training.code.core.evaluate import prompt_ious
from segment_those_things.training.code.core.stt_weights import NEW_MODULES
from segment_those_things.training.code.core.train import parse_args, run

from synth import H, W, make_shard, rectangle
from test_stt_weights import small_stt


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    make_shard(root / "sa_1.tar", num_images=8)
    torch.save(small_stt().state_dict(), root / "stt.pth")
    return root


def args_for(env, out, **kw):
    base = {
        "--out": str(env / out), "--tars": str(env / "sa_1.tar"),
        "--stt-weights": str(env / "stt.pth"), "--model": "tiny", "--rho": "0.3",
        "--steps": "4", "--images-per-step": "2", "--max-prompts": "3", "--val-images": "2",
        "--eval-every": "2", "--ckpt-every": "2", "--workers": "0", "--warmup": "2",
        "--device": "cpu", "--budget": "1000000",
    }
    base.update({f"--{k.replace('_', '-')}": str(v) for k, v in kw.items()})
    argv = []
    for k, v in base.items():
        argv += [k, v]
    return parse_args(argv)


def read_metrics(path):
    return [json.loads(line) for line in open(path)]


def test_phase1_files_and_metrics(env):
    assert run(args_for(env, "p1")) == "done"
    rows = read_metrics(env / "p1" / "metrics.jsonl")
    train = [r for r in rows if r["type"] == "train"]
    evals = [r for r in rows if r["type"] == "eval"]
    assert [r["step"] for r in train] == [1, 2, 3, 4]  # crosses an epoch (3 steps per epoch)
    assert [r["step"] for r in evals] == [0, 2, 4]
    assert all(torch.isfinite(torch.tensor([r["total"], r["grad_norm"]])).all() for r in train)
    assert all(0.0 <= r["miou"] <= 1.0 and r["images"] == 2 for r in evals)
    phases = ("t_data", "t_forward", "t_targets", "t_loss", "t_backward", "t_optimizer")
    assert all(all(r[p] >= 0 for p in phases) for r in train)  # where the time of a step goes
    config = json.load(open(env / "p1" / "config.json"))
    assert config["torch_version"] == torch.__version__ and config["numpy_version"]
    for name in ("last.pt", "best.pt", "config.json"):
        assert (env / "p1" / name).exists()
    state = torch.load(env / "p1" / "last.pt", weights_only=False)["trainable"]
    assert state and all(k.startswith(NEW_MODULES) for k in state)  # phase 1: only the new MLPs


def test_resume_gives_the_same_result_as_an_uninterrupted_run(env):
    run(args_for(env, "straight", steps=4))
    run(args_for(env, "split", steps=2))
    run(args_for(env, "split", steps=4))  # same --out: resumes from last.pt
    a = torch.load(env / "straight" / "last.pt", weights_only=False)
    b = torch.load(env / "split" / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 4
    for k in a["trainable"]:
        torch.testing.assert_close(a["trainable"][k], b["trainable"][k], rtol=1e-4, atol=1e-5)
    ra = [r for r in read_metrics(env / "straight" / "metrics.jsonl") if r["type"] == "train"]
    rb = [r for r in read_metrics(env / "split" / "metrics.jsonl") if r["type"] == "train"]
    assert [r["step"] for r in rb] == [1, 2, 3, 4]  # no duplicated lines
    for x, y in zip(ra, rb):
        assert x["total"] == pytest.approx(y["total"], rel=1e-3)
        assert x["mean_k"] == y["mean_k"] and x["mean_n"] == y["mean_n"]


def test_phase2_trains_the_last_blocks_from_the_phase1_checkpoint(env):
    run(args_for(env, "p1b"))
    p1 = torch.load(env / "p1b" / "best.pt", weights_only=False)
    out = run(args_for(env, "p2", resume_from=env / "p1b" / "best.pt", unfrozen_blocks=1,
                       steps=2, lr_new=1e-4, lr_blocks=1e-5))
    assert out == "done"
    config = json.load(open(env / "p2" / "config.json"))
    assert config["offset_steps"] == p1["step"] and config["unfrozen_blocks"] == 1
    state = torch.load(env / "p2" / "last.pt", weights_only=False)["trainable"]
    assert any(k.startswith("image_encoder.blocks.1.") for k in state)
    assert not any(k.startswith("image_encoder.blocks.0.") for k in state)  # tiny model: depth 2
    train = [r for r in read_metrics(env / "p2" / "metrics.jsonl") if r["type"] == "train"]
    assert len(train[0]["lr"]) == 2  # MLPs and blocks have their own learning rate


def test_phase_two_can_also_train_the_decoder(env):
    run(args_for(env, "p1c"))
    args = args_for(env, "p2dec", resume_from=env / "p1c" / "best.pt", unfrozen_blocks=0,
                    steps=2, lr_new=1e-4, lr_blocks=1e-5)
    args.unfreeze_decoder = True  # the flag --unfreeze-decoder, set after the parsing
    assert run(args) == "done"
    config = json.load(open(env / "p2dec" / "config.json"))
    assert config["unfreeze_decoder"] is True
    state = torch.load(env / "p2dec" / "last.pt", weights_only=False)["trainable"]
    assert any(k.startswith("mask_decoder.transformer.") for k in state)  # not only the new MLPs
    assert any(k.startswith("mask_decoder.iou_prediction_head.") for k in state)
    assert not any(k.startswith("image_encoder.blocks.") for k in state)


def test_diagnostic_options_train_on_few_images_and_small_k_with_the_same_validation(env):
    full = args_for(env, "diag_full", max_prompts=3)
    run(full)
    # Training with K <= 1 and on 2 images only, validated on the SAME set as the full run (K up to 3).
    small = args_for(env, "diag_small", max_prompts=1, val_max_prompts=3, train_images=2, steps=3)
    assert run(small) == "done"
    c_full = json.load(open(env / "diag_full" / "config.json"))
    c_small = json.load(open(env / "diag_small" / "config.json"))
    assert c_small["val_set_id"] == c_full["val_set_id"]  # comparable validation numbers
    ev_full = [r for r in read_metrics(env / "diag_full" / "metrics.jsonl") if r["type"] == "eval"]
    ev_small = [r for r in read_metrics(env / "diag_small" / "metrics.jsonl") if r["type"] == "eval"]
    assert ev_small[0]["miou"] == pytest.approx(ev_full[0]["miou"])  # the same starting point, step 0
    assert ev_small[0]["loss"] == pytest.approx(ev_full[0]["loss"], rel=1e-5)
    train = [r for r in read_metrics(env / "diag_small" / "metrics.jsonl") if r["type"] == "train"]
    assert all(r["mean_k"] == 1 for r in train)  # one prompt per image in training
    with pytest.raises(ValueError):  # a step needs at least images_per_step images
        run(args_for(env, "diag_too_few", train_images=1))


def test_detailed_evaluation_and_the_diagnostic_report(env, capsys):
    from segment_those_things.training.code import compare_rho, diagnostics
    from segment_those_things.training.code.core.evaluate import evaluate_detailed
    from segment_those_things.training.code.core.sa1b import SA1BDataset, StepCollator, validation_items
    from segment_those_things.training.code.core.train import build_tiny, load_trainable

    run(args_for(env, "diag_run", max_prompts=3, steps=2))
    cfg = json.load(open(env / "diag_run" / "config.json"))
    foveator = Foveator(rho=cfg["rho"])
    dataset = SA1BDataset([str(env / "sa_1.tar")], foveator, max_prompts=3)
    items = [(i, 3, 100 + i) for i in range(cfg["val_images"])]  # three prompts per image
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=[items], collate_fn=StepCollator(10**9), num_workers=0)
    model = build_tiny()
    load_trainable(model, torch.load(env / "diag_run" / "last.pt", weights_only=False)["trainable"])
    records = evaluate_detailed(model, foveator, loader, torch.device("cpu"), amp=False,
                                thresholds=(-100.0, 0.0, 100.0))
    assert len(records) == cfg["val_images"]
    for r in records:
        assert 1 <= r["k"] <= 3 and r["oracle"] >= r["miou"][0.0] - 1e-6  # the best of 3 is never worse
        assert r["miou"][100.0] == 0.0  # nothing above a huge threshold: empty prediction
        assert r["miou"][-100.0] > 0.0  # everything foreground: the intersection is the whole mask
    summary = diagnostics.summarize(records)
    assert summary["images"] == len(records) and summary["by_k"]
    text = chr(10).join(diagnostics.report(summary))
    assert "threshold" in text and "best of the 3" in text and "By number of prompts" in text
    assert any(r["spec"] for r in records) and "tell the prompts apart" in text  # images with 2-3 prompts exist
    parsed = compare_rho.Diagnostics("Run runs/prova_l4mlp_rho0.1_k16, checkpoint last.pt, step 7" + chr(10) + text)
    assert parsed.step == 7 and parsed.by_k and parsed.specificity_by_k
    assert abs(parsed.miou - summary["miou_by_threshold"][0.0]) < 1e-3 and abs(parsed.best - summary["oracle"]) < 1e-3
    assert set(parsed.specificity) == {"own", "others", "pred_similarity", "true_similarity"}
    assert "By band of K" in text and summary["specificity_by_k"]  # the same measure split by K
    assert all(r["spec"] is None for r in records if r["k"] == 1)


def test_l4mlp_option_trains_resumes_and_chains_phases(env):
    args = args_for(env, "mlp1", steps=2)
    args.shared_mlp_position = True
    args.prompt_as_token = True
    args.per_prompt_decoding = True
    assert run(args) == "done"
    config = json.load(open(env / "mlp1" / "config.json"))
    assert config["shared_mlp_position"] and config["prompt_as_token"] and config["per_prompt_decoding"]
    state = torch.load(env / "mlp1" / "last.pt", weights_only=False)["trainable"]
    assert any(k.startswith("mask_decoder.position_mlp.") for k in state)
    assert not any(k.startswith(("mask_decoder.pos_enc.", "mask_decoder.prompt_encoder.")) for k in state)
    # phase 2 from this checkpoint, with the same options, and the decoder unfrozen
    nxt = args_for(env, "mlp2", resume_from=env / "mlp1" / "best.pt", steps=2, lr_new=1e-4, lr_blocks=1e-5)
    nxt.shared_mlp_position = True
    nxt.prompt_as_token = True
    nxt.per_prompt_decoding = True
    nxt.unfreeze_decoder = True
    assert run(nxt) == "done"
    # a checkpoint made with the options cannot be loaded into a model without them
    wrong = args_for(env, "mlp_wrong", resume_from=env / "mlp1" / "best.pt", steps=1)
    with pytest.raises(RuntimeError):
        run(wrong)


def test_prompt_specificity_on_hand_made_masks():
    from segment_those_things.training.code.core.evaluate import prompt_specificity

    def box(y0, y1, x0, x1):
        m = torch.zeros(20, 20, dtype=torch.bool)
        m[y0:y1, x0:x1] = True
        return m

    a, b, c = box(0, 6, 0, 6), box(0, 6, 10, 16), box(12, 18, 0, 6)  # three disjoint ground truths
    gt = torch.stack([a, b, c])
    perfect = prompt_specificity(gt.clone(), gt)
    assert perfect["own"] == 1.0 and perfect["other"] == 0.0
    assert perfect["pred_similarity"] == 0.0 and perfect["gt_similarity"] == 0.0
    # a model that ignores which prompt it answers: the same mask (the union) for every prompt
    union = (a | b | c)
    blind = prompt_specificity(union.expand(3, -1, -1).clone(), gt)
    assert blind["pred_similarity"] == 1.0 and blind["gt_similarity"] == 0.0
    assert abs(blind["own"] - blind["other"]) < 1e-6  # no better with its own target than with another one
    assert blind["own"] < 0.5 and blind["own"] == pytest.approx(36 / 108)
    # empty predictions do not divide by zero
    empty = prompt_specificity(torch.zeros_like(gt), gt)
    assert empty["own"] == 0.0 and empty["pred_similarity"] == 0.0


def test_pause_by_time_and_resume(env):
    assert run(args_for(env, "pause", max_minutes=0)) == "paused"
    rows = read_metrics(env / "pause" / "metrics.jsonl")
    assert max(r["step"] for r in rows) == 1
    assert run(args_for(env, "pause")) == "done"
    train = [r for r in read_metrics(env / "pause" / "metrics.jsonl") if r["type"] == "train"]
    assert [r["step"] for r in train] == [1, 2, 3, 4]


def test_not_enough_images_raises(env):
    with pytest.raises(ValueError):
        run(args_for(env, "small", val_images=8))


def test_prompt_ious_exact_cases():
    foveator = Foveator(rho=0.3)
    leaves, metadata = foveator.build_leaves((W, H), torch.tensor([[40.0, 30.0]]))
    gt = torch.from_numpy(rectangle(10, 30, 20, 60))[None]
    ones = torch.ones(1, len(leaves), 16, 16)
    assert prompt_ious(foveator, ones, leaves, metadata, gt).item() == pytest.approx(
        float(gt.sum()) / (H * W)
    )
    assert prompt_ious(foveator, -ones, leaves, metadata, gt).item() == 0.0
    both = torch.cat([ones, -ones])
    out = prompt_ious(foveator, both, leaves, metadata, gt.expand(2, -1, -1), chunk=1)
    assert out.shape == (2,) and out[1] == 0.0


def test_stale_metrics_of_a_run_without_checkpoint_are_discarded(env):
    out = env / "stale"
    out.mkdir()
    (out / "metrics.jsonl").write_text(json.dumps({"type": "train", "step": 99, "total": 1.0}) + "\n")
    run(args_for(env, "stale", steps=2))
    steps = [r["step"] for r in read_metrics(out / "metrics.jsonl") if r["type"] == "train"]
    assert steps == [1, 2]


def test_val_set_id_is_in_the_config_and_depends_on_the_validation_images(env):
    run(args_for(env, "id_a"))
    run(args_for(env, "id_b"))
    run(args_for(env, "id_c", val_images=3))
    ids = [json.load(open(env / n / "config.json"))["val_set_id"] for n in ("id_a", "id_b", "id_c")]
    assert ids[0] == ids[1] != ids[2]


def test_a_step_that_runs_out_of_memory_is_skipped_and_the_run_goes_on(env, monkeypatch):
    import segment_those_things.training.code.core.train as train_module

    real = train_module.segmentation_loss
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(*a, **kw)

    monkeypatch.setattr(train_module, "segmentation_loss", flaky)
    assert run(args_for(env, "oom", steps=3)) == "done"
    rows = read_metrics(env / "oom" / "metrics.jsonl")
    assert [r["step"] for r in rows if r["type"] == "train"] == [1, 2, 3]
    assert len([r for r in rows if r["type"] == "skip"]) == 1


def test_environment_check_reports_the_differences():
    from segment_those_things.training.code import env_check

    expected = {"torch": "2.14.1+cu126", "numpy": "2.4.6"}
    assert env_check.differences(expected, dict(expected)) == []
    out = env_check.differences(expected, {"torch": "2.15.0", "numpy": "2.4.6"})
    assert len(out) == 1 and "torch" in out[0] and "2.15.0" in out[0]
    assert "non installato" in env_check.differences(expected, {})[0]
    assert env_check.installed_versions(["numpy"])["numpy"]


def test_validation_log_splits_the_miou_by_number_of_prompts(env):
    assert run(args_for(env, "bk", steps=2)) == "done"
    evals = [r for r in read_metrics(env / "bk" / "metrics.jsonl") if r["type"] == "eval"]
    assert evals
    row = evals[-1]
    buckets = {k: v for k, v in row.items() if k.startswith("miou_k")}
    assert buckets, "no per-K mIoU in the eval row"
    assert all(0.0 <= v <= 1.0 for v in buckets.values())
    # the images of the buckets add up to the images of the validation set
    assert sum(v for k, v in row.items() if k.startswith("images_k")) == row["images"]
