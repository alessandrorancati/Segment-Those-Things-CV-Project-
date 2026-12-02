"""
Fine-tuning of SegmentThoseThings from the STT weights, in two phases that differ only in flags.

    # Phase 1: only the three new MLPs train (one run per rho).
    python -m training.code.train --out runs/p1_rho0.1 --rho 0.1 --tars shard1.tar shard2.tar --stt-weights stt_b.pth --steps 25000 --lr-new 1e-3

    # Phase 2: from a phase-1 checkpoint, the MLPs (lower lr) and the last n encoder blocks.
    # n = 0 is the control: the MLPs alone, with the same schedule and the same data.
    python -m training.code.train --out runs/p2_n4 --rho 0.1 --tars shard1.tar shard2.tar --stt-weights stt_b.pth --resume-from runs/p1_rho0.1/best.pt --unfrozen-blocks 4 --steps 10000 --lr-new 1e-4 --lr-blocks 1e-5

One optimizer step = `--images-per-step` images (32), split into micro-batches by a memory budget
and accumulated; the loss of a step is the mean over its images. Data order, K and prompts are a
function of (seed, epoch, step): a run that stops (`--max-minutes`, a crash, the SLURM limit) and is
launched again with the same arguments resumes from `<out>/last.pt` and gives the same result.

Files in --out: config.json, metrics.jsonl (one json per line, "type" train / eval), last.pt
(trainable weights, optimizer, position), best.pt (trainable weights at the best validation mIoU).
Frozen weights are never saved: they come from the STT checkpoint.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, Optional

import numpy as np  # noqa: F401  (before torch: OMP error on some Anaconda setups)
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from stt_tools.cache import Replay
from stt_tools.options import Option, make_parser
from segment_those_things.model import (
    SegmentThoseThings,
    build_segment_those_things_b,
    build_segment_those_things_h,
    build_segment_those_things_l,
)
from .evaluate import evaluate, to_device
from .loss import LossWeights, segmentation_loss
from .sa1b import (
    SA1BDataset,
    StepCollator,
    StepSampler,
    batch_targets,
    validation_items,
)
from .stt_weights import freeze_pretrained, load_stt_weights, parameter_groups


def build_tiny(
    decoder_prompt_as_token: bool = False,
    decoder_per_prompt_decoding: bool = False,
    decoder_shared_mlp_position: bool = False,
) -> SegmentThoseThings:
    """A very small model for smoke tests on a CPU; not for real runs."""
    return SegmentThoseThings(
        num_registers=1,
        patch_size=16,
        encoder_depth=2,
        encoder_embedding_dim=48,
        encoder_num_heads=4,
        feature_dim=32,
        decoder_depth=2,
        decoder_num_heads=4,
        decoder_upsample_dim_reduction_rates=[2, 4, 8, 8],
        decoder_mask_head_hidden_dim=32,
        decoder_mask_head_depth=3,
        decoder_mlp_dim=64,
        decoder_iou_head_hidden_dim=32,
        decoder_prompt_as_token=decoder_prompt_as_token,
        decoder_per_prompt_decoding=decoder_per_prompt_decoding,
        decoder_shared_mlp_position=decoder_shared_mlp_position,
    )


MODELS = {
    "b": build_segment_those_things_b,
    "l": build_segment_those_things_l,
    "h": build_segment_those_things_h,
    "tiny": build_tiny,
}


# The options of a training run, in the order of --help and of the run's config.json (see stt_tools.options:
# the type of a number comes from its default, so a float default is written 1.0, never 1).
TRAIN_OPTIONS = [
    Option("out", required=True),
    Option("tars", nargs="+", required=True),
    Option("stt-weights", required=True),
    Option("resume-from", help="phase-1 checkpoint (best.pt / last.pt)"),
    Option("model", "b", choices=MODELS),
    Option("rho", type=float, required=True),
    Option("unfrozen-blocks", 0),
    Option("shared-mlp-position", flag=True,
           help="decoder: ONE learned MLP of (x, y, level) for the position of the tokens and of the prompts (level 0)"),
    Option("prompt-as-token", flag=True,
           help="decoder (goes with --per-prompt-decoding): the prompt is a fifth token of its group, self-attention only inside the group"),
    Option("per-prompt-decoding", flag=True,
           help="decoder (goes with --prompt-as-token): one decoder pass per prompt on its own copy of the context"),
    Option("unfreeze-decoder", flag=True, help="also train the whole mask decoder (lr of --lr-blocks)"),
    Option("steps", type=int, required=True, help="optimizer steps of THIS run"),
    Option("images-per-step", 32),
    Option("max-prompts", 100, help="largest K in TRAINING"),
    Option("val-max-prompts", 0,
           help="largest K of the VALIDATION set (0 = same as --max-prompts); use 100 in diagnostic runs that train with a smaller K"),
    Option("train-images", 0,
           help="train only on the first N images after the validation ones (0 = all): overfitting diagnostic"),
    Option("budget", 2_000_000, help="micro-batch: images x Kmax x Nmax"),
    Option("max-images", 64, help="images per micro-batch, at most"),
    Option("lr-new", 1e-3),
    Option("lr-blocks", 1e-5),
    Option("weight-decay", 0.001),
    Option("warmup", 500),
    Option("clip", 1.0),
    Option("val-images", 500),
    Option("eval-every", 1000),
    Option("cache-validation", flag=True,
           help="keep the validation steps in RAM after the first evaluation (same results, no reloading; "
                "about 1-2 MB per validation image)"),
    Option("ckpt-every", 1000),
    Option("keep-every", 0,
           help="also keep a permanent copy of the weights (step_<N>.pt) every this many steps; 0 = never"),
    Option("workers", 6),
    Option("seed", 0),
    Option("val-seed", 12345),
    Option("loss-chunk", 16),
    Option("max-minutes", type=float),
    Option("no-amp", flag=True),
    Option("device", "cuda" if torch.cuda.is_available() else "cpu"),
]


def parse_args(argv=None) -> argparse.Namespace:
    # RawTextHelpFormatter keeps the indented commands of the module docstring readable in --help.
    parser = make_parser(TRAIN_OPTIONS, description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    return parser.parse_args(argv)


# ------------------------------------------------------------------------------ helpers


def trainable_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_atomic(payload, path: str) -> None:
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_trainable(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Checkpoint with unknown parameters: {result.unexpected_keys}")


def lr_factor(step: int, warmup: int) -> float:
    return min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0


class MetricsLog:
    """
    metrics.jsonl: appended. On resume the lines after the checkpoint step are dropped; in a fresh
    run (no checkpoint) a file left by an earlier run that died before its first checkpoint is
    removed, so the curves never mix two runs.
    """

    def __init__(self, path: str, resume_step: Optional[int]):
        self.path = path
        if not os.path.exists(path):
            return
        if resume_step is None:
            os.remove(path)
            return
        with open(path, encoding="utf8") as f:
            lines = [ln for ln in f if json.loads(ln)["step"] <= resume_step]
        with open(path, "w", encoding="utf8", newline="\n") as f:
            f.writelines(lines)

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------------- run


def single_thread_worker(_worker_id: int) -> None:
    """One thread per data worker: 5 workers x (all the cores) threads would compete for the
    few CPUs of the job, slowing down also the main process that drives the GPU."""
    torch.set_num_threads(1)


def raise_open_files_limit() -> None:
    """DataLoader workers pass tensors through file descriptors: use the highest allowed limit."""
    try:
        import resource
    except ImportError:  # Windows
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 65536 if hard == resource.RLIM_INFINITY else hard
    if soft != resource.RLIM_INFINITY and soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (ValueError, OSError):
            pass


def run(args: argparse.Namespace) -> str:
    """Returns "done" or "paused" (stopped by --max-minutes; launch it again to resume)."""
    started = time.time()
    raise_open_files_limit()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    amp = (device.type == "cuda") and not args.no_amp
    torch.manual_seed(args.seed)

    foveator = Foveator(rho=args.rho)
    val_max_prompts = args.val_max_prompts or args.max_prompts
    dataset = SA1BDataset(
        args.tars, foveator, max_prompts=max(args.max_prompts, val_max_prompts)
    )
    if len(dataset) < args.val_images + args.images_per_step:
        raise ValueError(
            f"The shards have {len(dataset)} images: not enough for {args.val_images} of "
            f"validation and a step of {args.images_per_step}."
        )
    val_indices = list(range(args.val_images))  # the first images of the first shard
    # Identifies the validation set (images, K / prompt seed): runs whose numbers are compared
    # must have the same one, so they must be given the same first shard.
    val_set_id = hashlib.md5(
        ("|".join(dataset.records[i][1]["key"] for i in val_indices)
         + f"|{val_max_prompts}|{args.val_seed}").encode()
    ).hexdigest()[:12]
    train_end = args.val_images + args.train_images if args.train_images else len(dataset)
    train_indices = list(range(args.val_images, min(train_end, len(dataset))))

    model = MODELS[args.model](
        decoder_prompt_as_token=args.prompt_as_token,
        decoder_per_prompt_decoding=args.per_prompt_decoding,
        decoder_shared_mlp_position=args.shared_mlp_position,
    )
    report = load_stt_weights(model, args.stt_weights)
    offset_steps = 0
    if args.resume_from:
        phase1 = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        load_trainable(model, phase1["trainable"])
        offset_steps = int(phase1["step"]) + int(phase1.get("offset_steps", 0))
    model.to(device)

    freeze_pretrained(
        model,
        unfreeze_last_encoder_blocks=args.unfrozen_blocks,
        unfreeze_decoder=args.unfreeze_decoder,
    )
    groups = parameter_groups(model, args.lr_new, args.lr_blocks)
    for g in groups:
        g["base_lr"] = g["lr"]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    trainable = [p for p in model.parameters() if p.requires_grad]

    step = epoch = step_in_epoch = 0
    best = {"miou": -1.0, "step": -1}
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    resumed = os.path.exists(last_path)
    if resumed:
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        load_trainable(model, ckpt["trainable"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, epoch, step_in_epoch = ckpt["step"], ckpt["epoch"], ckpt["step_in_epoch"]
        best = ckpt["best"]
    log = MetricsLog(os.path.join(args.out, "metrics.jsonl"), step if resumed else None)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf8", newline="\n") as f:
        json.dump(
            {**vars(args), "offset_steps": offset_steps, "val_set_id": val_set_id,
             "trainable_parameters": int(sum(p.numel() for p in trainable)),
             "new_parameters": len(report.new),
             "torch_version": torch.__version__, "numpy_version": np.__version__},
            f, indent=2,
        )

    weights = LossWeights()
    collator = StepCollator(args.budget, args.max_images)
    sampler = StepSampler(
        len(dataset), args.images_per_step, args.max_prompts, args.seed, indices=train_indices
    )
    sampler.epoch, sampler.start_step = epoch, step_in_epoch
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collator, num_workers=args.workers,
        worker_init_fn=single_thread_worker,
    )
    val_items = validation_items(val_indices, val_max_prompts, args.val_seed)
    val_chunks = [val_items[i : i + args.images_per_step] for i in range(0, len(val_items), args.images_per_step)]
    val_loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=val_chunks, collate_fn=collator, num_workers=args.workers,
        worker_init_fn=single_thread_worker,
    )
    if args.cache_validation:
        # The validation items are fixed, so every evaluation gets the same steps: they are built once.
        val_loader = Replay(val_loader)

    def do_eval() -> None:
        nonlocal best
        t0 = time.time()
        result = evaluate(model, foveator, val_loader, device, amp, weights, args.loss_chunk)
        model.train()
        log.write({"type": "eval", "step": step, **result, "seconds": time.time() - t0})
        print(f"[eval] step {step}: mIoU {result['miou']:.4f} loss {result['loss']:.4f}", flush=True)
        if result["miou"] > best["miou"]:
            best = {"miou": result["miou"], "step": step}
            save_atomic(
                {"trainable": trainable_state(model), "step": step, "miou": result["miou"],
                 "offset_steps": offset_steps, "config": vars(args)},
                best_path,
            )

    def save_last() -> None:
        save_atomic(
            {"trainable": trainable_state(model), "optimizer": optimizer.state_dict(),
             "step": step, "epoch": epoch, "step_in_epoch": step_in_epoch, "best": best,
             "offset_steps": offset_steps, "config": vars(args)},
            last_path,
        )

    model.train()
    if step == 0 and not resumed:
        do_eval()  # the starting point of the curves

    def clock() -> float:
        # Waits for the GPU, so that the time of each phase is attributed to that phase.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.time()

    def forward_backward(batch):
        """Accumulates the gradient of one optimizer step; returns the sums to log and the
        seconds spent in each phase (model forward, targets, loss, backward)."""
        sums = {"total": 0.0, "focal": 0.0, "dice": 0.0, "iou_loss": 0.0}
        times = {"t_forward": 0.0, "t_targets": 0.0, "t_loss": 0.0, "t_backward": 0.0}
        k_sum = n_sum = 0
        for micro in batch.micro_batches:
            mb = micro.model_batch
            def lap(phase: str, since: float) -> float:
                now = clock()
                times[phase] += now - since
                return now

            t = clock()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, iou_pred = model(*to_device(micro, device))
            t = lap("t_forward", t)
            target, weight = batch_targets(foveator, micro, device)
            t = lap("t_targets", t)
            out = segmentation_loss(
                logits, iou_pred, target, weight, mb.valid_prompt_mask,
                weights=weights, prompt_chunk=args.loss_chunk,
            )
            t = lap("t_loss", t)
            (out.total.sum() / batch.num_images).backward()
            lap("t_backward", t)
            sums["total"] += float(out.total.detach().sum())
            sums["focal"] += float(out.focal.sum())
            sums["dice"] += float(out.dice.sum())
            sums["iou_loss"] += float(out.iou.sum())
            k_sum += sum(mb.num_prompts)
            n_sum += sum(mb.num_tokens)
        return sums, k_sum, n_sum, times

    images_seen = step * args.images_per_step
    status = "done"
    last_end = None
    while step < args.steps and status == "done":
        for batch in loader:
            t0 = time.time()
            # Time spent waiting for the data workers (0 if they are ahead of the GPU).
            t_data = t0 - last_end if last_end is not None else 0.0
            factor = lr_factor(step, args.warmup)
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * factor
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            out_of_memory = False
            try:
                sums, k_sum, n_sum, times = forward_backward(batch)
            except torch.cuda.OutOfMemoryError:
                out_of_memory = True
            if out_of_memory:
                # A step too big for the GPU is skipped (no update) instead of killing an
                # unattended run; the data position moves on, so a resumed run skips it too.
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                step_in_epoch += 1
                log.write({"type": "skip", "step": step, "keys": [k for m in batch.micro_batches for k in m.keys]})
                print(f"[skip] out of memory at step {step}", flush=True)
                last_end = time.time()
                continue
            t_opt = clock()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.clip))
            optimizer.step()
            times["t_optimizer"] = clock() - t_opt
            times["t_data"] = t_data
            step += 1
            step_in_epoch += 1
            images_seen += batch.num_images

            log.write({
                "type": "train", "step": step, "images": images_seen,
                **{k: v / batch.num_images for k, v in sums.items()},
                "grad_norm": grad_norm,
                "lr": [g["lr"] for g in optimizer.param_groups],
                "mean_k": k_sum / batch.num_images, "mean_n": n_sum / batch.num_images,
                "micro_batches": len(batch.micro_batches),
                "gpu_gb": (torch.cuda.max_memory_allocated(device) / 2**30
                           if device.type == "cuda" else 0.0),
                "seconds": time.time() - t0,
                **times,
            })
            if step % args.eval_every == 0 or step == args.steps:
                do_eval()
            finished = step >= args.steps
            out_of_time = (
                args.max_minutes is not None and (time.time() - started) / 60 > args.max_minutes
            )
            if finished or out_of_time or step % args.ckpt_every == 0:
                save_last()
            if args.keep_every and step % args.keep_every == 0:
                save_atomic(
                    {"trainable": trainable_state(model), "step": step, "best": best,
                     "offset_steps": offset_steps, "config": vars(args)},
                    os.path.join(args.out, "step_%d.pt" % step),
                )
            last_end = time.time()
            if finished:
                break
            if out_of_time:
                status = "paused"
                break
        else:
            epoch += 1
            step_in_epoch = 0
            sampler.epoch, sampler.start_step = epoch, 0
    print(f"[{status}] step {step}/{args.steps}, best mIoU {best['miou']:.4f} at step {best['step']}")
    return status


def main(argv=None) -> None:
    status = run(parse_args(argv))
    sys.exit(0 if status == "done" else 3)


if __name__ == "__main__":
    main()
