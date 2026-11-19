"""
Throughput benchmark for the fine-tuning: how many images/s does one GPU process, and how much
memory does it need, for a given number of prompts K, batch size and amount of frozen weights.
It also times the CPU side (Foveator + normalization), to see which of the two is the bottleneck.

Random weights and synthetic images are enough: the cost does not depend on their values.

    python segment_those_things/training/bench_throughput.py --model b --k 4 16 64 --batch-size 8
"""

import argparse
import time

import numpy as np  # noqa: F401  (imported before torch: OMP error on some Anaconda setups)
import torch

from segment_those_things.adaptive_multi_foveation import Foveator
from segment_those_things.model import (
    build_segment_those_things_b,
    build_segment_those_things_h,
    build_segment_those_things_l,
)
from segment_those_things.training.batching import collate, prepare_sample
from segment_those_things.training.stt_weights import freeze_pretrained, unfreeze_all

BUILDERS = {
    "b": build_segment_those_things_b,
    "l": build_segment_those_things_l,
    "h": build_segment_those_things_h,
}


def make_batch(foveator, batch_size, k, size, generator):
    """Prepares `batch_size` synthetic images of `size` = (H, W) with k random prompts each."""
    height, width = size
    samples = []
    t0 = time.perf_counter()
    for _ in range(batch_size):
        image = torch.randint(0, 256, (3, height, width), dtype=torch.uint8, generator=generator)
        prompts = torch.rand(k, 2, generator=generator) * torch.tensor([width - 1, height - 1])
        samples.append(prepare_sample(foveator, image, prompts))
    prep_seconds = (time.perf_counter() - t0) / batch_size
    return collate(samples), prep_seconds


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench_step(model, batch_inputs, device, steps, bf16):
    """Seconds per forward+backward step (after one warm-up) and peak memory in GiB."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps + 1):
        model.zero_grad(set_to_none=True)
        sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            masks, iou = model(*batch_inputs)
        # Stand-in for the loss: it touches every output, so the backward is the real one.
        loss = masks.float().mean() + iou.float().mean()
        loss.backward()
        sync(device)
        if i > 0:
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    return float(np.median(times)), peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BUILDERS, default="b")
    parser.add_argument("--k", type=int, nargs="+", default=[4, 16, 64])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rho", type=float, default=0.1)
    parser.add_argument("--size", type=int, nargs=2, default=[1500, 2000], metavar=("H", "W"))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--unfrozen-blocks", type=int, nargs="+", default=[0, 4, 12],
        help="last encoder blocks trainable besides the 3 new MLPs (12 = all blocks, but the "
        "decoder stays frozen); 'full' (everything) is always measured too",
    )
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    generator = torch.Generator().manual_seed(0)
    foveator = Foveator(rho=args.rho)
    model = BUILDERS[args.model]().to(device).train()
    print(f"device={device} model={args.model} batch={args.batch_size} bf16={not args.no_bf16} "
          f"image={args.size} rho={args.rho}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")

    for k in args.k:
        batch, prep = make_batch(foveator, args.batch_size, k, args.size, generator)
        n = batch.num_tokens
        print(f"\nK={k}: N mean {np.mean(n):.0f} max {max(n)} (padded rows "
              f"{1 - np.mean(n) / max(n):.0%}); CPU prep {prep * 1000:.0f} ms/image "
              f"(synthetic, no JPEG decode: add ~50 ms)")
        inputs = tuple(t.to(device) for t in batch.model_inputs())

        configs = [(f"new MLPs + last {b} blocks", b) for b in args.unfrozen_blocks]
        configs.append(("everything trainable", None))
        for label, blocks in configs:
            if blocks is None:
                unfreeze_all(model)
            else:
                freeze_pretrained(model, unfreeze_last_encoder_blocks=blocks)
            try:
                seconds, peak = bench_step(model, inputs, device, args.steps, not args.no_bf16)
            except torch.cuda.OutOfMemoryError:
                print(f"  {label:28s} OUT OF MEMORY at batch {args.batch_size}")
                torch.cuda.empty_cache()
                continue
            print(f"  {label:28s} {args.batch_size / seconds:7.1f} img/s "
                  f"{sum(n) / seconds / 1000:7.1f} ktok/s  peak {peak:5.1f} GiB")


if __name__ == "__main__":
    main()
