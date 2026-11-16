# Adapted from `segment_this_thing/demo.py` of Segment This Thing (STT),
# Copyright (c) Meta Platforms, Inc. and affiliates.
# https://github.com/facebookresearch/segment_this_thing
#
# STT is licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# license (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/). This file is an
# adaptation of the original `demo.py` and is therefore shared under the same license:
# non-commercial use only, with attribution to Meta. Meta does not endorse this adaptation.
#
# Changes with respect to the original: K >= 1 prompts
# (one click adds a prompt, right click clears them) or `--prompts`, one row per prompt, and
# the multi-foveal Foveator. As in the original, selection of the candidate, reconstruction,
# sigmoid, threshold and drawing are done here and not in the predictor.
"""
Usage of a trained model on one image:

    python segment_those_things/demo.py --input img.png --weights ckpt.pth            # click on the image
    python segment_those_things/demo.py --input img.png --weights ckpt.pth \\
        --prompts 583,930 195,733 --save out.png                                     # no window

Without --weights the parameters are randomly initialized: the masks then mean nothing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np  # imported before torch on purpose (OpenMP clash on some Anaconda setups)
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import matplotlib.image  # noqa: E402

from segment_those_things import (  # noqa: E402
    Foveator,
    SegmentThoseThingsPredictor,
    build_segment_those_things_b,
    build_segment_those_things_h,
    build_segment_those_things_l,
)

BUILDERS = {
    "b": build_segment_those_things_b,
    "l": build_segment_those_things_l,
    "h": build_segment_those_things_h,
}
GREEN = np.array([0x32, 0xA8, 0x52], dtype=np.float32)


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """(H, W), (H, W, 2), (H, W, 3) or (H, W, 4) array, uint8 or float in [0, 1] -> (H, W, 3) uint8."""
    if image.dtype != np.uint8:  # PNGs come as float32 in [0, 1]
        image = (image * 255).round().astype(np.uint8)
    if image.ndim == 2:  # grayscale
        image = image[..., None]
    if image.ndim != 3 or image.shape[2] not in (1, 2, 3, 4):
        raise ValueError(f"Expected a grayscale, gray+alpha, RGB or RGBA image, got shape {image.shape}")
    if image.shape[2] <= 2:  # gray (+ alpha): drop alpha and repeat the gray channel
        return np.repeat(image[..., :1], 3, axis=2)
    return image[..., :3]  # RGB (+ alpha)


def draw(fig, image, prompts, prediction, foveator, show_all):
    """
    One row per prompt. Left: the image with all the prompts (the one of the row is filled).
    Then, for the row's prompt, the best candidate by predicted IoU (all three, sorted by IoU,
    with --show-all), with the mask (sigmoid > 0.5) mixed with green on the image.
    """
    import matplotlib.pyplot as plt

    colors = plt.cm.tab10.colors
    fig.clear()
    k = max(len(prompts), 1)
    columns = 3 if show_all else 1
    grid = fig.add_gridspec(k, 1 + columns, width_ratios=[1.6] + [1] * columns)

    ax_input = fig.add_subplot(grid[:, 0])
    ax_input.imshow(image)
    ax_input.set_title("Input Image" if not prompts else "Input Image (click: add, right click: clear)")
    for j, (px, py) in enumerate(prompts):
        ax_input.scatter(
            [px], [py], s=160, color=colors[j % 10], marker="*", edgecolors="white"
        )
        ax_input.annotate(str(j), (px, py), xytext=(5, 5), textcoords="offset points", color="white")
    ax_input.set_axis_off()

    if prediction is None:
        return ax_input

    foveation = prediction.foveation
    num_prompts = len(prompts)
    # Selection: argmax of the predicted IoU over the candidates of each prompt, or all of
    # them sorted by IoU with --show-all. Only the candidates that are shown are reconstructed.
    order = torch.argsort(prediction.iou_scores, dim=1, descending=True)  # (K, M)
    if not show_all:
        order = order[:, :1]
    shown_count = order.shape[1]
    rows = torch.arange(num_prompts, device=order.device).unsqueeze(1)
    chosen = prediction.mask_logits[rows, order]  # (K, C, N, T, T)
    # One reconstruction for everything: the (prompt, candidate) pairs are the channels.
    reconstructed = foveator.reconstruct(
        chosen.permute(2, 0, 1, 3, 4).flatten(1, 2), foveation.leaves, foveation.metadata
    ).unflatten(0, (num_prompts, shown_count))  # (K, C, H, W)

    base = image.astype(np.float32)
    for j in range(num_prompts):
        for c in range(shown_count):
            mask = (reconstructed[j, c].sigmoid() > 0.5).cpu().numpy()[..., None]
            shown = np.where(mask, 0.5 * base + 0.5 * GREEN, base).astype(np.uint8)
            ax = fig.add_subplot(grid[j, 1 + c])
            ax.imshow(shown)
            iou = prediction.iou_scores[j, order[j, c]].item()
            ax.set_title(f"Prompt {j}: IoU = {iou:0.3f}")
            ax.set_axis_off()
    return ax_input


def main() -> None:
    arg_parser = argparse.ArgumentParser("Multi-foveal Segment Those Things demo")
    arg_parser.add_argument("--input", required=True)
    arg_parser.add_argument("--weights", help="state dict of a trained model; random init if omitted")
    arg_parser.add_argument("--model-size", choices=["b", "h", "l"], default="l")
    arg_parser.add_argument("--rho", type=float, default=0.1, help="foveal radius / longest side")
    arg_parser.add_argument("--prompts", nargs="+", help="prompts as x,y; omit to click on the image")
    arg_parser.add_argument("--show-all", action="store_true")
    arg_parser.add_argument("--save", help="save the figure here (requires --prompts)")
    arg_parser.add_argument("--cpu", action="store_true")
    args = arg_parser.parse_args()
    if args.save and not args.prompts:
        arg_parser.error("--save requires --prompts")

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    foveator = Foveator(rho=args.rho).to(device)
    model = BUILDERS[args.model_size]()
    if args.weights:
        model.load_state_dict(torch.load(args.weights, weights_only=True))
    else:
        print("No --weights: random initialization, the masks are meaningless.")
    model = model.to(device).eval()
    predictor = SegmentThoseThingsPredictor(model, foveator)

    image = to_rgb_uint8(matplotlib.image.imread(args.input))
    tensor = torch.from_numpy(image).permute(2, 0, 1).to(device)  # (H, W, 3) -> (3, H, W)

    prompts = []
    if args.prompts:
        prompts = [tuple(float(v) for v in p.split(",")) for p in args.prompts]

    fig = plt.figure(figsize=(12, 5))

    def refresh():
        prediction = predictor.get_prediction(tensor, prompts) if prompts else None
        axis = draw(fig, image, prompts, prediction, foveator, args.show_all)
        fig.canvas.draw_idle()
        return axis

    axis = refresh()

    if args.save:
        fig.savefig(args.save, dpi=70)
        print(f"saved {args.save}")
        return

    def onpress(event):
        nonlocal axis
        if event.inaxes is not axis:
            return
        if event.button == 3:
            prompts.clear()
        elif event.button == 1 and not event.dblclick:
            # Prompts must lie on pixels of the image (0 <= x <= W - 1, 0 <= y <= H - 1).
            x = min(max(int(round(event.xdata)), 0), image.shape[1] - 1)
            y = min(max(int(round(event.ydata)), 0), image.shape[0] - 1)
            prompts.append((float(x), float(y)))
        else:
            return
        axis = refresh()

    fig.canvas.mpl_connect("button_press_event", onpress)
    plt.show()


if __name__ == "__main__":
    main()
