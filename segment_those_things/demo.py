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
# sigmoid, threshold and drawing are done here and not in the predictor. `--weights` also takes a
# fine-tuning checkpoint (either model variant), completed with the STT weights.
"""
Usage of a trained model on one image:

    python segment_those_things/demo.py --input img.png --weights weights/v1/v1_step_150000.pt   # click on the image
    python segment_those_things/demo.py --input img.png --weights weights/v2/v2_step_150000.pt \
        --prompts 583,930 195,733 --save out.png                                              # no window

--weights is either a fine-tuning checkpoint (last.pt, best.pt, step_*.pt) or a full state dict.
A checkpoint says which model it is (size, rho, variant v1 or v2) and holds only the weights that
were trained: the others come from the STT checkpoint of the same size (--stt-weights; for STT-B it
is downloaded if not given). A full state dict is loaded into the v1 model of --model-size.

Without --weights the parameters are randomly initialized: the masks then mean nothing.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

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
STT_B_URL = "https://huggingface.co/facebook/segment_this_thing/resolve/main/stt-b-qbkbmb5qsb4q2.pth"
# Positional tables of STT's fixed 172-token pattern: no counterpart here.
STT_ONLY_KEYS = ("image_encoder.pos_enc", "mask_decoder.pos_enc")
# Name of each variant flag in the config of a training run -> argument of the builders.
VARIANT_FLAGS = {
    "shared_mlp_position": "decoder_shared_mlp_position",
    "prompt_as_token": "decoder_prompt_as_token",
    "per_prompt_decoding": "decoder_per_prompt_decoding",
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


def load_model(
    weights: Optional[str] = None,
    model_size: Optional[str] = None,
    rho: Optional[float] = None,
    stt_weights: Optional[str] = None,
) -> Tuple[torch.nn.Module, float]:
    """
    (model, rho) for `weights`: a fine-tuning checkpoint, a full state dict or None (random
    initialization). `model_size` and `rho` default to those of the checkpoint, else "l" and 0.1.
    """
    state = None if weights is None else torch.load(weights, map_location="cpu", weights_only=True)
    if state is None or "trainable" not in state:
        model = BUILDERS[model_size or "l"]()
        if state is not None:
            model.load_state_dict(state)
        return model, 0.1 if rho is None else rho

    config = state["config"]
    size = config["model"]
    if model_size not in (None, size):
        raise ValueError(f"The checkpoint is of a model of size {size!r}, not {model_size!r}")
    # Runs older than a flag do not have it in their config: it was off.
    model = BUILDERS[size](**{arg: config.get(name, False) for name, arg in VARIANT_FLAGS.items()})

    if stt_weights is not None:
        stt = torch.load(stt_weights, map_location="cpu", weights_only=True)
    elif size == "b":
        stt = torch.hub.load_state_dict_from_url(STT_B_URL, map_location="cpu", weights_only=True)
    else:
        raise ValueError(f"--stt-weights is needed for a checkpoint of size {size!r}")

    # The STT weights first, then the trained ones over them: together they must give every parameter.
    full = {k: v for k, v in stt.items() if k not in STT_ONLY_KEYS}
    full.update(state["trainable"])
    model.load_state_dict(full)
    return model, config["rho"] if rho is None else rho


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
    arg_parser.add_argument("--weights", help="fine-tuning checkpoint or full state dict; random init if omitted")
    arg_parser.add_argument("--stt-weights", help="STT .pth completing a fine-tuning checkpoint")
    arg_parser.add_argument("--model-size", choices=["b", "h", "l"],
                            help="default: that of the checkpoint, else l")
    arg_parser.add_argument("--rho", type=float,
                            help="foveal radius / longest side; default: that of the checkpoint, else 0.1")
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

    if not args.weights:
        print("No --weights: random initialization, the masks are meaningless.")
    model, rho = load_model(args.weights, args.model_size, args.rho, args.stt_weights)
    foveator = Foveator(rho=rho).to(device)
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
