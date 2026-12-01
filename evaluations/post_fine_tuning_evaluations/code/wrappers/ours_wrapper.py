"""
Our fine-tuned model behind the same interface as the baselines (see baselines_wrapper.py):

    model = load_ours(run_dir)                    # folder of a run: config.json + last.pt
    masks = model.predict(image, points)          # one top-1 mask per point, native resolution

`predict`: every point is answered on its own (K = 1 prompt, one forward pass per point), which is the single point
protocol. `predict_joint`: all the points go in ONE pass (K prompts), the multi-prompt protocol. In both cases the mask
is the candidate with the highest predicted IoU, reconstructed from the foveated space with `Foveator.reconstruct` and
thresholded at logit 0 (probability 0.5), exactly what `training/code/evaluate.py` does.

Several calls on the same image share the work that does not depend on the points (rescaling, conversion, padding,
pooling pyramid) through a session, with the same results:

    session = model.session(image)
    alone, together = session.predict(points), session.predict_joint(points)

The STT weights that the fine-tuning started from (the frozen modules are not in the checkpoint) are downloaded
from the web, like the baselines'.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import List, Sequence, Union

import numpy as np  # before torch: OMP error on some Anaconda setups
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # the repository root, for segment_those_things and training

from segment_those_things.adaptive_multi_foveation import Foveator  # noqa: E402
from segment_those_things.predictor import SegmentThoseThingsPredictor  # noqa: E402
from training.code.evaluate import prompt_masks  # noqa: E402
from training.code.stt_weights import load_stt_weights  # noqa: E402
from training.code.train import MODELS, load_trainable  # noqa: E402
from wrappers.stt_baseline_wrapper import STT_B_URL  # noqa: E402


class OursWrapper:
    """
    `short_side`: if given, every image is brought to that length of its SHORT side before the model sees it (bilinear,
    with antialiasing when it is reduced), the points are moved with it and the masks are brought back to the native
    size of the image, where the IoU is computed. This is the scale the model was fine-tuned on (the SA-1B images have
    the short side at 1500 px). None (default): the image enters at its native resolution, as in the first evaluation.
    `weights`: what identifies the trained weights (load_ours: the start of the sha256 of the checkpoint file); the
    runners store it in every record, next to the alias.
    """

    def __init__(self, predictor: SegmentThoseThingsPredictor, name: str, device, amp: bool = True,
                 short_side: Union[int, None] = None, weights: Union[str, None] = None):
        self.predictor, self.name, self.device = predictor, name, torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.short_side = short_side
        self.weights = weights

    def _rescale(self, image: np.ndarray):
        """(image at the training scale, factors (sy, sx) applied); the same object and None if not needed."""
        height, width = image.shape[:2]
        if self.short_side is None or min(height, width) == self.short_side:
            return image, None
        new_h = max(1, round(height * self.short_side / min(height, width)))
        new_w = max(1, round(width * self.short_side / min(height, width)))
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float()
        resized = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False,
                                antialias=new_h < height)
        resized = resized[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
        return resized, (new_h / height, new_w / width)

    @staticmethod
    def _move(points, factors, size):
        """Points of the native image -> points of the image rescaled by `factors` (sy, sx) to `size` (h, w), with the
        pixel-centre convention and kept inside it; the same points if the image was not rescaled."""
        if factors is None:
            return points
        (sy, sx), (new_h, new_w) = factors, size
        return [(min(max((x + 0.5) * sx - 0.5, 0.0), new_w - 1.0), min(max((y + 0.5) * sy - 0.5, 0.0), new_h - 1.0))
                for x, y in points]

    @staticmethod
    def _to_native(mask: np.ndarray, size) -> np.ndarray:
        """Bool mask at the scaled size -> bool mask at the native size (bilinear on the 0/1 values, threshold 0.5)."""
        if mask.shape == tuple(size):
            return mask
        tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
        return F.interpolate(tensor, size=tuple(size), mode="bilinear", align_corners=False)[0, 0].numpy() > 0.5

    def session(self, image: np.ndarray, rescale: bool = True) -> "ImageSession":
        """The ImageSession of one image, for several calls on it (see ImageSession)."""
        return ImageSession(self, image, rescale)

    @torch.no_grad()
    def predict(self, image: np.ndarray, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        return self.session(image).predict(points)

    @torch.no_grad()
    def predict_joint(self, image: np.ndarray, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """
        All the points at once: ONE pass of the model with K prompts, on the multi-foveal tokenization of the whole image
        (this is what the model was designed for). Returns one mask per point: for each prompt, the candidate with the
        highest predicted IoU.
        """
        return self.session(image).predict_joint(points)

    @torch.no_grad()
    def joint_logits(self, image: np.ndarray, points: Sequence[Sequence[float]]):
        """
        The pass of `predict_joint` without the reconstruction, on the image as it is (no rescaling): the foveated
        logits (K, N, T, T) of the candidate with the highest predicted IoU of every prompt, and the Foveator output
        (N tokens, leaves and metadata).
        """
        return self.session(image, rescale=False).joint_logits(points)


class ImageSession:
    """
    One image for several calls of the same model. The work that does not depend on the points is done ONCE, when the
    session is made: the image is brought to the training scale (`short_side`), moved to the device, converted to
    float, padded and pooled (`Foveator.prepare_image`). Every call then gives exactly what the wrapper's method of the
    same name gives for that image: the quadtree, the tokens and the model pass depend on the points and are computed
    at every call. Points are in pixels of the native image; masks are returned at the native size.

        session = model.session(image)
        alone = session.predict(points)            # one pass per point
        together = session.predict_joint(points)   # one pass for all of them
    """

    def __init__(self, wrapper: OursWrapper, image: np.ndarray, rescale: bool = True):
        self.wrapper = wrapper
        self.native = image.shape[:2]
        scaled, self.factors = wrapper._rescale(image) if rescale else (image, None)
        self.size = scaled.shape[:2]
        tensor = torch.from_numpy(np.ascontiguousarray(scaled)).permute(2, 0, 1).to(wrapper.device)  # uint8 (3, H, W)
        with torch.no_grad(), torch.autocast(wrapper.device.type, dtype=torch.bfloat16, enabled=wrapper.amp):
            self.prepared = wrapper.predictor.foveator.prepare_image(tensor)

    def _points(self, points):
        return [(float(x), float(y)) for x, y in self.wrapper._move(points, self.factors, self.size)]

    @torch.no_grad()
    def predict(self, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """One top-1 mask per point, every point answered on its own (K = 1 prompt, one pass per point)."""
        wrapper = self.wrapper
        masks = []
        for point in self._points(points):
            with torch.autocast(wrapper.device.type, dtype=torch.bfloat16, enabled=wrapper.amp):
                prediction = wrapper.predictor.get_prediction(self.prepared, [point])
            best = int(prediction.iou_scores[0].float().argmax())
            logits = prediction.mask_logits[0, best][None].float()  # (1, N, T, T)
            foveation = prediction.foveation
            mask = prompt_masks(wrapper.predictor.foveator, logits, foveation.leaves, foveation.metadata)[0]
            masks.append(wrapper._to_native(mask.cpu().numpy(), self.native))
        return masks

    @torch.no_grad()
    def predict_joint(self, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """All the points in one pass (see OursWrapper.predict_joint)."""
        selected, foveation = self.joint_logits(points)
        masks = prompt_masks(self.wrapper.predictor.foveator, selected, foveation.leaves, foveation.metadata)
        return [self.wrapper._to_native(m, self.native) for m in masks.cpu().numpy()]

    @torch.no_grad()
    def joint_logits(self, points: Sequence[Sequence[float]]):
        """The pass of `predict_joint` without the reconstruction, at the scale of the session: (K, N, T, T) logits of
        the chosen candidate of every prompt, and the Foveator output."""
        wrapper = self.wrapper
        with torch.autocast(wrapper.device.type, dtype=torch.bfloat16, enabled=wrapper.amp):
            prediction = wrapper.predictor.get_prediction(self.prepared, self._points(points))
        k = len(points)
        best = prediction.iou_scores.float().argmax(dim=-1)  # (K,)
        logits = prediction.mask_logits  # (K, M, N, T, T)
        index = best.view(k, 1, 1, 1, 1).expand(k, 1, *logits.shape[2:])
        selected = logits.gather(1, index).squeeze(1).float()  # (K, N, T, T)
        return selected, prediction.foveation


def load_ours(
    run_dir: str,
    checkpoint: str = "last.pt",
    device: Union[str, torch.device] = "cuda",
    stt_weights: Union[str, None] = None,
    name: str = "",
    short_side: Union[int, None] = None,
) -> OursWrapper:
    """
    Rebuilds the model of a run from its config.json (model size, variant flags, rho), loads the STT weights
    (downloaded unless `stt_weights` is a path to the .pth) and then the trainable weights of the checkpoint. The
    wrapper's `weights` is the start of the sha256 of the checkpoint file: the trained part, the only one that changes
    between runs (the frozen modules are always those of the published STT-B).
    """
    with open(os.path.join(run_dir, "config.json"), encoding="utf8") as f:
        cfg = json.load(f)
    device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    foveator = Foveator(rho=cfg["rho"])
    model = MODELS[cfg["model"]](
        decoder_prompt_as_token=cfg.get("prompt_as_token", False),
        decoder_per_prompt_decoding=cfg.get("per_prompt_decoding", False),
        decoder_shared_mlp_position=cfg.get("shared_mlp_position", False),
    )
    if stt_weights is None:
        state = torch.hub.load_state_dict_from_url(STT_B_URL, map_location="cpu", weights_only=True)
    else:
        state = torch.load(stt_weights, map_location="cpu", weights_only=True)
    load_stt_weights(model, state)
    path = os.path.join(run_dir, checkpoint)
    with open(path, "rb") as f:
        weights = hashlib.file_digest(f, "sha256").hexdigest()[:16]
    trained = torch.load(path, map_location="cpu", weights_only=False)
    load_trainable(model, trained["trainable"])
    predictor = SegmentThoseThingsPredictor(model.to(device).eval(), foveator)
    return OursWrapper(predictor, name or f"ours:{os.path.basename(os.path.normpath(run_dir))}", device,
                       short_side=short_side, weights=weights)
