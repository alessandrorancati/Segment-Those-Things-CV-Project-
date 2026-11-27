"""
Our fine-tuned model behind the same interface as the baselines (see baselines_wrapper.py):

    model = load_ours(run_dir)                    # folder of a run: config.json + last.pt
    masks = model.predict(image, points)          # one top-1 mask per point, native resolution

`predict`: every point is answered on its own (K = 1 prompt, one forward pass per point), which is the single point
protocol. `predict_joint`: all the points go in ONE pass (K prompts), the multi-prompt protocol. In both cases the mask
is the candidate with the highest predicted IoU, reconstructed from the foveated space with `Foveator.reconstruct` and
thresholded at logit 0 (probability 0.5), exactly what `training/code/evaluate.py` does.
The STT weights that the fine-tuning started from (the frozen modules are not in the checkpoint) are downloaded
from the web, like the baselines'.
"""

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
    """

    def __init__(self, predictor: SegmentThoseThingsPredictor, name: str, device, amp: bool = True,
                 short_side: Union[int, None] = None):
        self.predictor, self.name, self.device = predictor, name, torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.short_side = short_side

    def _to_training_scale(self, image: np.ndarray, points):
        """(image, points) at the training scale and the factor applied; the same objects and 1.0 if not needed."""
        height, width = image.shape[:2]
        if self.short_side is None or min(height, width) == self.short_side:
            return image, points, 1.0
        new_h = max(1, round(height * self.short_side / min(height, width)))
        new_w = max(1, round(width * self.short_side / min(height, width)))
        sy, sx = new_h / height, new_w / width
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float()
        resized = F.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False,
                                antialias=new_h < height)
        resized = resized[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
        moved = [(min(max((x + 0.5) * sx - 0.5, 0.0), new_w - 1.0), min(max((y + 0.5) * sy - 0.5, 0.0), new_h - 1.0))
                 for x, y in points]  # pixel-centre convention, kept inside the scaled image
        return resized, moved, (sy, sx)

    @staticmethod
    def _to_native(mask: np.ndarray, size) -> np.ndarray:
        """Bool mask at the scaled size -> bool mask at the native size (bilinear on the 0/1 values, threshold 0.5)."""
        if mask.shape == tuple(size):
            return mask
        tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
        return F.interpolate(tensor, size=tuple(size), mode="bilinear", align_corners=False)[0, 0].numpy() > 0.5

    @torch.no_grad()
    def predict(self, image: np.ndarray, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        native = image.shape[:2]
        image, points, _ = self._to_training_scale(image, points)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(self.device)  # uint8 (3, H, W)
        masks = []
        for x, y in points:
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                prediction = self.predictor.get_prediction(tensor, [(float(x), float(y))])
            best = int(prediction.iou_scores[0].float().argmax())
            logits = prediction.mask_logits[0, best][None].float()  # (1, N, T, T)
            foveation = prediction.foveation
            mask = prompt_masks(self.predictor.foveator, logits, foveation.leaves, foveation.metadata)[0]
            masks.append(self._to_native(mask.cpu().numpy(), native))
        return masks


    @torch.no_grad()
    def predict_joint(self, image: np.ndarray, points: Sequence[Sequence[float]]) -> List[np.ndarray]:
        """
        All the points at once: ONE pass of the model with K prompts, on the multi-foveal tokenization of the whole image
        (this is what the model was designed for). Returns one mask per point: for each prompt, the candidate with the
        highest predicted IoU.
        """
        native = image.shape[:2]
        image, points, _ = self._to_training_scale(image, points)
        selected, foveation = self.joint_logits(image, points)
        masks = prompt_masks(self.predictor.foveator, selected, foveation.leaves, foveation.metadata)
        return [self._to_native(m, native) for m in masks.cpu().numpy()]

    @torch.no_grad()
    def joint_logits(self, image: np.ndarray, points: Sequence[Sequence[float]]):
        """
        The pass of `predict_joint` without the reconstruction, on the image as it is (no rescaling): the foveated
        logits (K, N, T, T) of the candidate with the highest predicted IoU of every prompt, and the Foveator output
        (N tokens, leaves and metadata).
        """
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).to(self.device)  # uint8 (3, H, W)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            prediction = self.predictor.get_prediction(tensor, [(float(x), float(y)) for x, y in points])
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
    (downloaded unless `stt_weights` is a path to the .pth) and then the trainable weights of the checkpoint.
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
    trained = torch.load(os.path.join(run_dir, checkpoint), map_location="cpu", weights_only=False)
    load_trainable(model, trained["trainable"])
    predictor = SegmentThoseThingsPredictor(model.to(device).eval(), foveator)
    return OursWrapper(predictor, name or f"ours:{os.path.basename(os.path.normpath(run_dir))}", device,
                        short_side=short_side)
