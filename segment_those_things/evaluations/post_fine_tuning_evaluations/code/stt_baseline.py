"""
Helpers to run the original STT as a baseline with the same protocol used for our model. The vendored package
The official `segment_this_thing` code is used unmodified. What the official code does NOT do, and is done here:

1. `upsample_for_stt`: small images are enlarged before the crop, so that the 1280 x 1280 crop never needs padding
   on more than two sides (the protocol of the paper, section 4.2); the paper does not provide that code.
2. `stt_predict_mask`: STT returns logits in the foveated space (3 candidates x N tokens x 16 x 16). The one with the
   highest predicted IoU is reconstructed with `Foveator.generate_foveated_visualization` (every token is repeated
   over its receptive field, i.e. nearest-neighbour), pasted at the position of the crop (everything outside the crop
   is background: STT pays for the pixels it cannot see) and mapped back to the native pixels of the image.
3. `load_stt_b`: the weights are downloaded from HuggingFace the first time (and cached by torch), they are not part
   of the repository.

The ground truth always stays at the native resolution; the IoU is computed there.
"""

import sys
from pathlib import Path
from typing import NamedTuple, Optional, Tuple, Union

import numpy as np  # before torch: OMP error on some Anaconda setups
import torch
import torch.nn.functional as F

from eval_protocol import center_point, mask_iou

STT_B_URL = "https://huggingface.co/facebook/segment_this_thing/resolve/main/stt-b-qbkbmb5qsb4q2.pth"
OUTSIDE_LOGIT = -20.0  # logit given to the pixels STT cannot see (outside the crop): background


def _stt():
    """The `segment_this_thing` package: installed, or else a local copy in external/STT if one exists (not part of the repository)."""
    try:
        import segment_this_thing
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "external" / "STT"))
        import segment_this_thing
    return segment_this_thing


def load_stt_b(device: Union[str, torch.device] = "cpu", weights_path: Optional[str] = None):
    """
    STT-B predictor with the official foveation pattern (172 tokens, 1280 px). If `weights_path` is None the
    weights are downloaded (once, torch caches them in its hub folder).
    """
    stt = _stt()
    foveator = stt.Foveator(token_size=16, strides=[1, 2, 4, 6, 8], grid_sizes=[4, 4, 6, 8, 10]).to(device)
    model = stt.build_segment_this_thing_b(num_tokens=foveator.get_num_tokens(), token_size=16)
    if weights_path is None:
        state = torch.hub.load_state_dict_from_url(STT_B_URL, map_location="cpu", weights_only=True)
    else:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return stt.SegmentThisThingPredictor(model.to(device).eval(), foveator)


def upsample_for_stt(
    image: torch.Tensor, point: Tuple[int, int], crop_size: int = 1280
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float]]:
    """
    Enlarges (bilinear) an (H, W, 3) uint8 image so that both sides are at least `crop_size`: then a crop of that
    size, whatever its center, needs padding on at most two (adjacent) sides, as in training. Images that are
    already large enough are returned unchanged.

    Returns (image, point, (scale_x, scale_y)) with the point expressed in the new pixels.
    """
    height, width = image.shape[:2]
    factor = max(1.0, crop_size / min(height, width))
    if factor == 1.0:
        return image, point, (1.0, 1.0)
    new_h, new_w = round(height * factor), round(width * factor)
    resized = F.interpolate(
        image.permute(2, 0, 1)[None].float(), size=(new_h, new_w), mode="bilinear", align_corners=False
    )
    resized = resized[0].round().clamp(0, 255).byte().permute(1, 2, 0).contiguous()
    sx, sy = new_w / width, new_h / height
    new_point = (round((point[0] + 0.5) * sx - 0.5), round((point[1] + 0.5) * sy - 0.5))
    return resized, new_point, (sx, sy)


class STTPrediction(NamedTuple):
    mask: np.ndarray  # (H, W) bool, native resolution
    logits: torch.Tensor  # (H, W) float, native resolution
    predicted_iou: float  # of the chosen candidate
    scale: Tuple[float, float]  # (x, y) enlargement applied before the crop


@torch.no_grad()
def stt_predict_mask(predictor, image, point: Tuple[int, int], upsample: bool = True) -> STTPrediction:
    """
    Mask that STT would return on its own for `point` = (x, y) of the native image (H, W, 3, uint8, numpy or
    torch): the candidate with the highest predicted IoU, at the native resolution of the image.
    """
    image = image if torch.is_tensor(image) else torch.from_numpy(np.asarray(image))
    height, width = image.shape[:2]
    scale = (1.0, 1.0)
    if upsample:
        image, point, scale = upsample_for_stt(image, point, predictor.foveator.get_pattern_bounds_size())
    new_h, new_w = image.shape[:2]

    try:
        device = next(predictor.model.parameters()).device
    except (AttributeError, StopIteration):
        device = torch.device("cpu")
    masks, ious = predictor.get_prediction(image.to(device), torch.tensor(point, device=device))
    chosen = int(ious.argmax())

    # (S, S) logits of the pattern, S = 1280, centered on the point as the crop of get_prediction is
    pattern = predictor.foveator.generate_foveated_visualization(masks[chosen].float().unsqueeze(1).cpu())[0]
    size = pattern.shape[-1]
    lower_x, lower_y = int(point[0] - size / 2), int(point[1] - size / 2)  # same rule as utils.get_crop_bounds
    canvas = torch.full((new_h, new_w), OUTSIDE_LOGIT)
    x0, y0 = max(lower_x, 0), max(lower_y, 0)
    x1, y1 = min(lower_x + size, new_w), min(lower_y + size, new_h)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = pattern[y0 - lower_y : y1 - lower_y, x0 - lower_x : x1 - lower_x]
    if (new_h, new_w) != (height, width):
        canvas = F.interpolate(
            canvas[None, None], size=(height, width), mode="bilinear", align_corners=False, antialias=True
        )[0, 0]
    return STTPrediction((canvas > 0).numpy(), canvas, float(ious[chosen]), scale)


def stt_segment_iou(predictor, image, truth: np.ndarray, upsample: bool = True) -> float:
    """Single point valid mask evaluation of one segment: center point, top-1 mask, IoU at native resolution."""
    prediction = stt_predict_mask(predictor, image, center_point(truth), upsample=upsample)
    return mask_iou(prediction.mask, truth)
