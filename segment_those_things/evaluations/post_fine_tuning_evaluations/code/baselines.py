"""
The baselines (STT, SAM, MobileSAM, EfficientSAM) behind ONE interface, so that the evaluation loop does not care
which model it is running:

    baseline.predict(image, points) -> list of (H, W) bool masks, one per point

`image` is (H, W, 3) uint8 RGB, `points` are (x, y) pixels of the native image. Every point is answered on its own,
with the mask the model would return by itself (top-1 by predicted IoU, never the oracle), at native resolution.
With K points this is what the baselines do on K objects: the image is encoded once (SAM family, EfficientSAM) or
K times (STT, whose crop depends on the point).

Nothing of the baselines lives in this repository. The code is installed from the official repositories (see
requirements_evaluation.txt, pinned to a commit) and the weights are downloaded on first use into torch's hub cache.
Pre- and post-processing is NOT done here for the SAM family and EfficientSAM: it is part of their own pipeline
(resize to 1024, point rescaling, upsampling of the 256 x 256 masks to the native size); for STT it is in
stt_baseline.py, because the official code does not provide it.
"""

import sys
import zipfile
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np  # before torch: OMP error on some Anaconda setups
import torch
import torch.nn.functional as F

from stt_baseline import load_stt_b, stt_predict_mask

Point = Tuple[float, float]

# Weights. The GitHub ones are pinned to the same commit as requirements_evaluation.txt.
SAM_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
_MOBILE_SHA = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"
MOBILE_SAM_URL = f"https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/{_MOBILE_SHA}/weights/mobile_sam.pt"
_EFFICIENT_SHA = "d525f622e6f640acf5a0fc37c7ca1f243da5bde0"
_EFFICIENT_URL = f"https://raw.githubusercontent.com/yformer/EfficientSAM/{_EFFICIENT_SHA}/weights/"
EFFICIENT_SAM_URLS = {"ti": _EFFICIENT_URL + "efficient_sam_vitt.pt", "s": _EFFICIENT_URL + "efficient_sam_vits.pt.zip"}
# (patch embedding dim, heads) of the two encoders, the values of build_efficient_sam_vitt / _vits
EFFICIENT_SAM_SHAPES = {"ti": (192, 3), "s": (384, 6)}


def _download(url: str, filename: str = "") -> Path:
    """Downloads `url` once into torch's hub cache (<hub dir>/checkpoints) and returns the path."""
    folder = Path(torch.hub.get_dir()) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (filename or url.rsplit("/", 1)[-1])
    if not destination.exists():
        torch.hub.download_url_to_file(url, str(destination), progress=True)
    return destination


def _import(module: str, local_folder: str):
    """The installed package, or else a local copy in external/<local_folder> if one exists (not part of the repository)."""
    try:
        return __import__(module)
    except ImportError:
        local = Path(__file__).resolve().parents[4] / "external" / local_folder
        if not local.exists():
            raise ImportError(
                f"`{module}` is not installed: pip install -r requirements_evaluation.txt "
                "(see the top of that file)"
            ) from None
        sys.path.insert(0, str(local))
        return __import__(module)


class SamFamilyBaseline:
    """SAM and MobileSAM: both expose `SamPredictor` (set_image once, predict for every point)."""

    def __init__(self, predictor, name: str):
        self.predictor, self.name = predictor, name

    @torch.no_grad()
    def predict(self, image: np.ndarray, points: Sequence[Point]) -> List[np.ndarray]:
        self.predictor.set_image(np.ascontiguousarray(image))  # resize, normalization and padding are internal
        masks = []
        for x, y in points:
            candidates, scores, _ = self.predictor.predict(
                point_coords=np.array([[x, y]], dtype=np.float32),
                point_labels=np.array([1]),
                multimask_output=True,
            )  # candidates (3, H, W) bool, already at the native size
            masks.append(candidates[int(np.argmax(scores))])
        return masks


class EfficientSamBaseline:
    """EfficientSAM: image encoded once, the points are decoded as independent queries (one mask each)."""

    def __init__(self, model, name: str, device, chunk: int = 16):
        self.model, self.name, self.device, self.chunk = model, name, device, chunk

    @torch.no_grad()
    def predict(self, image: np.ndarray, points: Sequence[Point]) -> List[np.ndarray]:
        height, width = image.shape[:2]
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().div(255).to(self.device)
        embeddings = self.model.get_image_embeddings(tensor)  # the model resizes to 1024 and normalizes itself
        xy = torch.tensor(points, dtype=torch.float32, device=self.device).view(1, -1, 1, 2)
        masks = []
        for start in range(0, xy.shape[1], self.chunk):
            chunk = xy[:, start : start + self.chunk]
            logits, ious = self.model.predict_masks(
                embeddings, chunk, torch.ones(chunk.shape[:3], device=self.device), True, height, width
            )  # low-res (1, Q, 3, 256, 256) logits and (1, Q, 3) predicted IoU
            best = ious[0].argmax(dim=-1)
            low = logits[0][torch.arange(len(best)), best]  # (Q, 256, 256)
            # the model's own upsampling to the native size (bicubic), applied only to the chosen candidate
            full = F.interpolate(low[:, None], (height, width), mode="bicubic")[:, 0]
            masks += list((full >= 0).cpu().numpy())
        return masks


class SttBaseline:
    """STT-B: one crop, one foveation and one forward pass for every point."""

    name = "STT-B"

    def __init__(self, predictor, upsample: bool = True):
        self.predictor, self.upsample = predictor, upsample

    def predict(self, image: np.ndarray, points: Sequence[Point]) -> List[np.ndarray]:
        return [
            stt_predict_mask(self.predictor, image, (round(x), round(y)), self.upsample).mask for x, y in points
        ]


def load_baseline(name: str, device: Union[str, torch.device] = "cuda"):
    """
    name: 'stt-b', 'sam-b', 'mobile-sam', 'efficient-sam-ti' or 'efficient-sam-s'. The code must be installed
    (requirements_evaluation.txt); the weights are downloaded on the first call.
    """
    device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    if name == "stt-b":
        return SttBaseline(load_stt_b(device))
    if name == "sam-b":
        registry = _import("segment_anything", "SAM").sam_model_registry
        model = registry["vit_b"](checkpoint=str(_download(SAM_B_URL)))
        return SamFamilyBaseline(_import("segment_anything", "SAM").SamPredictor(model.to(device).eval()), "SAM-B")
    if name == "mobile-sam":
        mobile = _import("mobile_sam", "MobileSAM")
        model = mobile.sam_model_registry["vit_t"](checkpoint=str(_download(MOBILE_SAM_URL)))
        return SamFamilyBaseline(mobile.SamPredictor(model.to(device).eval()), "MobileSAM")
    if name in ("efficient-sam-ti", "efficient-sam-s"):
        variant = name.rsplit("-", 1)[1]
        # build_efficient_sam_vitt/vits look for the checkpoint in a relative `weights/` folder, which a pip install
        # does not have: the model is built without checkpoint and the weights are loaded here.
        from efficient_sam.efficient_sam import build_efficient_sam

        embed_dim, heads = EFFICIENT_SAM_SHAPES[variant]
        model = build_efficient_sam(encoder_patch_embed_dim=embed_dim, encoder_num_heads=heads, checkpoint=None)
        path = _download(EFFICIENT_SAM_URLS[variant])
        if path.suffix == ".zip":  # the checkpoint of the S variant is stored zipped in the repository
            with zipfile.ZipFile(path) as archive:
                member = next(n for n in archive.namelist() if n.endswith("efficient_sam_vits.pt"))
                target = path.with_name("efficient_sam_vits.pt")
                if not target.exists():
                    target.write_bytes(archive.read(member))
            path = target
        model.load_state_dict(torch.load(path, map_location="cpu")["model"])
        return EfficientSamBaseline(model.to(device).eval(), f"EfficientSAM-{variant.capitalize()}", device)
    raise ValueError(f"unknown baseline {name!r}")


BASELINES = ("stt-b", "sam-b", "mobile-sam", "efficient-sam-ti", "efficient-sam-s")


def prefetch_weights() -> None:
    """
    Downloads every weight file into torch's hub cache now, so that later runs find them there. Meant for the login
    node of a cluster (compute nodes often have no internet):  python baselines.py
    """
    from stt_baseline import STT_B_URL

    for url in (SAM_B_URL, MOBILE_SAM_URL, *EFFICIENT_SAM_URLS.values()):
        print(f"{url.rsplit('/', 1)[-1]}: {_download(url)}", flush=True)
    torch.hub.load_state_dict_from_url(STT_B_URL, map_location="cpu", weights_only=True, progress=True)
    print("STT-B weights ready", flush=True)


if __name__ == "__main__":
    prefetch_weights()
