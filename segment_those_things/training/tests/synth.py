"""A small synthetic SA-1B shard (real tar, jpg + json + COCO RLE) for the data / training tests."""

import io
import json
import tarfile

import numpy as np
from PIL import Image

H, W = 96, 128


def mask_to_runs(mask):
    flat = mask.T.reshape(-1).astype(np.int8)  # column-major
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    return runs if flat[0] == 0 else [0] + runs


def runs_to_string(runs):
    out = []
    for i, x in enumerate(runs):
        if i > 2:
            x -= runs[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def rectangle(y0, y1, x0, x1):
    m = np.zeros((H, W), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def make_shard(path, num_images=3, seed=0, segments=6):
    """Writes the tar; returns {key: [masks]} (the last mask of every image is empty)."""
    rng = np.random.default_rng(seed)
    truth = {}
    with tarfile.open(path, "w") as tar:
        for n in range(num_images):
            key = f"sa_{n + 1}"
            photo = Image.fromarray((rng.random((H, W, 3)) * 255).astype(np.uint8))
            buffer = io.BytesIO()
            photo.save(buffer, "JPEG")
            masks = [
                rectangle(5 + 9 * j, 10 + 9 * j, 8 + 11 * j, 20 + 11 * j)
                for j in range(segments)
            ]
            masks.append(np.zeros((H, W), bool))
            truth[key] = masks
            annotations = [
                {
                    "segmentation": {"size": [H, W], "counts": runs_to_string(mask_to_runs(m))},
                    "area": int(m.sum()),
                }
                for m in masks
            ]
            doc = {"image": {"height": H, "width": W}, "annotations": annotations}
            for name, data in (
                (f"{key}.jpg", buffer.getvalue()),
                (f"{key}.json", json.dumps(doc).encode()),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return truth
