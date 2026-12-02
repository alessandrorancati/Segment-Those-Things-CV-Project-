"""
Loaders of the evaluation datasets (zero-shot single point valid mask evaluation). Every dataset becomes a list of
`Item`s: an image plus the binary masks of its segments, loaded lazily so that thousands of 4000-pixel images are never
in memory together. The data is NOT in the repository: evaluations/post_fine_tuning_evaluations/code/utilities/
download_datasets.py fetches it (or prints how to). Used by the evaluation runners (code/runners/) and utilities.

    items = load_dataset("ndd20", root)           # root = folder that holds one sub-folder per dataset
    items = subsample(items)                      # ~10k masks, as SAM does for the large datasets
    image, masks = items[0].load()                # (H, W, 3) uint8 RGB, list of (H, W) bool

What counts as a segment, dataset by dataset (the choice that decides which numbers we get):

- ndd20: every annotated dolphin (a polygon), above-water and below-water images together (4402 images).
- timberseg: every annotated log (COCO polygons). The `original` images (4032 x 3024) by default; `prescaled` is the
  1024 x 768 version the authors recommend for training.
- egohos: one mask per label id present in the image (left hand, right hand, and every interacting-object class), not
  per connected component. Only the frames of Ego4D and THU-READ of the train split, as SAM does. This reproduces the
  ratio of masks per image of SAM's Table 7 (about 3.4).
- zerowaste: every annotated object of ZeroWaste-f (COCO polygons, 4 material classes) of the train split, as SAM.

Datasets of the multi-prompt evaluation (images with many segments, see code/runners/run_multi_prompt.py):

- lvis: every LVIS v1 annotation of the 4809 validation images that come from COCO val2017 (polygons). LVIS is not
  exhaustive (an image only has masks for some categories), which does not matter: we choose the segments to prompt
  among the annotated ones.
- ndispark: every car of NDISPark (COCO polygons), train + validation splits (the test split has counts only).
- bbbc038: every nucleus of the 670 training images of BBBC038v1 (one binary PNG per nucleus).
"""

import io
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

# SAM subsamples the datasets that have more than 15k masks, picking random images until about 10k masks are reached.
SUBSAMPLE_THRESHOLD = 15_000
SUBSAMPLE_TARGET = 10_000


@dataclass
class Item:
    name: str
    n_masks: int  # number of segments, known without loading the image
    load: Callable[[], Tuple[np.ndarray, List[np.ndarray]]]  # -> image (H, W, 3) uint8, masks [(H, W) bool]


def polygon_mask(height: int, width: int, polygons: Sequence[Sequence[float]]) -> np.ndarray:
    """Union of filled polygons, each one a flat [x0, y0, x1, y1, ...] list in pixels."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        if len(polygon) >= 6:  # at least three vertices
            draw.polygon([float(v) for v in polygon], fill=1)
    return np.asarray(canvas, dtype=bool)


def _rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def ndd20_items(root: str) -> List[Item]:
    """root/ndd20/data/{ABOVE,BELOW}/*.jpg with ABOVE_LABELS.json and BELOW_LABELS.json (VIA format)."""
    base = os.path.join(root, "ndd20", "data")
    items = []
    for part in ("ABOVE", "BELOW"):
        with open(os.path.join(base, f"{part}_LABELS.json"), encoding="utf8") as f:
            annotations = json.load(f)
        for entry in annotations.values():
            regions = entry["regions"]
            regions = list(regions.values()) if isinstance(regions, dict) else regions
            polygons = [
                [c for xy in zip(r["shape_attributes"]["all_points_x"], r["shape_attributes"]["all_points_y"]) for c in xy]
                for r in regions
            ]
            path = os.path.join(base, part, entry["filename"])

            def load(path=path, polygons=polygons):
                image = _rgb(path)
                h, w = image.shape[:2]
                masks = [polygon_mask(h, w, [p]) for p in polygons]
                return image, [m for m in masks if m.any()]

            items.append(Item(f"{part}/{entry['filename']}", len(polygons), load))
    return items


def timberseg_items(root: str, version: str = "original") -> List[Item]:
    """root/timberseg/data/y5npsm3gkj-2/{original,prescaled}/ with images/ and coco_annotation.json."""
    base = os.path.join(root, "timberseg", "data", "y5npsm3gkj-2", version)
    with open(os.path.join(base, "coco_annotation.json"), encoding="utf8") as f:
        coco = json.load(f)
    by_image = {}
    for annotation in coco["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation["segmentation"])
    items = []
    for info in coco["images"]:
        segmentations = by_image.get(info["id"], [])

        def load(info=info, segmentations=segmentations):
            image = _rgb(os.path.join(base, info["file_name"]))
            h, w = image.shape[:2]
            assert (h, w) == (info["height"], info["width"]), "image and annotation sizes differ"
            masks = [polygon_mask(h, w, polygons) for polygons in segmentations]
            return image, [m for m in masks if m.any()]

        items.append(Item(info["file_name"], len(segmentations), load))
    return items


def zerowaste_items(root: str, split: str = "train") -> List[Item]:
    """root/zerowaste/data/splits_final_deblurred/<split>/{data,labels.json}; COCO with ids stored as strings."""
    base = os.path.join(root, "zerowaste", "data", "splits_final_deblurred", split)
    with open(os.path.join(base, "labels.json"), encoding="utf8") as f:
        coco = json.load(f)
    by_image = {}
    for annotation in coco["annotations"]:
        by_image.setdefault(int(annotation["image_id"]), []).append(annotation["segmentation"])
    items = []
    for info in coco["images"]:
        segmentations = by_image.get(int(info["id"]), [])

        def load(info=info, segmentations=segmentations):
            image = _rgb(os.path.join(base, "data", info["file_name"]))
            h, w = image.shape[:2]
            assert (h, w) == (info["height"], info["width"]), "image and annotation sizes differ"
            masks = [polygon_mask(h, w, polygons) for polygons in segmentations]
            return image, [m for m in masks if m.any()]

        items.append(Item(info["file_name"], len(segmentations), load))
    return items


def egohos_items(root: str, split: str = "train", sources: Sequence[str] = ("ego4d", "thu")) -> List[Item]:
    """
    root/egohos/data/data/<split>/{image,label}. The label PNG holds ids 1-8 (hands and interacting objects, by order
    and by hand); a segment is the set of pixels of one id. `sources` are the prefixes of the file names (ego4d, epic,
    thu, escape; youtube in test_outdomain): SAM keeps Ego4D and THU-READ.
    """
    base = os.path.join(root, "egohos", "data", "data", split)
    # The number of masks of an image needs the label PNG; reading thousands of them is slow (minutes on a cluster's
    # network disk), so the counts are kept in a small file next to the labels, written the first time.
    cache_path = os.path.join(base, "mask_counts.json")
    counts = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf8") as f:
            counts = json.load(f)
    changed = False
    items = []
    for name in sorted(os.listdir(os.path.join(base, "label"))):
        if name.split("_")[0] not in sources:
            continue
        label_path = os.path.join(base, "label", name)
        if name not in counts:
            counts[name] = len(np.unique(np.asarray(Image.open(label_path)))) - 1  # minus the background
            changed = True
        n_masks = counts[name]

        def load(name=name, label_path=label_path):
            label = np.asarray(Image.open(label_path))
            image = _rgb(os.path.join(base, "image", name.rsplit(".", 1)[0] + ".jpg"))
            assert image.shape[:2] == label.shape, "image and label sizes differ"
            return image, [label == v for v in np.unique(label) if v != 0]

        items.append(Item(name, n_masks, load))
    if changed:
        try:
            with open(cache_path, "w", encoding="utf8", newline="\n") as f:
                json.dump(counts, f)
        except OSError:  # read-only folder: the counts are just recomputed next time
            pass
    return items


def lvis_items(root: str) -> List[Item]:
    """root/lvis/data/lvis_v1_val.json and root/lvis/data/val2017/*.jpg (the COCO val2017 images)."""
    base = os.path.join(root, "lvis", "data")
    with open(os.path.join(base, "lvis_v1_val.json"), encoding="utf8") as f:
        lvis = json.load(f)
    by_image = {}
    for annotation in lvis["annotations"]:
        by_image.setdefault(int(annotation["image_id"]), []).append(annotation["segmentation"])
    items = []
    for info in lvis["images"]:
        if "/val2017/" not in info["coco_url"]:  # the other 15000 images are COCO train2017 ones, not downloaded
            continue
        segmentations = by_image.get(int(info["id"]), [])
        path = os.path.join(base, "val2017", info["coco_url"].rsplit("/", 1)[-1])

        def load(info=info, segmentations=segmentations, path=path):
            image = _rgb(path)
            h, w = image.shape[:2]
            assert (h, w) == (info["height"], info["width"]), "image and annotation sizes differ"
            masks = [polygon_mask(h, w, polygons) for polygons in segmentations]
            return image, [m for m in masks if m.any()]

        items.append(Item(os.path.basename(path), len(segmentations), load))
    return items


def ndispark_items(root: str, split: str = "trainval") -> List[Item]:
    """root/ndispark/data/{train,validation}/{imgs/, *_coco_annotations.json}; split: train, validation or trainval."""
    splits = {"train": ["train"], "validation": ["validation"], "trainval": ["train", "validation"]}[split]
    items = []
    for part in splits:
        folder = os.path.join(root, "ndispark", "data", part)
        annotations = os.path.join(folder, ("val" if part == "validation" else part) + "_coco_annotations.json")
        with open(annotations, encoding="utf8") as f:
            coco = json.load(f)
        by_image = {}
        for annotation in coco["annotations"]:
            by_image.setdefault(int(annotation["image_id"]), []).append(annotation["segmentation"])
        for info in coco["images"]:
            segmentations = by_image.get(int(info["id"]), [])

            def load(info=info, segmentations=segmentations, folder=folder):
                image = _rgb(os.path.join(folder, "imgs", info["file_name"]))
                h, w = image.shape[:2]
                assert (h, w) == (info["height"], info["width"]), "image and annotation sizes differ"
                masks = [polygon_mask(h, w, polygons) for polygons in segmentations]
                return image, [m for m in masks if m.any()]

            items.append(Item(f"{part}/{info['file_name']}", len(segmentations), load))
    return items


def bbbc038_items(root: str) -> List[Item]:
    """root/bbbc038/data/<id>/{images/<id>.png, masks/*.png}: stage 1 training images, one PNG per nucleus."""
    base = os.path.join(root, "bbbc038", "data")
    items = []
    for image_id in sorted(os.listdir(base)):
        folder = os.path.join(base, image_id)
        if not os.path.isdir(os.path.join(folder, "masks")):
            continue
        mask_files = sorted(os.listdir(os.path.join(folder, "masks")))

        def load(image_id=image_id, folder=folder, mask_files=mask_files):
            image = _rgb(os.path.join(folder, "images", image_id + ".png"))
            masks = [np.asarray(Image.open(os.path.join(folder, "masks", m))) > 0 for m in mask_files]
            assert all(m.shape == image.shape[:2] for m in masks), "image and mask sizes differ"
            return image, [m for m in masks if m.any()]

        items.append(Item(image_id, len(mask_files), load))
    return items


def subsample(
    items: List[Item], target: int = SUBSAMPLE_TARGET, threshold: int = SUBSAMPLE_THRESHOLD, seed: int = 0
) -> List[Item]:
    """
    The protocol of SAM for the large datasets: if there are more than `threshold` masks, images are drawn at random
    (fixed seed) until `target` masks are reached; otherwise everything is kept. SAM's own samples are not published.
    """
    if sum(item.n_masks for item in items) <= threshold:
        return items
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for index in order:
        if total >= target:
            break
        chosen.append(items[index])
        total += items[index].n_masks
    return chosen


def sa1b_items(tar_path: str, min_masks: int = 1) -> List[Item]:
    """
    The images of one SA-1B shard (an UNCOMPRESSED tar, see training/code/sa1b.py) with at least `min_masks`
    non-empty annotations, read directly from the tar. Unlike the other datasets, `load` returns the masks as COCO run
    lengths, not as arrays: an image has hundreds of masks of a few megapixels each, which are decoded on the GPU only
    when needed (training.code.sa1b.runs_to_masks).

        image, runs = items[0].load()        # (H, W, 3) uint8 RGB, list of int64 run-length arrays

    Not in LOADERS: it takes the path of a tar, not the folder of the evaluation datasets.
    """
    root = str(Path(__file__).resolve().parents[2])  # the repository root (src/stt_tools/ is two levels down), for training
    if root not in sys.path:
        sys.path.insert(0, root)
    from training.code.sa1b import decode_rle_counts, index_tar

    def read(span) -> bytes:
        with open(tar_path, "rb") as f:
            f.seek(span[0])
            return f.read(span[1])

    def annotations_of(record) -> list:
        return [a for a in json.loads(read(record["json"]))["annotations"] if a.get("area", 0) > 0]

    items = []
    for record in index_tar(tar_path):
        n_masks = len(annotations_of(record))
        if n_masks < min_masks:
            continue

        def load(record=record):
            image = np.asarray(Image.open(io.BytesIO(read(record["jpg"]))).convert("RGB"))
            annotations = annotations_of(record)
            for a in annotations:
                assert tuple(a["segmentation"]["size"]) == image.shape[:2], "image and mask sizes differ"
            return image, [decode_rle_counts(a["segmentation"]["counts"]) for a in annotations]

        items.append(Item(record["key"], n_masks, load))
    return items


LOADERS = {
    "ndd20": ndd20_items, "timberseg": timberseg_items, "egohos": egohos_items, "zerowaste": zerowaste_items,
    "lvis": lvis_items, "ndispark": ndispark_items, "bbbc038": bbbc038_items,
}


def load_dataset(name: str, root: str, **kwargs) -> List[Item]:
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}: {sorted(LOADERS)}")
    return LOADERS[name](root, **kwargs)
