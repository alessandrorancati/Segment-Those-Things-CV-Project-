"""
The three analyses of how the multi-foveal tokenization behaves, on our two models only (sections 5-7 of the notebook):

1. `size_table`: mIoU of a segment prompted alone, by size of the segment;
2. `interference_table`: change of the IoU of the SAME segment when other prompts are given with it, by size of the
   segment and by number of prompts k (records of run_multiprompt.py: modes "alone" and "joint");
3. `pairs_table`: change of the IoU of an anchor segment A when ONE other prompt B is given with it, by distance between
   the two prompts, optionally split by the size of B (records of run_pairs.py).

One unit everywhere, relative to the image: the size of a segment is s = sqrt(area) / L and the distance between two
prompts is d / L, with L the longest side of the image. Neither depends on the model nor on rho.

Every mean comes with a 95% confidence interval from a bootstrap over IMAGES (the segments of one image are not
independent: they share the image and, in the joint passes, the tokenization), and with the number of segments and of
images behind it.
"""

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SIZE_EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, math.inf)  # sqrt(area) / longest side, fixed before looking at the results
SIZE_LABELS = ("< 0.02", "0.02-0.05", "0.05-0.1", "0.1-0.2", "> 0.2")
DISTANCE_EDGES = (0.0, 0.1, 0.2, 0.4, math.inf)  # d / longest side (the same as run_pairs.py)
DISTANCE_LABELS = ("< 0.1", "0.1-0.2", "0.2-0.4", "> 0.4")
PARTNER_SPLIT = 0.05  # partner B "small" if its size is below this, "large" otherwise

Stat = Tuple[float, float, float, int, int]  # mean, low, high, number of values, number of images


def band(value: float, edges: Sequence[float]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    raise ValueError(value)


def relative_size(record: dict) -> float:
    return math.sqrt(record["area"]) / max(record["height"], record["width"])


def cluster_bootstrap(values: Sequence[float], clusters: Sequence, n: int = 2000, seed: int = 0) -> Stat:
    """Mean of the values and its 95% interval, resampling whole clusters (images) with replacement."""
    by_cluster: Dict = defaultdict(list)
    for v, c in zip(values, clusters):
        by_cluster[c].append(v)
    groups = list(by_cluster.values())
    mean = float(np.mean(values))
    if len(groups) < 2:
        return mean, math.nan, math.nan, len(values), len(groups)
    sums = np.array([sum(g) for g in groups])
    counts = np.array([len(g) for g in groups])
    draws = np.random.default_rng(seed).integers(0, len(groups), (n, len(groups)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return mean, float(low), float(high), len(values), len(groups)


def _image(r: dict) -> tuple:
    return r["dataset"], r["image"]


def size_table(records: Iterable[dict], models: Sequence[str], datasets: Optional[Sequence[str]] = None,
               exclude_ambiguous: bool = False) -> Dict[str, Dict[int, Stat]]:
    """{model: {size band: Stat}} of the IoU of the segments prompted ALONE (mode "alone")."""
    out: Dict[str, Dict[int, Stat]] = {}
    for model in models:
        bands: Dict[int, Tuple[List[float], List[tuple]]] = defaultdict(lambda: ([], []))
        for r in records:
            if r["model"] != model or r.get("mode") != "alone" or (datasets and r["dataset"] not in datasets):
                continue
            if exclude_ambiguous and r["point_in_other"]:
                continue
            values, clusters = bands[band(relative_size(r), SIZE_EDGES)]
            values.append(r["iou"])
            clusters.append(_image(r))
        out[model] = {b: cluster_bootstrap(v, c) for b, (v, c) in sorted(bands.items())}
    return out


def interference_table(records: Iterable[dict], models: Sequence[str], datasets: Optional[Sequence[str]] = None,
                       exclude_ambiguous: bool = True) -> Dict[str, Dict[Tuple[int, int], dict]]:
    """
    {model: {(size band, k): {"delta": Stat, "alone": mean, "joint": mean}}}: for every segment prompted at k together
    with k - 1 others, delta = IoU(joint, k) - IoU(alone) of the SAME segment. With `exclude_ambiguous`, a segment is
    left out at k if its point lies inside one of the other k - 1 prompted segments.
    """
    records = list(records)
    out: Dict[str, Dict[Tuple[int, int], dict]] = {}
    for model in models:
        alone = {}
        for r in records:
            if r["model"] == model and r.get("mode") == "alone" and (not datasets or r["dataset"] in datasets):
                alone[(_image(r), r["segment"])] = r
        cells: Dict[Tuple[int, int], dict] = defaultdict(lambda: {"delta": [], "alone": [], "joint": [], "img": []})
        for r in records:
            if r["model"] != model or r.get("mode") != "joint" or (datasets and r["dataset"] not in datasets):
                continue
            reference = alone.get((_image(r), r["segment"]))
            if reference is None:
                continue
            if exclude_ambiguous and any(p < r["k"] for p in r.get("inside_of", [])):
                continue
            cell = cells[(band(relative_size(r), SIZE_EDGES), r["k"])]
            cell["delta"].append(r["iou"] - reference["iou"])
            cell["alone"].append(reference["iou"])
            cell["joint"].append(r["iou"])
            cell["img"].append(_image(r))
        out[model] = {
            key: {"delta": cluster_bootstrap(c["delta"], c["img"]), "alone": float(np.mean(c["alone"])),
                  "joint": float(np.mean(c["joint"]))}
            for key, c in sorted(cells.items())
        }
    return out


def pairs_table(records: Iterable[dict], models: Sequence[str], datasets: Optional[Sequence[str]] = None,
                exclude_ambiguous: bool = True, split_by_partner: bool = False) -> Dict[str, Dict[tuple, dict]]:
    """
    {model: {key: {"delta": Stat, "alone": mean, "pair": mean}}} with delta = IoU(A with B) - IoU(A alone) of the
    anchor A. key = (distance band,) or, with `split_by_partner`, (distance band, "small" | "large" partner B).
    """
    out: Dict[str, Dict[tuple, dict]] = {}
    for model in models:
        cells: Dict[tuple, dict] = defaultdict(lambda: {"delta": [], "alone": [], "pair": [], "img": []})
        for r in records:
            if r["model"] != model or (datasets and r["dataset"] not in datasets):
                continue
            if exclude_ambiguous and r["ambiguous"]:
                continue
            key = (band(r["distance_rel"], DISTANCE_EDGES),)
            if split_by_partner:
                key += ("small" if r["size_b"] < PARTNER_SPLIT else "large",)
            cell = cells[key]
            cell["delta"].append(r["iou_a_pair"] - r["iou_a_alone"])
            cell["alone"].append(r["iou_a_alone"])
            cell["pair"].append(r["iou_a_pair"])
            cell["img"].append(_image(r))
        out[model] = {
            key: {"delta": cluster_bootstrap(c["delta"], c["img"]), "alone": float(np.mean(c["alone"])),
                  "pair": float(np.mean(c["pair"]))}
            for key, c in sorted(cells.items())
        }
    return out


def format_stat(stat: Stat, digits: int = 3) -> str:
    """'mean [low, high] (n=segments)'; without an interval when the values come from a single image."""
    mean, low, high, n, _ = stat
    if math.isnan(low):
        return f"{mean:.{digits}f} (n={n})"
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}] (n={n})"
