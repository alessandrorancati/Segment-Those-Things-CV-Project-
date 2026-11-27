"""
Prompt point and score shared by all the evaluations and models, as in the zero-shot single point valid mask protocol:
the prompt is the point of the segment that is furthest from its boundary, the score is the IoU, at the native
resolution of the image, between the mask the model returns on its own (the top-1 candidate, never the oracle)
and the whole ground-truth segment.
"""

from typing import Tuple

import numpy as np  # before torch: OMP error on some Anaconda setups
from scipy.ndimage import distance_transform_edt


def center_point(mask: np.ndarray) -> Tuple[int, int]:
    """
    (x, y) of the pixel of the segment furthest from its boundary (maximum of the Euclidean distance transform).
    The mask is padded with one background pixel, so the border of the image counts as boundary (the RITM / SAM
    protocol). Ties are resolved with the first pixel in row-major order.

    The transform is computed on the bounding box of the segment, padded with one background pixel, not on the whole
    image: the result is the same (inside the segment the nearest background pixel is never further than the one
    on the ring around the box, which is background by construction, and the order of the pixels is preserved) and
    it is much faster on large images with small segments.
    """
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        raise ValueError("the mask is empty: it has no center point")
    cols = np.flatnonzero(mask.any(axis=0))
    top, left = int(rows[0]), int(cols[0])
    box = mask[top : int(rows[-1]) + 1, left : int(cols[-1]) + 1]
    distance = distance_transform_edt(np.pad(box, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return int(x) + left, int(y) + top


def mask_iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    """IoU of two boolean masks of the same shape (0.0 if both are empty)."""
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    union = np.logical_or(predicted, truth).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(predicted, truth).sum() / union)
