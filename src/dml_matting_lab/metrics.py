"""Alpha quality metrics (in 0-255 units) measured against a reference mask."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def mae_255(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - ref)) * 255.0)


def excess_flicker_255(pred: np.ndarray, ref: np.ndarray) -> float:
    """Per-pixel positive excess of temporal alpha change over the reference.

    Computed per pixel rather than subtracting global means so a small region that
    flickers for one frame is not diluted away by motion elsewhere in the frame.
    """
    if pred.shape[0] < 2:
        return 0.0
    d_pred = np.abs(pred[1:] - pred[:-1])
    d_ref = np.abs(ref[1:] - ref[:-1])
    return float(np.mean(np.maximum(0.0, d_pred - d_ref)) * 255.0)


def foreground_iou(pred: np.ndarray, ref: np.ndarray, threshold: float = 0.5) -> float:
    p = pred >= threshold
    r = ref >= threshold
    union = np.logical_or(p, r).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, r).sum() / union)


def _boundary_band_2d(ref_bin: np.ndarray, band: int) -> np.ndarray:
    size = 2 * band + 1
    img = Image.fromarray((ref_bin * 255).astype(np.uint8))
    dil = np.asarray(img.filter(ImageFilter.MaxFilter(size))) > 127
    ero = np.asarray(img.filter(ImageFilter.MinFilter(size))) > 127
    return np.logical_xor(dil, ero)


def boundary_mae_255(pred: np.ndarray, ref: np.ndarray, band: int = 4) -> float:
    """Alpha error restricted to a band around reference silhouette edges (hair, thin limbs)."""
    vals = []
    for t in range(pred.shape[0]):
        b = _boundary_band_2d(ref[t] >= 0.5, band)
        if np.any(b):
            vals.append(np.abs(pred[t][b] - ref[t][b]))
    if not vals:
        return 0.0
    all_v = np.concatenate(vals)
    return float(np.mean(all_v) * 255.0)


def min_frame_foreground_recall(pred: np.ndarray, ref: np.ndarray, threshold: float = 0.5) -> float:
    """Worst single-frame recall of reference foreground pixels (catches limb/subject dropouts)."""
    recalls = []
    for t in range(pred.shape[0]):
        fg = ref[t] >= threshold
        if np.any(fg):
            recalls.append(float(np.mean(pred[t][fg] >= threshold)))
        else:
            recalls.append(1.0)
    return min(recalls) if recalls else 1.0
