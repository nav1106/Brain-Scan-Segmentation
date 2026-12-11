"""Evaluation metrics, per tissue (CSF, GM, WM), on full volumes.

    dice   Dice x 100 (Bian Eq. 14, Alansary Eq. 4). Higher is better.
    hd95   95th-percentile bidirectional Hausdorff distance in mm (Alansary Eq. 5, the
           MRBrainS13 "modified Hausdorff"). Distances between the two boundaries, taking
           the 95th percentile instead of the maximum so a few stray voxels don't dominate.
           Lower is better.
    avd    absolute volume difference in % of the true volume (Alansary). Lower is better.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import CLASS_NAMES

_STRUCT = ndimage.generate_binary_structure(3, 1)


def dice(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    p, g = pred == label, gt == label
    denom = p.sum() + g.sum()
    return float("nan") if denom == 0 else 200.0 * np.logical_and(p, g).sum() / denom


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=_STRUCT, border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray, label: int, spacing) -> float:
    p, g = pred == label, gt == label
    if not p.any() or not g.any():
        return float("nan")
    sp, sg = _surface(p), _surface(g)
    # distance (mm) from every voxel to the nearest boundary voxel of the other segmentation
    d_to_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    d_to_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return float(max(np.percentile(d_to_g[sp], 95), np.percentile(d_to_p[sg], 95)))


def avd(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    vg = (gt == label).sum()
    return float("nan") if vg == 0 else 100.0 * abs(int((pred == label).sum()) - int(vg)) / vg


def dice_all(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    return {f"dice_{name}": dice(pred, gt, lab) for lab, name in CLASS_NAMES.items()}


def all_metrics(pred: np.ndarray, gt: np.ndarray, spacing) -> dict[str, float]:
    out = dice_all(pred, gt)
    out.update({f"hd95_{n}": hd95(pred, gt, lab, spacing) for lab, n in CLASS_NAMES.items()})
    out.update({f"avd_{n}": avd(pred, gt, lab) for lab, n in CLASS_NAMES.items()})
    return out
