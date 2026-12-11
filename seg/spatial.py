"""Neighbourhood operations on the 3D 26-neighbour grid."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def neighbour_kernel(spacing: tuple) -> np.ndarray:
    """3x3x3 kernel over the 26 neighbours, weighted by 1 / physical distance.

    The centre voxel has weight 0. Weights are normalised to sum to 1, so a
    neighbour average of a probability map stays in [0, 1]. The distance
    uses the voxel spacing, so the 3 mm slice direction counts less
    (Bian 2022, Eq. 7: "Euler distance ... weighted by voxel spacing").
    """
    sp = np.asarray(spacing, dtype=float)
    k = np.zeros((3, 3, 3))
    for idx in np.ndindex(3, 3, 3):
        d = np.linalg.norm((np.asarray(idx) - 1) * sp)
        k[idx] = 0.0 if d == 0 else 1.0 / d
    return k / k.sum()


def scatter(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(N, K) per-voxel values -> (K, *mask.shape) volumes, zero outside mask."""
    out = np.zeros((values.shape[1],) + mask.shape)
    out[:, mask] = values.T
    return out


def neighbour_mean(values: np.ndarray, mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Distance-weighted average over the 26 neighbours, for each class.

    values: (N, K) per-voxel class values for the voxels inside `mask`.
    Neighbours outside the mask contribute 0.
    Returns (N, K).
    """
    vols = scatter(values, mask)
    out = np.empty_like(values)
    for k in range(values.shape[1]):
        out[:, k] = ndimage.correlate(vols[k], kernel, mode="constant", cval=0.0)[mask]
    return out


def local_label_entropy(hard_labels: np.ndarray, mask: np.ndarray, n_classes: int) -> np.ndarray:
    """Shannon entropy of the label mix in each voxel's 3x3x3 neighbourhood (Bian Eq. 6).

    hard_labels: (N,) labels 0..K-1 for voxels inside the mask.
    Only in-mask voxels are counted. Returns (N,).
    """
    box = np.ones((3, 3, 3))
    counts = np.empty((hard_labels.size, n_classes))
    for k in range(n_classes):
        vol = np.zeros(mask.shape)
        vol[mask] = hard_labels == k
        counts[:, k] = ndimage.correlate(vol, box, mode="constant", cval=0.0)[mask]
    p = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    return -plogp.sum(axis=1)
