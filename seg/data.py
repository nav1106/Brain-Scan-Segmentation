"""Loading MRBrainS13 subjects, brain masks and intensity normalisation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIRS = {
    "train": PROJECT_ROOT / "TrainingData" / "TrainingData",
    "test": PROJECT_ROOT / "TestData" / "TestData",
}
CLASS_NAMES = {1: "CSF", 2: "GM", 3: "WM"}  # label codes in LabelsForTesting.nii


@dataclass
class Subject:
    split: str
    sid: str
    t1: np.ndarray        # raw T1 intensities, full volume (float32)
    labels: np.ndarray    # ground truth, 0=background 1=CSF 2=GM 3=WM (uint8)
    mask: np.ndarray      # brain mask used for segmentation (bool)
    spacing: tuple        # voxel size in mm (x, y, z)
    affine: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.split}_{self.sid}"


def list_subjects(split: str) -> list[str]:
    d = SPLIT_DIRS[split]
    return sorted((p.name for p in d.iterdir() if p.is_dir()), key=int)


def load_subject(split: str, sid: str, mask_path: str | Path | None = None) -> Subject:
    """Load T1.nii and LabelsForTesting.nii for one subject.

    mask_path=None  -> stage 1: label mask (every voxel with label > 0)
    mask_path=...   -> stage 2: an external brain mask (e.g. from BET / HD-BET)
    """
    d = SPLIT_DIRS[split] / sid
    img = nib.load(d / "T1.nii")
    t1 = np.asarray(img.dataobj, dtype=np.float32)
    labels = np.rint(np.asarray(nib.load(d / "LabelsForTesting.nii").dataobj)).astype(np.uint8)
    if mask_path is None:
        mask = labels > 0
    else:
        mask = np.asarray(nib.load(mask_path).dataobj) > 0
        if mask.shape != t1.shape:
            raise ValueError(f"mask shape {mask.shape} != T1 shape {t1.shape} for {split}/{sid}")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return Subject(split, sid, t1, labels, mask, spacing, img.affine)


def normalise(t1: np.ndarray, mask: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Scale intensities inside the mask to [0, 1] using robust percentiles."""
    vals = t1[mask]
    a, b = np.percentile(vals, [lo, hi])
    out = np.clip((t1.astype(np.float64) - a) / (b - a), 0.0, 1.0)
    out[~mask] = 0.0
    return out


def mask_bbox(mask: np.ndarray, pad: int = 2) -> tuple[slice, ...]:
    """Bounding box of the mask (plus padding) - lets us run on a smaller volume."""
    idx = np.nonzero(mask)
    return tuple(
        slice(max(int(i.min()) - pad, 0), min(int(i.max()) + pad + 1, s))
        for i, s in zip(idx, mask.shape)
    )
