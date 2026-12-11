"""Stage 2, step 2: sanity-check external brain masks against the label mask before segmenting.

    python check_masks.py masks/hdbet

For each scan it reports:
    coverage   % of labelled CSF/GM/WM voxels inside the mask (should be close to 100)
    extra      mask voxels outside the labelled region, as % of the labelled region
               (cerebellum, brainstem, leftover skull/dura; expect some, since the
               labels leave out cerebellum and brainstem)
    dice       overlap of the mask with the label mask
Writes <mask_dir>/mask_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from seg.data import list_subjects, load_subject


def main():
    mask_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("masks/hdbet")
    rows = []
    for split in ("train", "test"):
        for sid in list_subjects(split):
            p = next((mask_dir / f"{split}_{sid}{e}" for e in (".nii.gz", ".nii")
                      if (mask_dir / f"{split}_{sid}{e}").exists()), None)
            if p is None:
                print(f"{split}_{sid}: MISSING")
                continue
            s = load_subject(split, sid)
            m = np.asarray(nib.load(p).dataobj) > 0
            ref = s.labels > 0
            if m.shape != ref.shape:
                print(f"{split}_{sid}: WRONG SHAPE {m.shape}")
                continue
            inter = np.logical_and(m, ref).sum()
            rows.append({"split": split, "subject": sid,
                         "coverage_%": round(100 * inter / ref.sum(), 2),
                         "extra_%": round(100 * np.logical_and(m, ~ref).sum() / ref.sum(), 2),
                         "dice": round(200 * inter / (m.sum() + ref.sum()), 2)})
            r = rows[-1]
            print(f"{split}_{sid:3s} coverage {r['coverage_%']:6.2f}%   extra {r['extra_%']:6.2f}%   dice {r['dice']:6.2f}")
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(mask_dir / "mask_check.csv", index=False)
        print(f"\nmean coverage {df['coverage_%'].mean():.2f}%   mean extra {df['extra_%'].mean():.2f}%   "
              f"mean dice {df['dice'].mean():.2f}")


if __name__ == "__main__":
    main()
