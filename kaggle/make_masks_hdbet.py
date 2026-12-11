"""Stage 2, step 1: brain masks with HD-BET, meant to run in a Kaggle notebook with a GPU.

How to use on Kaggle
--------------------
1. Upload the TrainingData and TestData folders as a PRIVATE Kaggle dataset.
2. New notebook -> Add data -> your dataset. Settings -> Accelerator -> GPU.
   Settings -> Internet -> On (needed to pip install HD-BET and download its weights).
3. Upload this file (or paste it into a cell) and run, in a cell:
       !pip install -q hd-bet
       !python make_masks_hdbet.py
4. Download /kaggle/working/masks_hdbet.zip and unzip it into your project so the
   files sit at  masks/hdbet/<split>_<id>.nii.gz  (e.g. masks/hdbet/test_1.nii.gz).

Only T1.nii is used (the scan the labels are aligned to). Labels are never read here.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

INPUT_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("hdbet_work")
IN_DIR, OUT_DIR, MASK_DIR = WORK / "hdbet_in", WORK / "hdbet_out", WORK / "masks" / "hdbet"


def find_scans():
    """Yield (name, path) for every T1.nii, name = '<split>_<id>'."""
    for p in sorted(INPUT_ROOT.rglob("T1.nii")):
        parts = [q.lower() for q in p.parts]
        split = "train" if any("training" in q for q in parts) else "test" if any("test" in q for q in parts) else None
        if split is None or not re.fullmatch(r"\d+", p.parent.name):
            print(f"skipping {p} (could not tell split/id)")
            continue
        yield f"{split}_{p.parent.name}", p


def run_hdbet():
    """HD-BET's command-line flags differ between versions, so try the known forms in turn."""
    gpu = shutil.which("nvidia-smi") is not None
    attempts = [
        ["hd-bet", "-i", str(IN_DIR), "-o", str(OUT_DIR), "-device", "cuda" if gpu else "cpu", "--save_bet_mask"],
        ["hd-bet", "-i", str(IN_DIR), "-o", str(OUT_DIR), "-device", "cuda" if gpu else "cpu"],
        ["hd-bet", "-i", str(IN_DIR), "-o", str(OUT_DIR), "-device", "0" if gpu else "cpu"]
        + ([] if gpu else ["-mode", "fast", "-tta", "0"]),
    ]
    for cmd in attempts:
        print("running:", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode == 0 and any(OUT_DIR.glob("*.nii*")):
            return
    raise RuntimeError("HD-BET failed with every command form; run `hd-bet -h` to see its options")


def main():
    for d in (IN_DIR, OUT_DIR, MASK_DIR):
        d.mkdir(parents=True, exist_ok=True)

    scans = dict(find_scans())
    if not scans:
        raise SystemExit(f"no T1.nii files found under {INPUT_ROOT}")
    print(f"found {len(scans)} scans")
    for name, p in scans.items():
        nib.save(nib.load(p), IN_DIR / f"{name}.nii.gz")

    run_hdbet()

    for name, p in scans.items():
        ref = nib.load(p)
        masks = sorted(OUT_DIR.glob(f"{name}*mask*.nii*"))
        brain = sorted(f for f in OUT_DIR.glob(f"{name}*.nii*") if "mask" not in f.name)
        if masks:
            m = np.asarray(nib.load(masks[0]).dataobj) > 0
        elif brain:   # brain-extracted image: everything outside the brain is set to 0
            m = ndimage.binary_fill_holes(np.asarray(nib.load(brain[0]).dataobj) != 0)
        else:
            print(f"WARNING: no HD-BET output for {name}")
            continue
        if m.shape != ref.shape:
            raise ValueError(f"{name}: mask shape {m.shape} != T1 shape {ref.shape}")
        nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine), MASK_DIR / f"{name}.nii.gz")
        print(f"{name}: {int(m.sum())} brain voxels")

    archive = shutil.make_archive(str(WORK / "masks_hdbet"), "zip", root_dir=WORK, base_dir="masks")
    print(f"\nDone. Download {archive} and unzip it into your project folder.")


if __name__ == "__main__":
    main()
