"""Add HD95 and absolute volume difference to existing results, from the saved predictions.

    python compute_extra_metrics.py                       # results/stage1 and results/stage2
    python compute_extra_metrics.py results/stage2        # one folder

For every row of <folder>/per_subject.csv it loads predictions/<split>_<id>_<method>.nii.gz,
computes Dice, HD95 and AVD against LabelsForTesting.nii, and rewrites per_subject.csv and
summary.csv. Dice is recomputed only as a check that the prediction file matches the row.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from run_stage1 import summarise
from seg.data import load_subject
from seg.metrics import all_metrics


def metrics_for(folder: Path, split: str, sid: str, method: str) -> dict:
    s = load_subject(split, sid)
    pred = np.asarray(nib.load(folder / "predictions" / f"{split}_{sid}_{method}.nii.gz").dataobj)
    return all_metrics(pred, s.labels, s.spacing)


def process(folder: Path):
    csv = folder / "per_subject.csv"
    df = pd.read_csv(csv, dtype={"subject": str})
    keys = list(zip(df["split"], df["subject"], df["method"]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(metrics_for, [folder] * len(keys), *zip(*keys)))
    new = pd.DataFrame(results)
    dice_cols = [c for c in new.columns if c.startswith("dice_")]
    diff = (df[dice_cols].to_numpy() - new[dice_cols].to_numpy())
    if np.nanmax(np.abs(diff)) > 1e-6:
        raise RuntimeError(f"{folder}: saved predictions do not match per_subject.csv Dice")
    for c in new.columns:
        if not c.startswith("dice_"):
            df[c] = new[c].round(3)
    lead = ["split", "subject", "method"]
    metric = [c for c in new.columns]
    rest = [c for c in df.columns if c not in lead + metric]
    df = df[lead + metric + rest]
    df.to_csv(csv, index=False)
    summarise(df, folder)
    print(f"updated {csv}\n")


def main():
    folders = [Path(p) for p in sys.argv[1:]] or [Path("results/stage1"), Path("results/stage2")]
    for f in folders:
        process(f)


if __name__ == "__main__":
    main()
