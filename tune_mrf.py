"""Choose beta scale and initialisation for Method B using ONLY the 5 training scans.

For each training scan, beta is learned on the other 4 (leave-one-out), multiplied by each
scale in the grid, and B is run from either a K-Means start or a warm start from plain GMM.
The setting with the best mean Dice (averaged over CSF, GM, WM and the 5 scans) is chosen.
The test scans are never used here.

    python tune_mrf.py                  # writes results/tuning/mrf_grid.csv and prints the choice
"""
from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run_stage1 import learn_betas
from seg.data import list_subjects, load_subject, mask_bbox, normalise
from seg.em import segment
from seg.metrics import dice_all  # tuning selects on Dice only


def run_one(sid, beta, scale, init, max_iter):
    s = load_subject("train", sid)
    box = mask_bbox(s.mask)
    m = s.mask[box]
    x = normalise(s.t1, s.mask)[box][m]
    res = segment(x, m, s.spacing, "mrf", beta=beta * scale, init=init, max_iter=max_iter)
    pred = np.zeros(s.mask.shape, np.uint8)
    crop = np.zeros(m.shape, np.uint8)
    crop[m] = res.labels
    pred[box] = crop
    return {"subject": sid, "scale": scale, "init": init, **dice_all(pred, s.labels),
            "n_iter": res.n_iter}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="*", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--inits", nargs="*", default=["kmeans", "gmm"])
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out", type=Path, default=Path("results/tuning"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = [("train", s) for s in list_subjects("train")]
    betas = learn_betas(train)
    grid = list(itertools.product([s for _, s in train], args.scales, args.inits))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_one, sid, betas[("train", sid)], sc, ini, args.max_iter)
                for sid, sc, ini in grid]
        rows = []
        for f in futs:
            r = f.result()
            rows.append(r)
            print(f"train_{r['subject']}  x{r['scale']:<4} {r['init']:6s}  CSF {r['dice_CSF']:6.2f}  "
                  f"GM {r['dice_GM']:6.2f}  WM {r['dice_WM']:6.2f}  iters {r['n_iter']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "mrf_grid.csv", index=False)
    dice_cols = ["dice_CSF", "dice_GM", "dice_WM"]
    df["dice_mean"] = df[dice_cols].mean(axis=1)
    summ = (df.groupby(["scale", "init"])[dice_cols + ["dice_mean"]]
              .agg(["mean", "min"]).round(2))
    summ.to_csv(args.out / "mrf_grid_summary.csv")
    print("\n=== Mean Dice over the 5 training scans (min in brackets) ===")
    for (sc, ini), r in summ.iterrows():
        print(f"x{sc:<4} {ini:6s}  " + "  ".join(
            f"{c[5:]} {r[(c, 'mean')]:6.2f} ({r[(c, 'min')]:6.2f})" for c in dice_cols + ["dice_mean"]))
    best = summ[("dice_mean", "mean")].idxmax()
    print(f"\nChosen: --tuned-mrf {best[0]}:{best[1]}")
    (args.out / "chosen.txt").write_text(f"{best[0]}:{best[1]}\n")


if __name__ == "__main__":
    main()
