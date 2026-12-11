"""Robustness to initialisation (Bian 2022, Experiment 2).

Every scan is segmented N times (default 10) by all four methods. Run r uses random
K-Means centres and a random starting tissue prior drawn with seed r, the same for every
scan and method, so each run is one "alternative initialisation". A robust method gives
nearly the same Dice whatever the start.

    python robustness.py                  # 10 runs x 20 scans x 4 methods, label mask
    python robustness.py --summarise      # only rebuild the summary and charts from runs.csv

Progress is appended to results/robustness/runs.csv after every scan, and finished
(scan, run) pairs are skipped on restart, so an interrupted run can just be started again.

Outputs (results/robustness/):
    runs.csv          one row per run x scan x method (Dice CSF/GM/WM, starting values)
    per_scan.csv      per scan and method: mean, std and range (max - min) of Dice over runs
    summary.csv       per split and method: average per-scan std, worst per-scan range,
                      and the spread of the split-mean Dice across runs
    robustness.png    Bian Fig. 2 style: split-mean Dice of each run, per method and tissue
    per_scan_std.png  std of Dice over runs for every scan
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_stage1 import learn_betas, method_config, parse_tuned
from seg.data import list_subjects, load_subject, mask_bbox, normalise
from seg.em import segment
from seg.metrics import dice_all

METHODS = ["gmm", "mrf", "mrf_tuned", "entropy"]
LABELS = {"gmm": "A: GMM", "mrf": "B: Potts MRF\n(original)", "mrf_tuned": "B: Potts MRF\n(tuned)",
          "entropy": "C: Entropy\n(Bian)"}
TISSUES = ["CSF", "GM", "WM"]
COLORS = {"CSF": "#2a78d6", "GM": "#eb6834", "WM": "#1baf7a"}   # categorical slots 1-3
INK_2, GRID, SURFACE = "#52514e", "#e4e3df", "#fcfcfb"


def random_start(run: int):
    """Random K-Means centres (sorted, in the normalised intensity range) and tissue prior."""
    rng = np.random.default_rng(run)
    centres = np.sort(rng.uniform(0.05, 0.95, 3))
    prior = rng.uniform(0.1, 1.0, 3)
    return centres, prior / prior.sum()


def run_scan(split, sid, run, beta, tuned, mask_dir, max_iter):
    from run_stage1 import find_mask
    s = load_subject(split, sid, find_mask(mask_dir, split, sid))
    box = mask_bbox(s.mask)
    m = s.mask[box]
    x = normalise(s.t1, s.mask)[box][m]
    centres, prior = random_start(run)
    rows = []
    for method in METHODS:
        res = segment(x, m, s.spacing, max_iter=max_iter, init_centres=centres, init_prior=prior,
                      **method_config(method, beta, tuned))
        pred = np.zeros(s.mask.shape, np.uint8)
        crop = np.zeros(m.shape, np.uint8)
        crop[m] = res.labels
        pred[box] = crop
        rows.append({"run": run, "split": split, "subject": sid, "method": method,
                     **dice_all(pred, s.labels), "n_iter": res.n_iter,
                     "centres": " ".join(f"{c:.3f}" for c in centres),
                     "prior": " ".join(f"{p:.3f}" for p in prior)})
    return rows


def summarise(out: Path):
    df = pd.read_csv(out / "runs.csv", dtype={"subject": str})
    dcols = [f"dice_{t}" for t in TISSUES]
    g = df.groupby(["split", "subject", "method"])[dcols]
    per_scan = pd.concat({"mean": g.mean(), "std": g.std(), "range": g.max() - g.min()}, axis=1).round(3)
    per_scan.columns = [f"{b}_{a}" for a, b in per_scan.columns]
    per_scan.reset_index().to_csv(out / "per_scan.csv", index=False)

    run_means = df.groupby(["split", "method", "run"])[dcols].mean()
    rows = []
    for (split, method), ps in per_scan.reset_index().groupby(["split", "method"]):
        r = {"split": split, "method": method, "runs": df["run"].nunique(), "scans": ps["subject"].nunique()}
        for t in TISSUES:
            rm = run_means.loc[(split, method), f"dice_{t}"]
            r[f"{t}_mean_dice"] = round(rm.mean(), 2)
            r[f"{t}_run_mean_range"] = round(rm.max() - rm.min(), 2)          # Bian Fig. 2 spread
            r[f"{t}_avg_scan_std"] = round(ps[f"dice_{t}_std"].mean(), 2)
            r[f"{t}_worst_scan_range"] = round(ps[f"dice_{t}_range"].max(), 2)
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ["method"] = pd.Categorical(summ["method"], METHODS, ordered=True)
    summ["split"] = pd.Categorical(summ["split"], ["test", "train"], ordered=True)
    summ = summ.sort_values(["split", "method"])
    summ.to_csv(out / "summary.csv", index=False)

    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GRID, "axes.grid": True,
                         "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
                         "font.size": 9, "xtick.color": INK_2, "ytick.color": INK_2})
    splits = [s for s in ["test", "train"] if s in set(df["split"])]

    # Bian Fig. 2 style: the split-mean Dice of each run, as a box per method and tissue
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5 * len(splits), 4.2), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        x = np.arange(len(METHODS))
        for i, t in enumerate(TISSUES):
            data = [run_means.loc[(split, m), f"dice_{t}"].to_numpy() for m in METHODS]
            pos = x + (i - 1) * 0.26
            bp = ax.boxplot(data, positions=pos, widths=0.2, patch_artist=True, showfliers=True,
                            medianprops={"color": "#0b0b0b", "linewidth": 1.5},
                            flierprops={"markersize": 3, "markerfacecolor": COLORS[t], "markeredgecolor": COLORS[t]})
            for b in bp["boxes"]:
                b.set(facecolor=COLORS[t], edgecolor=COLORS[t], alpha=0.9)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=COLORS[t])
        ax.set_xticks(x, [LABELS[m] for m in METHODS], fontsize=8)
        n = df.loc[df.split == split, "subject"].nunique()
        ax.set_title(f"{split} scans (n={n}): mean Dice of each of {df['run'].nunique()} random starts",
                     loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("Dice (mean over scans)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[t]) for t in TISSUES]
    fig.legend(handles, TISSUES, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "robustness.png", dpi=150)
    plt.close(fig)

    # per-scan std over runs
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5 * len(splits), 4.2), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, split in zip(axes[0], splits):
        ps = per_scan.reset_index()
        ps = ps[ps.split == split]
        for i, t in enumerate(TISSUES):
            for j, m in enumerate(METHODS):
                v = ps.loc[ps.method == m, f"dice_{t}_std"].to_numpy()
                ax.scatter(j + (i - 1) * 0.26 + rng.uniform(-0.06, 0.06, v.size), v, s=18,
                           color=COLORS[t], edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.set_xticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS], fontsize=8)
        ax.set_title(f"{split} scans: std of Dice over random starts (lower = more robust)",
                     loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("Std of Dice per scan")
    fig.legend(handles, TISSUES, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "per_scan_std.png", dpi=150)
    plt.close(fig)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--splits", nargs="*", default=["train", "test"])
    ap.add_argument("--mask-dir", type=Path, default=None, help="default = label mask (stage 1)")
    ap.add_argument("--tuned-mrf", default="0.25:gmm")
    ap.add_argument("--out", type=Path, default=Path("results/robustness"))
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--summarise", action="store_true", help="only rebuild summary and charts")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv = args.out / "runs.csv"

    if not args.summarise:
        todo = [(sp, sid) for sp in args.splits for sid in list_subjects(sp)]
        done = set()
        if csv.exists():
            old = pd.read_csv(csv, dtype={"subject": str})
            counts = old.groupby(["split", "subject", "run"]).size()
            done = {k for k, n in counts.items() if n == len(METHODS)}
        tasks = [(sp, sid, r) for r in range(args.runs) for sp, sid in todo if (sp, sid, r) not in done]
        print(f"{len(tasks)} scan-runs to do ({len(done)} already done), {args.jobs} in parallel", flush=True)
        betas = learn_betas(todo)
        tuned = parse_tuned(args.tuned_mrf)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(run_scan, sp, sid, r, betas[(sp, sid)], tuned, args.mask_dir, args.max_iter):
                    (sp, sid, r) for sp, sid, r in tasks}
            for k, f in enumerate(as_completed(futs), 1):
                rows = f.result()
                pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                sp, sid, r = futs[f]
                print(f"[{k}/{len(tasks)}] {sp}_{sid} run {r}: " + "  ".join(
                    f"{row['method']} {row['dice_CSF']:.1f}/{row['dice_GM']:.1f}/{row['dice_WM']:.1f}"
                    for row in rows), flush=True)
    summarise(args.out)


if __name__ == "__main__":
    main()
