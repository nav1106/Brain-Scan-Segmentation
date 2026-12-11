"""Charts comparing robustness to initialisation in stage 1 (label mask) and stage 2 (HD-BET mask).

    python make_robustness_comparison.py

Reads results/robustness/ (stage 1) and results/robustness_stage2/ (stage 2) and writes to
results/comparison/:
    robustness_std.png        per-scan std of Dice over the 10 random starts
                              (bar = average over scans, dots = individual scans)
    robustness_range.png      worst-case range (max - min) of Dice over starts, per scan
    robustness_runmeans.png   Bian Fig. 2 style: split-mean Dice of each random start
    robustness_stage1_vs_stage2.csv  the numbers behind the charts
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_comparison_plots import (COLORS, INK, INK_MUTED, METHOD_LABELS, METHODS, OUT, STAGES,
                                   SURFACE, TISSUES, legend)

FOLDERS = {"stage1": Path("results/robustness"), "stage2": Path("results/robustness_stage2")}
W = 0.38


def load():
    per_scan, runs = [], []
    for stage, folder in FOLDERS.items():
        per_scan.append(pd.read_csv(folder / "per_scan.csv", dtype={"subject": str}).assign(stage=stage))
        runs.append(pd.read_csv(folder / "runs.csv", dtype={"subject": str}).assign(stage=stage))
    return pd.concat(per_scan, ignore_index=True), pd.concat(runs, ignore_index=True)


def per_scan_chart(ps: pd.DataFrame, stat: str, fname: str, ylabel: str, title: str, bar: bool):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey="row")
    x = np.arange(len(METHODS))
    rng = np.random.default_rng(0)
    for r, split in enumerate(["test", "train"]):
        sub = ps[ps.split == split]
        n = sub["subject"].nunique()
        for c, tissue in enumerate(TISSUES):
            ax = axes[r, c]
            col = f"dice_{tissue}_{stat}"
            for i, stage in enumerate(STAGES):
                s = sub[sub.stage == stage]
                pos = x + (i - 0.5) * W
                agg = s.groupby("method")[col].mean().reindex(METHODS) if bar else \
                    s.groupby("method")[col].max().reindex(METHODS)
                if bar:
                    ax.bar(pos, agg, W, color=COLORS[stage], alpha=0.35, edgecolor=SURFACE, linewidth=2)
                for j, m in enumerate(METHODS):
                    v = s.loc[s.method == m, col].to_numpy()
                    ax.scatter(pos[j] + rng.uniform(-0.08, 0.08, v.size), v, s=16, color=COLORS[stage],
                               edgecolor=SURFACE, linewidth=0.8, zorder=3)
                    if not bar:
                        ax.hlines(np.median(v), pos[j] - 0.14, pos[j] + 0.14, color=INK, linewidth=2, zorder=4)
                for p, v in zip(pos, agg):
                    ax.text(p, v, f"{v:.2f}" if bar else f"{v:.1f}", ha="center", va="bottom",
                            fontsize=7, color=INK, zorder=5,
                            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8, "alpha": 0.85})
            ax.set_title(f"{tissue}, {split} scans (n={n})", loc="left")
            ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], fontsize=8)
            if c == 0:
                ax.set_ylabel(ylabel)
        axes[r, 0].set_ylim(bottom=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def runmeans_chart(runs: pd.DataFrame):
    rm = runs.groupby(["stage", "split", "method", "run"])[[f"dice_{t}" for t in TISSUES]].mean()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    x = np.arange(len(METHODS))
    for r, split in enumerate(["test", "train"]):
        for c, tissue in enumerate(TISSUES):
            ax = axes[r, c]
            for i, stage in enumerate(STAGES):
                data = [rm.loc[(stage, split, m), f"dice_{tissue}"].to_numpy() for m in METHODS]
                bp = ax.boxplot(data, positions=x + (i - 0.5) * W, widths=W * 0.7, patch_artist=True,
                                medianprops={"color": INK, "linewidth": 1.5},
                                flierprops={"markersize": 3, "markerfacecolor": COLORS[stage],
                                            "markeredgecolor": COLORS[stage]})
                for b in bp["boxes"]:
                    b.set(facecolor=COLORS[stage], edgecolor=COLORS[stage])
                for part in ("whiskers", "caps"):
                    for line in bp[part]:
                        line.set(color=COLORS[stage])
            ax.set_title(f"{tissue}, {split} scans", loc="left")
            ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], fontsize=8)
            if c == 0:
                ax.set_ylabel("Mean Dice over scans, per start")
    fig.suptitle("Mean Dice of each of 10 random starts (tighter box = more robust)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "robustness_runmeans.png", dpi=150)
    plt.close(fig)


def table():
    frames = [pd.read_csv(f / "summary.csv").assign(stage=s) for s, f in FOLDERS.items()]
    t = pd.concat(frames, ignore_index=True)
    t["method"] = pd.Categorical(t["method"], METHODS, ordered=True)
    t["split"] = pd.Categorical(t["split"], ["test", "train"], ordered=True)
    lead = ["split", "method", "stage"]
    t = t[lead + [c for c in t.columns if c not in lead + ["runs", "scans"]]]
    t.sort_values(lead).to_csv(OUT / "robustness_stage1_vs_stage2.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ps, runs = load()
    per_scan_chart(ps, "std", "robustness_std.png", "Std of Dice over 10 starts",
                   "Robustness: std of Dice over random starts (lower = more robust)", bar=True)
    per_scan_chart(ps, "range", "robustness_range.png", "Max - min Dice over 10 starts",
                   "Robustness: range of Dice over random starts per scan (label = worst scan)", bar=False)
    runmeans_chart(runs)
    table()
    print(f"Saved robustness comparison to {OUT.resolve()}")


if __name__ == "__main__":
    main()
