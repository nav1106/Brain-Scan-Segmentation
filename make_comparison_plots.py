"""Charts comparing stage 1 (label mask) with stage 2 (HD-BET mask).

    python make_comparison_plots.py

Reads results/stage1/per_subject.csv and results/stage2/per_subject.csv and writes to
results/comparison/:
    dice_mean.png        mean Dice (+/- std) per method, one panel per tissue x split
    hd95_mean.png        same for the 95% Hausdorff distance (mm)
    avd_mean.png         same for the absolute volume difference (%)
    dice_per_scan.png    every scan's Dice, test and train, per tissue
    runtime.png          median seconds per scan per method
    stage1_vs_stage2.csv the numbers behind the charts
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("results")
OUT = RESULTS / "comparison"

METHODS = ["gmm", "mrf", "mrf_tuned", "entropy"]
METHOD_LABELS = {"gmm": "A: GMM", "mrf": "B: Potts MRF\n(original)",
                 "mrf_tuned": "B: Potts MRF\n(tuned)", "entropy": "C: Entropy\n(Bian)"}
TISSUES = ["CSF", "GM", "WM"]
STAGES = {"stage1": "Stage 1: label mask", "stage2": "Stage 2: HD-BET mask"}
COLORS = {"stage1": "#2a78d6", "stage2": "#eb6834"}   # categorical slots 1 and 2

INK, INK_2, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
})


def load() -> pd.DataFrame:
    frames = []
    for stage in STAGES:
        d = pd.read_csv(RESULTS / stage / "per_subject.csv", dtype={"subject": str})
        frames.append(d.assign(stage=stage))
    return pd.concat(frames, ignore_index=True)


def legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in STAGES]
    fig.legend(handles, STAGES.values(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.99, 0.995), fontsize=9)


METRICS = {
    "dice": ("Dice (mean ± std)", "Dice (higher is better)", "{:.0f}"),
    "hd95": ("HD95 in mm (mean ± std)", "95% Hausdorff distance (lower is better)", "{:.1f}"),
    "avd": ("Volume difference % (mean ± std)", "Absolute volume difference (lower is better)", "{:.0f}"),
}


def metric_mean(df: pd.DataFrame, metric: str):
    ylabel, title, fmt = METRICS[metric]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey="row" if metric != "dice" else True)
    x = np.arange(len(METHODS))
    w = 0.38
    for r, split in enumerate(["test", "train"]):
        sub = df[df.split == split]
        n = sub["subject"].nunique()
        top = 0.0
        for c, tissue in enumerate(TISSUES):
            ax = axes[r, c]
            col = f"{metric}_{tissue}"
            for i, stage in enumerate(STAGES):
                g = sub[sub.stage == stage].groupby("method")[col]
                mean, std = g.mean().reindex(METHODS), g.std().reindex(METHODS)
                pos = x + (i - 0.5) * w
                ax.bar(pos, mean, w, color=COLORS[stage], edgecolor=SURFACE, linewidth=2)
                ax.errorbar(pos, mean, std, fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=2)
                for p, v, s in zip(pos, mean, std):
                    ax.text(p, v + s, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK_2)
                top = max(top, float((mean + std).max()))
            ax.set_title(f"{tissue}, {split} scans (n={n})", loc="left")
            ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], fontsize=8)
            if c == 0:
                ax.set_ylabel(ylabel)
        axes[r, 0].set_ylim(0, 105 if metric == "dice" else top * 1.15)
    fig.suptitle(title, x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f"{metric}_mean.png", dpi=150)
    plt.close(fig)


def dice_per_scan(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True)
    x = np.arange(len(METHODS))
    rng = np.random.default_rng(0)
    for r, split in enumerate(["test", "train"]):
        sub = df[df.split == split]
        for c, tissue in enumerate(TISSUES):
            ax = axes[r, c]
            col = f"dice_{tissue}"
            for i, stage in enumerate(STAGES):
                s = sub[sub.stage == stage]
                for j, m in enumerate(METHODS):
                    v = s.loc[s.method == m, col].to_numpy()
                    centre = j + (i - 0.5) * 0.38
                    jit = rng.uniform(-0.09, 0.09, v.size)
                    ax.scatter(centre + jit, v, s=22, color=COLORS[stage], alpha=0.85,
                               edgecolor=SURFACE, linewidth=1, zorder=3)
                    ax.hlines(np.median(v), centre - 0.15, centre + 0.15, color=INK, linewidth=2, zorder=4)
            ax.set_title(f"{tissue}, {split} scans", loc="left")
            ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], fontsize=8)
            ax.set_ylim(0, 100)
            if c == 0:
                ax.set_ylabel("Dice per scan (black line = median)")
    fig.suptitle("Dice for every scan: label mask vs HD-BET mask", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "dice_per_scan.png", dpi=150)
    plt.close(fig)


def runtime(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(METHODS))
    w = 0.38
    for i, stage in enumerate(STAGES):
        med = df[df.stage == stage].groupby("method")["seconds"].median().reindex(METHODS)
        pos = x + (i - 0.5) * w
        ax.bar(pos, med, w, color=COLORS[stage], edgecolor=SURFACE, linewidth=2, label=STAGES[stage])
        for p, v in zip(pos, med):
            ax.text(p, v + 2, f"{v:.0f} s", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], fontsize=8)
    ax.set_ylabel("Median seconds per scan")
    ax.set_title("Runtime per scan (all 20 scans)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "runtime.png", dpi=150)
    plt.close(fig)


def table(df: pd.DataFrame):
    cols = [f"{m}_{t}" for m in METRICS for t in TISSUES if f"{m}_{t}" in df.columns]
    t = (df.groupby(["split", "method", "stage"])[cols + ["seconds"]]
           .agg(["mean", "std"]).round(2))
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.reset_index()
    t["method"] = pd.Categorical(t["method"], METHODS, ordered=True)
    t["split"] = pd.Categorical(t["split"], ["test", "train"], ordered=True)
    t.sort_values(["split", "method", "stage"]).to_csv(OUT / "stage1_vs_stage2.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    for metric in METRICS:
        if f"{metric}_CSF" in df.columns:
            metric_mean(df, metric)
    dice_per_scan(df)
    runtime(df)
    table(df)
    print(f"Saved charts and table to {OUT.resolve()}")


if __name__ == "__main__":
    main()
