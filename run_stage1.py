"""Stage 1: compare GMM (A), GMM + Potts MRF (B) and GMM + entropy prior (C).

Examples
--------
    python run_stage1.py                              # all subjects, all 4 methods, label mask
    python run_stage1.py --subjects test:1 --figures  # quick check on one subject
    python run_stage1.py --methods mrf_tuned --merge --figures
                                                      # add tuned B to existing results
    python run_stage1.py --mask-dir masks/hdbet --out results/stage2 --figures --save-preds
                                                      # stage 2: external masks
                                                      #   expects masks/hdbet/<split>_<id>.nii.gz

Methods
    gmm        A: plain GMM
    mrf        B: GMM + Potts MRF with beta as learned from training labels, K-Means start
    mrf_tuned  B (tuned): beta x SCALE and start INIT, chosen on training scans by tune_mrf.py
    entropy    C: GMM + entropy-weighted prior (Bian 2022)

Outputs (in --out, default results/stage1):
    per_subject.csv   one row per subject x method (Dice CSF/GM/WM, iterations, seconds)
    summary.csv       mean and std per split x method
    beta.csv          Potts beta values learned for B
    figures/          one PNG per subject (with --figures)
    predictions/      NIfTI label maps (with --save-preds)
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

from seg.data import CLASS_NAMES, list_subjects, load_subject, mask_bbox, normalise
from seg.em import segment
from seg.metrics import all_metrics
from seg.potts import fit_beta

ALL_METHODS = ("gmm", "mrf", "mrf_tuned", "entropy")
METHOD_NAMES = {"gmm": "A: GMM", "mrf": "B: GMM+Potts MRF", "mrf_tuned": "B: GMM+Potts (tuned)",
                "entropy": "C: GMM+entropy (Bian)"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="e.g. train:1 test:3 (default: all train and test subjects)")
    ap.add_argument("--methods", nargs="*", default=list(ALL_METHODS), choices=ALL_METHODS)
    ap.add_argument("--tuned-mrf", default="0.25:gmm",
                    help="SCALE:INIT for mrf_tuned, e.g. 0.5:gmm (beta x 0.5, warm start from GMM)")
    ap.add_argument("--mask-dir", type=Path, default=None,
                    help="folder with external brain masks <split>_<id>.nii(.gz); default = label mask")
    ap.add_argument("--out", type=Path, default=Path("results/stage1"))
    ap.add_argument("--merge", action="store_true",
                    help="keep existing rows in per_subject.csv for methods not rerun now")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)),
                    help="subjects processed in parallel")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--figures", action="store_true", help="save one comparison PNG per subject")
    ap.add_argument("--save-preds", action="store_true", help="save predicted label maps as NIfTI")
    return ap.parse_args()


def parse_tuned(spec: str):
    scale, init = spec.split(":")
    return float(scale), init


def find_mask(mask_dir: Path | None, split: str, sid: str):
    if mask_dir is None:
        return None
    for ext in (".nii.gz", ".nii"):
        p = mask_dir / f"{split}_{sid}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no mask for {split}_{sid} in {mask_dir}")


def learn_betas(todo) -> dict:
    """beta per subject. Test: learned on all 5 training scans.
    Training: leave-one-out (other 4), so no scan sees its own labels."""
    train_ids = list_subjects("train")
    gt = {}
    for sid in train_ids:
        s = load_subject("train", sid)
        gt[sid] = (s.labels, s.labels > 0, s.spacing)
    cache, out = {}, {}
    for split, sid in todo:
        key = tuple(k for k in train_ids if not (split == "train" and k == sid))
        if key not in cache:
            cache[key] = fit_beta(gt[k] for k in key)
        out[(split, sid)] = cache[key]
    return out


def method_config(method: str, beta, tuned):
    """Arguments passed to segment() for each method."""
    if method == "mrf":
        return dict(method="mrf", beta=beta)
    if method == "mrf_tuned":
        scale, init = tuned
        return dict(method="mrf", beta=beta * scale, init=init)
    return dict(method=method)


def save_figure(path: Path, name: str, t1n, labels, mask, preds: dict):
    z = int(np.argmax(mask.sum(axis=(0, 1))))          # slice with the most brain
    panels = [("T1", t1n[:, :, z], "gray"), ("Ground truth", labels[:, :, z], "viridis")]
    panels += [(METHOD_NAMES[m], p[:, :, z], "viridis") for m, p in preds.items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(np.rot90(img), cmap=cmap, vmin=0, vmax=1 if cmap == "gray" else 3,
                  interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{name}, slice {z}  (0 bg, 1 CSF, 2 GM, 3 WM)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def process_subject(split, sid, methods, beta, tuned, args):
    subj = load_subject(split, sid, find_mask(args.mask_dir, split, sid))
    box = mask_bbox(subj.mask)
    mask_c = subj.mask[box]
    t1n = normalise(subj.t1, subj.mask)
    x = t1n[box][mask_c]
    rows, preds, lines = [], {}, []
    for method in methods:
        t0 = time.perf_counter()
        res = segment(x, mask_c, subj.spacing, max_iter=args.max_iter, tol=args.tol,
                      **method_config(method, beta, tuned))
        secs = time.perf_counter() - t0

        pred = np.zeros(subj.mask.shape, np.uint8)
        crop = np.zeros(mask_c.shape, np.uint8)
        crop[mask_c] = res.labels
        pred[box] = crop
        preds[method] = pred

        scores = all_metrics(pred, subj.labels, subj.spacing)
        rows.append({"split": split, "subject": sid, "method": method, **scores,
                     "n_iter": res.n_iter, "converged": res.converged, "seconds": round(secs, 2)})
        lines.append(f"{subj.name:9s} {METHOD_NAMES[method]:24s} "
                     + "  ".join(f"{k[5:]} {v:6.2f}" for k, v in scores.items() if k.startswith("dice_"))
                     + f"   iters {res.n_iter:3d}  {secs:6.1f}s")
        if args.save_preds:
            nib.save(nib.Nifti1Image(pred, subj.affine),
                     args.out / "predictions" / f"{subj.name}_{method}.nii.gz")

    if args.figures:
        # include earlier methods' saved predictions so merged runs get complete figures
        full = {}
        for m in ALL_METHODS:
            if m in preds:
                full[m] = preds[m]
            else:
                p = args.out / "predictions" / f"{subj.name}_{m}.nii.gz"
                if p.exists():
                    full[m] = np.asarray(nib.load(p).dataobj)
        save_figure(args.out / "figures" / f"{subj.name}.png", subj.name, t1n, subj.labels,
                    subj.mask, full)
    return rows, lines


def summarise(df: pd.DataFrame, out: Path):
    order = [m for m in ALL_METHODS if m in set(df["method"])]
    df = df.assign(method=pd.Categorical(df["method"], order, ordered=True),
                   split=pd.Categorical(df["split"], ["train", "test"], ordered=True))
    metric_cols = [c for c in df.columns if c.startswith(("dice_", "hd95_", "avd_"))] + ["seconds"]
    summary = df.groupby(["split", "method"], observed=True)[metric_cols].agg(["mean", "std"]).round(2)
    summary.to_csv(out / "summary.csv")
    cols = [c for c in metric_cols if c.startswith("dice_")] + ["seconds"]
    print("\n=== Mean (std) per split and method (Dice; HD95 and AVD are in summary.csv) ===")
    for (split, method), r in summary.iterrows():
        print(f"{split:5s} {METHOD_NAMES[method]:24s} "
              + "  ".join(f"{c[5:] if c.startswith('dice_') else 'time'} {r[(c, 'mean')]:6.2f} ({r[(c, 'std')]:.2f})"
                          for c in cols))


def main():
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for flag, sub in ((args.figures, "figures"), (args.save_preds, "predictions")):
        if flag:
            (out / sub).mkdir(exist_ok=True)

    if args.subjects:
        todo = [tuple(s.split(":")) for s in args.subjects]
    else:
        todo = [("train", s) for s in list_subjects("train")] + [("test", s) for s in list_subjects("test")]

    tuned = parse_tuned(args.tuned_mrf)
    needs_beta = any(m.startswith("mrf") for m in args.methods)
    betas = learn_betas(todo) if needs_beta else {}
    if needs_beta:
        try:
            pd.DataFrame([{"split": sp, "subject": sid,
                           **{f"beta_{n}": b for n, b in zip(CLASS_NAMES.values(), betas[(sp, sid)])}}
                          for sp, sid in todo]).to_csv(out / "beta.csv", index=False)
        except PermissionError:
            print(f"warning: could not write {out / 'beta.csv'} (open in another program?)")
    if "mrf_tuned" in args.methods:
        print(f"mrf_tuned: beta x {tuned[0]}, init = {tuned[1]}")

    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(process_subject, sp, sid, args.methods, betas.get((sp, sid)), tuned, args)
                   for sp, sid in todo]
        for fut in futures:
            r, lines = fut.result()
            rows += r
            print("\n".join(lines), flush=True)

    df = pd.DataFrame(rows)
    csv = out / "per_subject.csv"
    if args.merge and csv.exists():
        old = pd.read_csv(csv, dtype={"subject": str})
        keys = set(zip(df["split"], df["subject"], df["method"]))
        old = old[[k not in keys for k in zip(old["split"], old["subject"], old["method"])]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(csv, index=False)
    summarise(df, out)
    print(f"\nSaved results to {out.resolve()}")


if __name__ == "__main__":
    main()
