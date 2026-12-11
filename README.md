# Brain MRI tissue segmentation: GMM vs GMM + Potts MRF vs GMM + entropy prior

Semester 5 Pattern Recognition project. We segment brain T1 MRI scans into the three
tissue types **CSF** (cerebrospinal fluid), **GM** (grey matter) and **WM** (white matter),
and compare three unsupervised methods that are identical except for their **spatial prior**:

| | Method | Spatial prior | Based on |
|---|---|---|---|
| **A** | GMM | none (each voxel on its own) | baseline |
| **B** | GMM + Potts MRF | a voxel tends to share its neighbours' label; strength β learned from training labels | Kouw et al. 2019 (`1903.04191.pdf`) |
| **C** | GMM + entropy prior | neighbours' priors and posteriors, blended by the local label entropy | Bian 2022 (`bian-2022-...pdf`) |

Method B has two versions:
- **B original**: β exactly as learned from the training labels, started from K-Means.
- **B tuned**: β × 0.25, started from a converged plain GMM. The setting was chosen
  on the **training scans only** (`tune_mrf.py`) because the original version collapses
  grey matter on some scans.

We ran everything in **two stages**, which differ only in the brain mask (which voxels count as "brain"):

- **Stage 1: label mask.** Brain = every voxel the expert labelled as tissue. This is the
  idealised setting the papers use, so the methods are compared fairly.
- **Stage 2: HD-BET mask.** Brain = the output of the HD-BET skull-stripping tool, which
  doesn't see the labels. This is the realistic setting where nothing is known about a new scan.

The third paper, `904.pdf` (Alansary et al.), was read for background (MAP framework, BET skull stripping),
but its method isn't implemented here.

---

## Folder map

```
PR_project/
├── README.md                     <- this file
├── requirements.txt              <- Python packages
├── *.pdf                         <- the three papers
│
├── TrainingData/TrainingData/1..5/   <- MRBrainS13 training scans (T1.nii, labels, ...)
├── TestData/TestData/1..15/          <- MRBrainS13 test scans
├── TrainingData.zip, TestData.zip    <- the same data zipped (used for the Kaggle upload)
├── Readme.txt                        <- original dataset readme
│
├── seg/                          <- the core library (all methods live here)
│   ├── data.py       load scans + labels, brain mask, intensity normalisation, cropping
│   ├── spatial.py    26-neighbour 3-D kernel, neighbour averages, local label entropy
│   ├── em.py         EM algorithm for all 3 methods (A, B, C) - the heart of the project
│   ├── potts.py      learns the Potts β for Method B from training labels (pseudo-likelihood)
│   └── metrics.py    Dice, HD95, absolute volume difference
│
├── run_stage1.py                 <- MAIN RUNNER: segments scans with all methods (stage 1 and 2)
├── tune_mrf.py                   <- picks the β scale + start for "B tuned" (training scans only)
├── kaggle/make_masks_hdbet.py    <- makes the HD-BET brain masks on a Kaggle GPU (stage 2)
├── check_masks.py                <- compares the HD-BET masks with the label masks
├── compute_extra_metrics.py      <- adds HD95 + volume difference to existing results
├── robustness.py                 <- robustness test: 10 random starts per scan (Bian Exp. 2)
├── make_comparison_plots.py      <- charts: stage 1 vs stage 2 (Dice, HD95, AVD, runtime)
├── make_robustness_comparison.py <- charts: robustness stage 1 vs stage 2
│
├── masks/hdbet/                  <- the 20 HD-BET masks (train_1..5, test_1..15) + mask_check.csv
│
└── results/
    ├── stage1/            label-mask results
    ├── stage2/            HD-BET-mask results
    ├── tuning/            grid search for "B tuned"
    ├── robustness/        robustness test, label mask
    ├── robustness_stage2/ robustness test, HD-BET mask
    └── comparison/        all the stage 1 vs stage 2 charts + tables  <- START HERE for the report
```

Inside `results/stage1/` and `results/stage2/`:
- `per_subject.csv`: one row per scan × method, with every metric, iteration count and seconds.
- `summary.csv`: mean ± std per split (train/test) × method.
- `beta.csv`: the Potts β used for each scan.
- `figures/<scan>.png`: a slice of the scan, the ground truth and each method's segmentation.
- `predictions/<scan>_<method>.nii.gz`: the full 3-D predicted label maps (open in ITK-SNAP / 3D Slicer).

---

## Dataset

**MRBrainS13**: 5 training and 15 test scans, each 240 × 240 × 48 voxels with spacing
0.958 × 0.958 × 3.0 mm. We only use `T1.nii` (the other sequences are ignored) and the
labels, with 0 = background, 1 = CSF, 2 = GM, 3 = WM.

- Training scans are used for **evaluation and learning β for Method B only**. The methods
  are unsupervised, so each scan is segmented on its own.
- β for a training scan is learned from the **other 4** training scans (leave-one-out), so no
  scan ever sees its own labels. β for a test scan is learned from all 5 training scans.
  Learned β ≈ CSF 8.1, GM 7.0, WM 7.8.
- In this copy of the data, the **test** labels include the cerebellum and brainstem as tissue,
  but the **training** labels mark them as background. This matters in stage 2 (see below).

⚠ The dataset has usage terms. If you put it on Kaggle or anywhere else, keep it **private**.

---

## Pipeline (what happens to each scan)

1. Load `T1.nii` and the brain mask (stage 1: labels > 0; stage 2: HD-BET mask).
2. Crop to the mask's bounding box. Normalise intensities to [0, 1] using the 0.5–99.5 percentiles inside the mask.
3. **Initialise** with K-Means on intensity, centres at 1/6, 3/6 and 5/6 of the range (as in Bian).
4. **EM loop**:
   - **E-step**: for every voxel, P(tissue) ∝ π · spatial prior · Gaussian(intensity). Only the spatial prior differs between A, B and C.
   - **M-step**: update the mean, std and weight of each tissue's Gaussian.
   - **Stop**: when the log-likelihood barely changes, or when fewer than 0.05% of voxels switch label.
5. Label each voxel with its most probable tissue. Tissues are sorted by mean intensity
   (on T1: darkest = CSF, middle = GM, brightest = WM).
6. Compare with the expert labels.

### Choices we had to make (documented in `seg/em.py`)
- **Bian Eq. 7** is printed as `exp(-...)`, which would *penalise* agreement with neighbours.
  We use `exp(+...)`, the smoothing behaviour the paper's text describes.
- We also reinterpreted a few other parts of Bian's equations:
  - Distance weights are normalised to sum to 1.
  - Eq. 11 uses the intensity likelihood.
  - Eq. 13 is a variance, so we take its square root for σ.
  - The stopping tolerance is relative, because Bian's absolute 0.001 is unreachable on ~400k voxels.
- **Method B leaves out the global mixing weight π.** With π included, CSF collapsed to 0 voxels,
  because the learned β already encodes the class proportions. The classic HMRF-EM (Zhang 2001) has no π either.
- **Method C drifts**: over the iterations, GM slowly absorbs CSF. We kept it faithful to the
  paper and report this rather than patching it.

---

## How to run

```bash
pip install -r requirements.txt          # Python 3.12 was used
```

Run every command from the project folder. CPU only; 6–8 parallel jobs on a 12-core laptop.

| What | Command | Time |
|---|---|---|
| Quick test, 1 scan | `python run_stage1.py --subjects test:1 --figures --out results/quick` | ~1 min |
| **Stage 1** (all 20 scans, 4 methods) | `python run_stage1.py --figures --save-preds` | ~30 min |
| Tune B (training scans only) | `python tune_mrf.py` | ~15 min |
| **Stage 2** masks (Kaggle GPU) | see the docstring at the top of `kaggle/make_masks_hdbet.py`; unzip the result into `masks/hdbet/` | ~10 min |
| Check the masks | `python check_masks.py masks/hdbet` | seconds |
| **Stage 2** segmentation | `python run_stage1.py --mask-dir masks/hdbet --out results/stage2 --figures --save-preds` | ~30 min |
| Add HD95 + volume difference | `python compute_extra_metrics.py` | ~8 min |
| **Robustness**, stage 1 | `python robustness.py` | ~2 h |
| **Robustness**, stage 2 | `python robustness.py --mask-dir masks/hdbet --out results/robustness_stage2` | ~2 h |
| All comparison charts | `python make_comparison_plots.py` then `python make_robustness_comparison.py` | seconds |

Useful flags:
- `run_stage1.py`:
  - `--methods gmm mrf mrf_tuned entropy` picks which methods to run.
  - `--merge` adds or replaces rows in existing results instead of overwriting them.
  - `--jobs N` sets how many scans run in parallel.
- `robustness.py`:
  - An interrupted run resumes when you run the same command again.
  - `--summarise` only redraws the charts.

Don't let the laptop sleep during long runs. It inflates the recorded runtimes (this
happened once in stage 2, and those scans were rerun).

---

## Metrics

- **Dice** (0–100, higher is better): overlap between predicted and true tissue. Used by all three papers. Our main metric.
- **HD95** (mm, lower is better): 95th-percentile distance between the predicted and true tissue
  boundaries. Measures how far off the edges are, ignoring the worst 5% of outliers.
- **AVD** (%, lower is better): absolute volume difference, |predicted volume − true volume| / true volume.
- **Runtime** (seconds per scan): Bian claims Method C is fast.
- **Robustness**: each scan is segmented 10 times from random K-Means centres and random starting
  priors (Bian Experiment 2). We report how much Dice changes between starts.

---

## Results

All numbers are means over the scans. Full tables are in `results/comparison/stage1_vs_stage2.csv`
and `results/comparison/robustness_stage1_vs_stage2.csv`.

### Stage 1: label mask, test scans (n = 15)

| Method | Dice CSF / GM / WM | HD95 mm CSF / GM / WM | AVD % CSF / GM / WM | s / scan |
|---|---|---|---|---|
| A: GMM | 82.4 / 84.0 / 90.0 | 2.2 / 3.9 / 3.6 | 24 / 14 / 10 | 11 |
| B original | **88.6 / 86.7 / 91.4** | 2.5 / **2.2 / 2.4** | 13 / **6** / 18 | 70 |
| B tuned | 87.0 / 83.8 / 89.2 | **1.8** / 3.0 / 3.8 | **9** / 9 / 23 | 42 |
| C: Entropy (Bian) | 72.7 / 81.3 / 89.0 | 3.1 / 4.7 / 3.5 | 42 / 33 / **6** | 221 |

Training scans (n = 5), Dice CSF / GM / WM:

| Method | Dice CSF / GM / WM |
|---|---|
| A | 84.6 / 81.1 / 86.0 |
| B original | 83.4 / **66.9** / 83.7 (GM collapse on train_2) |
| B tuned | **87.8 / 80.4 / 86.2** |
| C | 78.4 / 79.3 / 84.1 |

### Stage 2: HD-BET mask, test scans (n = 15)

| Method | Dice CSF / GM / WM | HD95 mm CSF / GM / WM | AVD % CSF / GM / WM | s / scan |
|---|---|---|---|---|
| A: GMM | 58.3 / 85.6 / 89.9 | 5.5 / 2.6 / 3.7 | 51 / 7 / 12 | 7 |
| B original | 58.4 / **87.1 / 91.4** | 6.1 / **2.1 / 2.3** | 54 / 7 / 18 | 35 |
| B tuned | **61.3** / 81.4 / 89.5 | **5.3** / 2.4 / 3.7 | **24** / 20 / 21 | 19 |
| C: Entropy (Bian) | 43.3 / 82.9 / 88.7 | 6.4 / 3.2 / 3.5 | 71 / 28 / **6** | 81 |

Runtimes aren't comparable between stages: they were run with different parallel setups. Compare
methods *within* a stage.

**Why stage 2 is worse:**
- The HD-BET mask overlaps the label mask with Dice ≈ 92, but it covers only ~88% of the labelled voxels.
  What it misses is mostly the outer CSF around the brain, so **CSF Dice drops by ~25 points** for every method.
- On the training scans, GM/WM also drop and HD95 jumps to ~18–22 mm. HD-BET includes the cerebellum,
  which the *training* labels call background, so those voxels count as errors.

### Robustness: 10 random starts (std of Dice between starts, test scans; lower = more robust)

| Method | Stage 1 CSF / GM / WM | Stage 2 CSF / GM / WM |
|---|---|---|
| A: GMM | 1.00 / 0.32 / 0.15 | 1.02 / 0.34 / 0.17 |
| B original | 0.05 / 0.11 / 0.12 | 0.15 / 0.04 / 0.04 |
| B tuned | **0.03 / 0.04 / 0.04** | **0.02 / 0.06 / 0.02** |
| C: Entropy (Bian) | 0.97 / 0.33 / 0.18 (worst scan: 16-point CSF swing) | 0.30 / 0.11 / 0.09 |

### Main conclusions

1. **The Potts MRF prior (B) gives the best accuracy** on the test scans in both stages, and it is
   by far the **most robust to initialisation**.
2. **Original B is unstable on some scans**: GM collapses on train_2, with milder cases on train_3 and test_11.
   Tuning on the training scans fixes this (better worst case, best training Dice), at the cost of a little
   GM/WM Dice on the test scans. Which version is "better" depends on whether you value peak accuracy or reliability.
3. **Bian's entropy prior (C) didn't reproduce the paper's claims** in our implementation:
   - It is the least accurate method on CSF/GM.
   - It is the slowest.
   - It is no more robust than a plain GMM.
   Two caveats: our implementation is in Python while Bian's is in C++, and we had to reinterpret some of Bian's equations.
4. **The brain mask matters as much as the method.** A realistic skull strip costs ~25 Dice points on CSF,
   far more than the differences between methods. The ranking of the methods stays the same.

---

## Where to look first

1. `results/comparison/dice_mean.png`: the main result (all methods, both stages).
2. `results/comparison/robustness_std.png`: the robustness result.
3. `results/stage1/figures/test_1.png`: what the segmentations actually look like.
4. `seg/em.py`: how the three methods work (about 170 lines, heavily commented).
