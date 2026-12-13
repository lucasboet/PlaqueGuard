# PlaqueGuard: Synthetic Hard Negatives for Amyloid-β Plaque Detection

Generating realistic "look-alike" tiles (Stable Diffusion 1.5 + LoRA + inpainting) to reduce the false positives of a cored amyloid-β plaque classifier, especially when real hard negatives are scarce.

> **Status (midterm, December 2026):** data split, exploratory analysis and **baseline A (real data only)** are done, together with an error analysis and a first test of the generator. Training with synthetic hard negatives (condition D), the control conditions and the scarcity ablation are the next steps.

---

## 1. Motivation

Alzheimer's neuropathology relies on manual, semi-quantitative scoring of amyloid-β plaques on immunohistochemistry (IHC) slides (for example CERAD). Manual scoring is slow and varies between raters and labs. Automatic analysis could make large studies scalable and reproducible.

**Why cored plaques.** We focus on cored plaques (dense center) and leave out diffuse plaques and cerebral amyloid angiopathy (CAA, amyloid in vessel walls). Cored plaques are a close proxy of the neuritic plaques that CERAD counts (our stain shows only amyloid, so neuritic damage cannot be seen directly; proxy, not identical). CERAD does not count diffuse plaques, and CAA is a different problem. Restricting to cored also keeps the task clean: cored yes / no.

**What exists.**

- **Tang et al. 2019** is our base: a tile classifier and the public dataset we use.
- **Scalco et al. 2024** reuses Tang's classifier to quantify deposits in 131 slides; it does not change the training data.
- **Huang et al. 2024** (MICCAI) shows that hard-negative mining helps whole-slide classification in pathology, but it can only select among negatives that already exist.
- **Zhou et al. 2025** (DADA, MICCAI) generates synthetic hard false positives with diffusion and inpainting, guided by the detector, for polyp detection in colonoscopy. It is the closest method precedent, in another domain and task.

As far as we could survey, synthetic hard negatives have not been applied to amyloid-β plaques, and no study measures how much they help when real hard negatives are scarce. We do not claim that generating hard negatives is new in general.

## 2. Problem statement

Given 256×256 px IHC tiles, train a classifier that identifies **cored** amyloid-β plaques with fewer false positives, measured as the **false-positive rate at 90% recall** on real tiles from unseen slides. This is tile-level classification, not object detection.

- **Input:** IHC tile, 256×256 px, 20x.
- **Output:** tile-level score, cored plaque yes / no. This is not a diagnosis of Alzheimer's.
- **Constraints:** the generator is trained only on training slides; synthetic data is used only in training; evaluation uses real tiles from unseen slides; diffuse plaques are kept out of training and of the main metric.

## 3. Visual abstract

```mermaid
flowchart LR
  A[1. Prepare data<br/>split by slide] --> B[2. Fine-tune generator<br/>SD 1.5 + LoRA]
  B --> C[3. Generate<br/>inpainting on negative tiles]
  C --> D[4. Quality control<br/>review + filter]
  D --> E[5. Train classifier<br/>conditions A-D]
  E --> F[6. Evaluate<br/>real tiles, unseen slides]
```

## 4. Dataset

- **Tang et al. 2019**, amyloid-β IHC tiles (4G8 antibody), Zenodo [10.5281/zenodo.1470797](https://doi.org/10.5281/zenodo.1470797), license **CC BY 4.0**. 256×256 px tiles at 20x, centered on plaque candidates, labeled by one neuropathologist. Tiles are already Reinhard color-normalized by the authors.
- Splits provided by the authors: train 61,370 tiles (29 slides), validation 8,630 (4 slides), hold-out 10,873 (10 slides). No slide is shared between splits (verified).
- Labels are fractional values, not 0/1. Working rule: a label is present when its value is > 0.
- **Task subset (train + validation, 33 slides): 11,844 tiles.**
  - Positive: `cored > 0` → 3,559 tiles.
  - Clean negative: `negative > 0`, no cored / diffuse / CAA, no `flag` / `notsure`. Split into **hard** (candidates proposed by Tang's detector and rejected by the expert) → 4,315, and **easy** (random background, filename `neg_`) → 3,970.
  - Everything else (diffuse-only, CAA-only, doubtful tiles) is excluded.
- **Our split:** the 33 development slides are divided into **5 folds by slide** (each slide in one fold only), balancing positives, hard and easy negatives. Tang's hold-out (10 slides: 204 positives, 203 hard negatives, 0 easy) is kept untouched as the final test.
- Main EDA findings: 5 slides hold 63% of the hard negatives (one slide, NA4471, holds 29%); 30% of hard negatives have almost no brown stain; 29% of positives have a `cored` value below 1.

The dataset is **not** included in this repository. Please download `Tiles.zip` from Zenodo and cite Tang et al. 2019 (*Nat Commun*).

## 5. Augmentation and generation

- **Generator:** Stable Diffusion 1.5 fine-tuned with LoRA on real hard negatives from training slides only (at most 12 tiles per slide).
- **Inpainting:** a look-alike is painted inside a region of a real negative tile; the label stays negative.
- **Quality control:** review of a sample and filtering of tiles that look like real plaques (design under discussion).
- **Classic augmentation** (flips, rotations, color jitter) is used as a separate control condition (B).

**First generator test (smoke test):** a LoRA trained on 279 hard-negative tiles (500 steps, about 13 minutes on a free Colab T4).
- Full-tile text-to-image: easy to tell apart from real tiles (darker, mesh-like texture, no tissue borders) → discarded.
- Inpainting on real tiles: the outside stays visually the same and stain and texture look realistic → chosen as the main method. In 2 of 6 tests the repainted region looked plaque-like, so quality control is mandatory.
- Next: a larger test (50-100 tiles, variable masks, several seeds), measured with the baseline classifier.

## 6. Models and training conditions

The classifier is the same in every condition (ResNet18), so any difference comes from the training data.

| Condition | Training data | Role |
|---|---|---|
| A | Real only | Baseline (done) |
| B | A + classic augmentation | Control: cheap variety |
| C | A + easy synthetic | Control: "more data" vs. "harder data" |
| D | A + synthetic hard negatives | Our method |

Ablation: keep 5, 10, 25 and 100% of the real hard negatives.

## 7. Baseline A: training setup

| Item | Value |
|---|---|
| Model | ResNet18 pretrained on ImageNet, full fine-tuning, 1 output (logit) |
| Input | 256×256 RGB tile, ImageNet mean/std normalization, no augmentation |
| Loss / optimizer | BCEWithLogitsLoss / Adam, learning rate 1e-4, cosine schedule to 0 |
| Epochs / batch / seed | 8 (fixed, last epoch reported) / 64 / 42 |
| Precision / hardware | Mixed precision (AMP) / Google Colab T4, about 5 minutes per fold |
| Validation | 5 folds by slide; an `assert` checks that no slide is in train and validation at once |

## 8. Metrics

- **Primary:** false-positive rate (FPR) at 90% recall, on real tiles from unseen slides, reported overall and separately for hard and easy negatives. The 90% recall is an operating point, not a target.
- **Supporting:** AUROC and AUPRC. Accuracy is not used because of class imbalance.
- **Uncertainty:** mean and spread over the 5 folds; bootstrap 95% confidence intervals (over tiles); more seeds planned.
- **Trivial references:** random scores and a one-number color rule (share of brown pixels).
- **Secondary (planned):** fraction of diffuse-only tiles predicted as cored, with the threshold fixed at 90% recall.
- **Success criteria (fixed before running D):** D has a lower false-positive rate at 90% recall than both A and C. Because results vary a lot between folds, a paired comparison per fold is being considered. We report the size of the gap; a null result will also be reported.

## 9. Results so far (validation folds, not the hold-out)

| Model | FPR at 90% recall (all clean negatives) | Hard negatives | Easy negatives | AUROC |
|---|---|---|---|---|
| Random scores (fold 0) | ~89% | | | 0.50 |
| Color rule only (no training) | 12.8% | 23.9% | 0.7% | |
| **Baseline A (ResNet18), mean ± SD over 5 folds** | **1.5% ± 1.1%** | **2.9%** | **0.4%** | 0.991 ± 0.006 |

- Errors come mostly from hard negatives (~7× more than easy ones), and vary a lot between folds (hard negatives: 0.5% to 6.2%).
- **Error analysis:** 123 false positives in total; 8 slides hold 67% of them. Grouped by visual cause (not a diagnosis): looks like a cored plaque 25%, plaque cut by the tile edge 25%, diffuse or faint deposit 22%, ring / hole / tissue edge 15%, artifact 12%.
- **Missed plaques:** recall is 74% for tiles with `cored < 0.25` vs. 93% for `cored ≥ 1`; weak labels explain part of the missed plaques, but almost half of them have strong labels.
- Limitations: one seed; bootstrap over tiles, not slides; validation numbers only. The hold-out will be used once, at the end.

## 10. How to reproduce

Expected local layout (data and heavy outputs stay outside the repository):

```
GenAI Project/
├── PlaqueGuard/          # this repository
├── data/tang_tiles/      # Tiles.zip from Zenodo, unzipped (train/, validation/, hold-out/ + CSVs)
├── data/splits/          # output of make_split.py
└── outputs/              # training results, figures
```

From `PlaqueGuard/`:

```bash
# 1. Slide-level 5-fold split
python3 scripts/make_split.py --train_csv ../data/tang_tiles/train.csv --val_csv ../data/tang_tiles/validation.csv --holdout_csv ../data/tang_tiles/hold-out.csv --out_dir ../data/splits

# 2. Pack the development tiles for Colab (no hold-out)
python3 scripts/make_colab_zip.py

# 3. In Colab (T4 GPU): open notebooks/train_baseline.ipynb, upload colab_data.zip,
#    set VAL_FOLD (0-4) and run all cells; save each results zip to ../outputs/baseline/

# 4. Summary table of the 5 folds
python3 scripts/summarize_results.py

# 5. False-positive analysis and causes
python3 scripts/analyze_false_positives.py --results_dir ../outputs/baseline --tiles_root ../data/tang_tiles --dataset_csv splits/dataset.csv --out_dir ../outputs/baseline/false_positives
python3 scripts/merge_fp_causes.py --fp_csv ../outputs/baseline/false_positives/false_positives.csv --causes_csv results/baseline_A/false_positives/fp_causes.csv

# 6. Midterm figures
python3 scripts/make_figures.py --summary_csv results/baseline_A/summary_A_v2_cosine.csv --fp_csv ../outputs/baseline/false_positives/false_positives.csv --out_dir ../outputs/figures/midterm
python3 scripts/make_examples_mosaic.py --results_dir ../outputs/baseline --fp_csv ../outputs/baseline/false_positives/false_positives.csv --tiles_root ../data/tang_tiles --out ../outputs/figures/midterm/examples_mosaic.png
```

`fp_causes.csv` holds the visual cause assigned to each false positive by the team (manual step).

## 11. Repository structure

```
.
├── README.md
├── LICENSE
├── notebooks/
│   └── train_baseline.ipynb        # baseline A training and evaluation (Colab)
├── scripts/
│   ├── make_split.py               # slide-level 5-fold split -> dataset.csv, fold_summary.csv
│   ├── make_colab_zip.py           # packs the development tiles for Colab
│   ├── summarize_results.py        # per-fold metrics -> summary table
│   ├── analyze_false_positives.py  # collects false positives, mosaics, per-slide tables
│   ├── merge_fp_causes.py          # adds the visual cause to each false positive
│   ├── make_figures.py             # midterm charts (FPR by fold, by cause, by slide)
│   └── make_examples_mosaic.py     # real inputs/outputs: TP, FN, TN, FP examples
├── splits/
│   ├── dataset.csv                 # task tiles with label, negative type and fold
│   └── fold_summary.csv            # counts per fold
├── results/
│   └── baseline_A/
│       ├── summary_A_v2_cosine.csv # per-fold metrics of baseline A
│       └── false_positives/
│           └── fp_causes.csv       # visual cause of each false positive
└── slides/                         # proposal slides (PPT and PDF)
```

## 12. Team members

- Lucas Boet
- Yerus Kanaw
- Yuval David

---

**References**

- Tang, Z. et al. (2019). Interpretable classification of Alzheimer's disease pathologies with a convolutional neural network pipeline. *Nature Communications* 10, 2173. Dataset: Zenodo 10.5281/zenodo.1470797 (CC BY 4.0).
- Scalco, R. et al. (2024). Machine learning quantification of Amyloid-β deposits in the temporal lobe of 131 brain bank cases. *Acta Neuropathologica Communications* 12, 134.
- Huang, W. et al. (2024). Hard Negative Sample Mining for Whole Slide Image Classification. MICCAI 2024.
- Zhou, Q. et al. (2025). Targeted False Positive Synthesis via Detector-guided Adversarial Diffusion Attacker for Robust Polyp Detection. MICCAI 2025.
- Mirra, S. S. et al. (1994). CERAD neuropathology protocol.
