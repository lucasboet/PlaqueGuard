"""
make_examples_mosaic.py  --  Midterm figure: real model inputs and outputs (successes and errors).

For baseline A (5 folds, seed 42) it builds ONE image with 4 rows:
  TP  : cored tiles the model detects          (label 1, score >= threshold)
  FN  : cored tiles the model misses           (label 1, score <  threshold)
  TN  : hard negatives correctly rejected      (label 0, hard, score < threshold)
  FP  : negatives the model calls "plaque"     (label 0, score >= threshold)
Each tile shows its score, fold and (for FP) the visual cause.

Threshold per fold = the recall-90% threshold already stored in false_positives.csv
(same rule as the training notebook), so the counts match the reported FPR.
Tiles are drawn AT RANDOM within each row (fixed seed), not hand-picked, to avoid
cherry-picking. Change --seed to draw a different sample.

Run from PlaqueGuard/:
  python scripts/make_examples_mosaic.py \
      --results_dir ../outputs/baseline \
      --fp_csv ../outputs/baseline/false_positives/false_positives.csv \
      --tiles_root ../data/tang_tiles \
      --out ../outputs/figures/midterm/examples_mosaic.png
"""
import argparse
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

N_FOLDS = 5
ROWS = [
    ("TP", "Cored plaque,\ndetected"),
    ("FN", "Cored plaque,\nmissed"),
    ("TN", "Hard negative,\ncorrectly rejected"),
    ("FP", "Negative called\n\"plaque\" (error)"),
]
CAUSE_SHORT = {
    "cored_like": "looks cored",
    "cut_by_edge": "cut by edge",
    "diffuse_faint": "diffuse/faint",
    "ring_or_tissue_edge": "ring/tissue edge",
    "artifact": "artifact",
}
OK = "#008a17"     # green: correct
ERR = "#ec4647"    # red: error
TEXT = "#191919"


def load_predictions(results_dir: str) -> pd.DataFrame:
    """Reads val_predictions.csv straight from each fold's zip (v2 runs, seed 42)."""
    parts = []
    for f in range(N_FOLDS):
        zpath = os.path.join(results_dir, f"A_fold{f}_seed42.zip")
        with zipfile.ZipFile(zpath) as z, z.open("val_predictions.csv") as fh:
            parts.append(pd.read_csv(fh))
    return pd.concat(parts, ignore_index=True)


def tile_path(tiles_root: str, row) -> str:
    # Tang's folders: <tiles_root>/<train|validation>/<slide>/<file>.jpg
    return os.path.join(tiles_root, row.source, row.imagename)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--fp_csv", required=True)
    ap.add_argument("--tiles_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_row", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    pred = load_predictions(a.results_dir)
    fp_table = pd.read_csv(a.fp_csv)
    thr = fp_table.groupby("fold")["threshold"].first()
    if len(thr) < N_FOLDS:
        raise SystemExit(f"Threshold found for only {len(thr)} folds in {a.fp_csv}")
    pred["threshold"] = pred["fold"].map(thr)
    above = pred["score"] >= pred["threshold"]

    groups = {
        "TP": pred[(pred["label"] == 1) & above],
        "FN": pred[(pred["label"] == 1) & ~above],
        "TN": pred[(pred["label"] == 0) & (pred["neg_type"] == "hard") & ~above],
        "FP": pred[(pred["label"] == 0) & above],
    }
    # Sanity checks against the numbers we already reported.
    n_pos = (pred["label"] == 1).sum()
    print(f"Tiles: {len(pred)} | positives: {n_pos} | negatives: {(pred['label'] == 0).sum()}")
    for k, g in groups.items():
        print(f"  {k}: {len(g)}")
    print(f"Recall check: {len(groups['TP']) / n_pos:.3f} (expected ~0.90)")
    print(f"FP check: {len(groups['FP'])} (expected {len(fp_table)})")

    cause_of = dict(zip(fp_table["imagename"], fp_table["cause"]))
    n = a.per_row
    fig, axes = plt.subplots(len(ROWS), n, figsize=(2.1 * n + 1.6, 2.45 * len(ROWS)))
    for r, (key, title) in enumerate(ROWS):
        sample = groups[key].sample(n=min(n, len(groups[key])), random_state=a.seed)
        correct = key in ("TP", "TN")
        for c in range(n):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(sample):
                ax.axis("off")
                continue
            row = sample.iloc[c]
            p = tile_path(a.tiles_root, row)
            if os.path.exists(p):
                ax.imshow(Image.open(p).convert("RGB"))
            else:
                ax.text(0.5, 0.5, "file not found", ha="center", va="center", fontsize=8)
                print(f"WARNING: missing {p}")
            for s in ax.spines.values():
                s.set_edgecolor(OK if correct else ERR)
                s.set_linewidth(3)
            caption = f"score {row.score:.2f} · fold {row.fold}"
            if key == "FP":
                caption += f"\n{CAUSE_SHORT.get(cause_of.get(row.imagename), '?')}"
            else:
                caption += "\n "  # keeps all rows the same height
            ax.set_xlabel(caption, fontsize=8.5, color=TEXT)
        axes[r, 0].set_ylabel(title, fontsize=10, color=OK if correct else ERR,
                              fontweight="bold", rotation=0, ha="right", va="center", labelpad=12)
    fig.suptitle("Baseline A: real inputs and outputs (random sample per row; green = correct, red = error)",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170)
    print(f"Done: {a.out}")


if __name__ == "__main__":
    main()
