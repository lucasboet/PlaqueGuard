"""
make_figures.py  --  Midterm figures for Parts 4-5 (baseline A results and error analysis).

Reads:
  - summary_A_v2_cosine.csv : one row per fold (FPR at recall 90%, overall / hard / easy)
  - false_positives.csv     : one row per false positive, with its visual cause

Writes three PNGs to --out_dir:
  1. fpr_by_fold.png   : FPR at recall 90% per fold, hard vs easy negatives
  2. fp_by_cause.png   : number of false positives per visual cause
  3. fp_by_slide.png   : slides with the most false positives

Run from PlaqueGuard/:
  python scripts/make_figures.py \
      --summary_csv ../outputs/baseline/summary_A_v2_cosine.csv \
      --fp_csv ../outputs/baseline/false_positives/false_positives.csv \
      --out_dir ../outputs/figures/midterm
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Palette (light mode, validated reference palette): slot 1 blue, slot 2 orange.
HARD = "#257de0"
EASY = "#f47230"
SINGLE = "#257de0"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

CAUSE_NAMES = {
    "cored_like": "Looks like a cored / dense plaque",
    "cut_by_edge": "Plaque cut by the tile edge",
    "diffuse_faint": "Diffuse, granular or faint deposit",
    "ring_or_tissue_edge": "Ring, hole, cell or tissue edge",
    "artifact": "Artifact (fibers, folds, blur, brown background)",
}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})


def set_title(fig, text):
    # Title aligned to the figure's left edge (not the axes), so long labels never push it off-screen.
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold")


def style_axis(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_fpr_by_fold(summary: pd.DataFrame, out: str):
    s = summary.sort_values("fold")
    x = range(len(s))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    hard = s["fpr_at_recall90_hard"] * 100
    easy = s["fpr_at_recall90_easy"] * 100
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], hard, w, color=HARD, label="Hard negatives")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], easy, w, color=EASY, label="Easy negatives")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08,
                    f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Fold {f}" for f in s["fold"]])
    ax.set_ylabel("False positive rate at 90% recall (%)")
    overall = s["fpr_at_recall90"] * 100
    set_title(fig, f"Hard negatives cause most errors (overall FPR {overall.mean():.1f}% ± {overall.std():.1f}%)")
    style_axis(ax, "y")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_fp_by_cause(fp: pd.DataFrame, out: str):
    counts = fp["cause"].value_counts()
    total = counts.sum()
    counts = counts.sort_values()
    labels = [CAUSE_NAMES.get(c, c) for c in counts.index]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, counts.values, color=SINGLE, height=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2,
                f"{v} ({v / total:.0%})", va="center", fontsize=10, color=TEXT)
    ax.set_xlabel("Number of false positives")
    set_title(fig, f"About half of the {total} false positives contain a plaque or part of one")
    ax.set_xlim(0, counts.max() * 1.25)
    style_axis(ax, "x")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_fp_by_slide(fp: pd.DataFrame, out: str, top: int = 8):
    per_slide = fp.groupby(["slide", "fold"]).size().reset_index(name="n_fp")
    per_slide = per_slide.sort_values("n_fp", ascending=False)
    total = per_slide["n_fp"].sum()
    head = per_slide.head(top).iloc[::-1]
    share = head["n_fp"].sum() / total
    labels = [f"{r.slide} (fold {r.fold})" for r in head.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(labels, head["n_fp"], color=SINGLE, height=0.6)
    for b, v in zip(bars, head["n_fp"]):
        ax.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2, str(v),
                va="center", fontsize=10, color=TEXT)
    ax.set_xlabel("Number of false positives")
    set_title(fig, f"{top} slides hold {share:.0%} of all false positives ({head['n_fp'].sum()} of {total})")
    ax.set_xlim(0, head["n_fp"].max() * 1.15)
    style_axis(ax, "x")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", required=True)
    ap.add_argument("--fp_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    summary = pd.read_csv(a.summary_csv)
    fp = pd.read_csv(a.fp_csv)
    print(f"Folds in summary: {len(summary)} | false positives: {len(fp)}")
    missing = fp["cause"].isna().sum()
    if missing:
        print(f"WARNING: {missing} false positives have no cause")

    fig_fpr_by_fold(summary, os.path.join(a.out_dir, "fpr_by_fold.png"))
    fig_fp_by_cause(fp, os.path.join(a.out_dir, "fp_by_cause.png"))
    fig_fp_by_slide(fp, os.path.join(a.out_dir, "fp_by_slide.png"))
    print(f"Done: 3 figures in {a.out_dir}")


if __name__ == "__main__":
    main()
