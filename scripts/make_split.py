"""
make_split.py  --  Step 1 of the baseline: binary table + slide-level split.

What it does (in order):
 1. Reads Tang's train.csv and validation.csv and merges them (33 slides).
 2. Keeps only the tiles for the main task:
      positive = cored > 0
      negative = "pure and clean" = negative>0 and cored=diffuse=CAA=0 and flag=notsure=0
    Everything else (e.g. diffuse-only, CAA-only) is dropped.
 3. Marks each negative as easy (filename contains 'neg_') or hard (no 'neg_').
 4. Splits the SLIDES (not the tiles) into N folds, balancing positives, hard
    negatives and easy negatives EACH ONE separately. A whole slide lands in a
    single fold -> no leakage.
       - Greedy with a SQUARED cost: piling a lot of one column into one fold
         is penalized more than spreading it.
       - Repeated with many random slide orders (n_trials); we keep the split
         with the smallest sum of squared per-column deviations.
       Note: slide NA4471-02_AB alone has 29% of the hard negatives, so its
       fold will always have too many hard negatives. Unavoidable.
 5. Processes the hold-out separately, same labeling rule, fold = -1
    (not touched until the very end).
"""
import argparse
import os
import random

import numpy as np
import pandas as pd

LABEL_COLS = ["cored", "diffuse", "CAA", "negative", "flag", "notsure"]
COUNT_COLS = ["n_pos", "n_hard", "n_easy"]


def slide_of(imagename: str) -> str:
    # Confirmed on 8/12: the slide is the tile's folder ("<SLIDE>/<file>").
    return os.path.dirname(imagename)


def build_table(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df["slide"] = df["imagename"].map(slide_of)
    pos = df["cored"] > 0
    neg = (
        (df["negative"] > 0)
        & (df["cored"] == 0)
        & (df["diffuse"] == 0)
        & (df["CAA"] == 0)
        & (df["flag"] == 0)
        & (df["notsure"] == 0)
    )
    df = df[pos | neg].copy()
    df["label"] = (df["cored"] > 0).astype(int)  # 1 = cored, 0 = clean negative
    is_easy = df["imagename"].str.contains("/neg_", regex=False)
    df["neg_type"] = "positive"
    df.loc[df["label"] == 0, "neg_type"] = "hard"
    df.loc[(df["label"] == 0) & is_easy, "neg_type"] = "easy"
    df["source"] = source
    return df


def slide_stats(table: pd.DataFrame) -> pd.DataFrame:
    """One row per slide with its counts of positives / hard / easy negatives."""
    t = table.assign(
        n_pos=(table["neg_type"] == "positive").astype(int),
        n_hard=(table["neg_type"] == "hard").astype(int),
        n_easy=(table["neg_type"] == "easy").astype(int),
    )
    # sum() over selected columns: no groupby().apply -> no DeprecationWarning
    return t.groupby("slide")[COUNT_COLS].sum().reset_index()


def greedy_split(stats: pd.DataFrame, n_folds: int, order: list) -> np.ndarray:
    """Assigns slides (in the given order) to folds with a squared cost.

    load[f, k] = share of column k that fold f has so far (0..1).
    Ideal: every fold gets 1/n_folds of every column.
    Cost of putting a slide in fold f = sum over columns of (new share)^2.
    Squaring makes "one fold with a lot of hard negatives" expensive, which the
    old linear cost (plain sum) did not see.
    """
    counts = stats[COUNT_COLS].to_numpy(dtype=float)
    totals = counts.sum(axis=0)
    totals[totals == 0] = 1.0
    shares = counts / totals  # each slide's share of each column
    load = np.zeros((n_folds, len(COUNT_COLS)))
    n_slides = np.zeros(n_folds)
    fold_idx = np.empty(len(stats), dtype=int)
    for i in order:
        cost = ((load + shares[i]) ** 2).sum(axis=1) + 1e-6 * n_slides
        best = int(np.argmin(cost))
        fold_idx[i] = best
        load[best] += shares[i]
        n_slides[best] += 1
    return fold_idx


def relative_deviation(stats: pd.DataFrame, fold_idx: np.ndarray, n_folds: int) -> np.ndarray:
    """Matrix folds x columns: how far each fold is from the ideal, relative.
    +0.10 = 10% more than the ideal (1/n_folds of the column), -0.10 = 10% less."""
    counts = stats[COUNT_COLS].to_numpy(dtype=float)
    per_fold = np.zeros((n_folds, len(COUNT_COLS)))
    for i, f in enumerate(fold_idx):
        per_fold[f] += counts[i]
    ideal = counts.sum(axis=0) / n_folds
    ideal[ideal == 0] = 1.0
    return per_fold / ideal - 1


def imbalance(stats: pd.DataFrame, fold_idx: np.ndarray, n_folds: int) -> float:
    """Score used to pick the best split: SUM of squared deviations.
    Not the max: one huge slide (e.g. NA4471, 29% of all hard negatives) fixes
    the max no matter what, and then all splits would tie. The sum keeps
    rewarding a better balance in every other fold and column."""
    return float((relative_deviation(stats, fold_idx, n_folds) ** 2).sum())


def assign_folds(table: pd.DataFrame, n_folds: int, seed: int, n_trials: int) -> dict:
    stats = slide_stats(table)
    rng = random.Random(seed)
    idx = list(range(len(stats)))
    # Trial 0: heaviest slides first (classic greedy). Others: random orders.
    weight = (stats[COUNT_COLS] / stats[COUNT_COLS].sum().replace(0, 1)).sum(axis=1)
    best_folds, best_score = None, float("inf")
    for t in range(n_trials):
        if t == 0:
            order = sorted(idx, key=lambda i: -weight[i])
        else:
            order = idx[:]
            rng.shuffle(order)
        folds = greedy_split(stats, n_folds, order)
        if len(set(folds)) < n_folds:  # some fold ended up empty
            continue
        score = imbalance(stats, folds, n_folds)
        if score < best_score:
            best_folds, best_score = folds, score
    dev = relative_deviation(stats, best_folds, n_folds)
    print(f"Best split over {n_trials} trials (score = {best_score:.3f}). "
          f"Deviation from ideal per fold (pos / hard / easy):")
    for f in range(n_folds):
        print(f"  fold {f}: " + " / ".join(f"{x:+.0%}" for x in dev[f]))
    return dict(zip(stats["slide"], best_folds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--holdout_csv", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_trials", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr = pd.read_csv(a.train_csv)
    va = pd.read_csv(a.val_csv)
    print("Sample imagenames (check that the slide is the folder):")
    print(tr["imagename"].head(3).tolist())
    dev = pd.concat([build_table(tr, "train"), build_table(va, "validation")], ignore_index=True)
    print(f"Slides in train+val: {dev['slide'].nunique()} (expected: 33)")

    fold_of = assign_folds(dev, a.n_folds, a.seed, a.n_trials)
    dev["fold"] = dev["slide"].map(fold_of)

    parts = [dev]
    if a.holdout_csv:
        ho = build_table(pd.read_csv(a.holdout_csv), "holdout")
        ho["fold"] = -1  # -1 = final test, untouched until the end
        print(f"Slides in hold-out: {ho['slide'].nunique()} (expected: 10)")
        overlap = set(ho["slide"]) & set(dev["slide"])
        assert not overlap, f"Slides shared between dev and hold-out: {overlap}"
        parts.append(ho)

    out = pd.concat(parts, ignore_index=True)
    cols = ["imagename", "slide", "label", "neg_type", "source", "fold"] + LABEL_COLS
    out[cols].to_csv(os.path.join(a.out_dir, "dataset.csv"), index=False)

    # anti-leakage check: each slide in exactly one fold
    assert (out.groupby("slide")["fold"].nunique() == 1).all(), "A slide landed in more than one fold"

    summ = out.assign(
        positives=(out["neg_type"] == "positive").astype(int),
        hard_neg=(out["neg_type"] == "hard").astype(int),
        easy_neg=(out["neg_type"] == "easy").astype(int),
    ).groupby("fold").agg(
        slides=("slide", "nunique"), positives=("positives", "sum"),
        hard_neg=("hard_neg", "sum"), easy_neg=("easy_neg", "sum"),
    )
    print("\nSummary per fold (-1 = hold-out):")
    print(summ)
    summ.to_csv(os.path.join(a.out_dir, "fold_summary.csv"))
    print(f"\nDone: {os.path.join(a.out_dir, 'dataset.csv')}")


if __name__ == "__main__":
    main()