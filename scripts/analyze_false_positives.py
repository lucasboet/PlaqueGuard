"""
analyze_false_positives.py  --  Collects the baseline's false positives and prepares them for manual review.

A false positive (FP) = a clean negative tile whose score is >= the fold's recall-90% threshold.
It is the same rule the notebook uses to compute FPR at 90% recall, so the counts match.

Reads (without unzipping) the result zips of one condition: metrics.json + val_predictions.csv.
Only runs of the given version are used (default: v2_cosine).
The original labels (cored, diffuse, negative) are joined from splits/dataset.csv and printed
in the mosaic captions, so a tile that "looks like" the other class can be checked against its labels.

Writes to --out_dir:
  false_positives.csv        one row per FP, with empty 'cause' and 'notes' columns to fill in by hand
  fp_summary_by_slide.csv    how many FPs each slide has (are the errors concentrated?)
  mosaics/fp_fold<k>.jpg     the FPs of each fold, highest score first (labels = fp_id in the CSV)
  mosaics/ref_true_cored.jpg       reference: random cored tiles the model found
  mosaics/ref_rejected_hard.jpg    reference: random hard negatives the model correctly rejected

Run from PlaqueGuard/:
  python3 scripts/analyze_false_positives.py
"""
import argparse
import glob
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def load_results(results_dir, condition, version):
    """One DataFrame with the validation predictions of every fold, plus each fold's threshold."""
    parts = []
    for path in sorted(glob.glob(os.path.join(results_dir, f"{condition}_fold*_seed*.zip"))):
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            if "metrics.json" not in names or "val_predictions.csv" not in names:
                continue
            m = json.loads(zf.read("metrics.json"))
            if m["config"].get("version", "v1") != version:
                print(f"Skipping {os.path.basename(path)} (version {m['config'].get('version', 'v1')})")
                continue
            df = pd.read_csv(io.BytesIO(zf.read("val_predictions.csv")))
        df["threshold"] = m["final"]["threshold"]
        df["expected_fpr"] = m["final"]["fpr_at_recall90"]
        parts.append(df)
    if not parts:
        raise SystemExit(f"No results found in {results_dir} for {condition} / {version}")
    return pd.concat(parts, ignore_index=True)


def is_false_positive(df):
    # float32 on both sides: the notebook compared float32 scores, and the CSV text
    # round-trips exactly in float32 (not necessarily in float64).
    above = df["score"].astype("float32") >= df["threshold"].astype("float32")
    return (df["label"] == 0) & above


def make_mosaic(items, out_path, cols, tile_size, title):
    """items = list of (tile_path, line1, line2, line3). Draws a grid with three caption lines per tile."""
    try:
        font = ImageFont.load_default(size=13)
        font_title = ImageFont.load_default(size=18)
    except TypeError:  # old Pillow without the size argument
        font = font_title = ImageFont.load_default()
    cap_h, title_h, pad = 56, 34, 6
    rows = (len(items) + cols - 1) // cols
    cell_w, cell_h = tile_size + pad, tile_size + cap_h + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, title_h + rows * cell_h + pad), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill="black", font=font_title)
    for i, (path, line1, line2, line3) in enumerate(items):
        x = pad + (i % cols) * cell_w
        y = title_h + (i // cols) * cell_h
        canvas.paste(Image.open(path).convert("RGB").resize((tile_size, tile_size)), (x, y))
        draw.text((x, y + tile_size + 2), line1, fill="black", font=font)
        draw.text((x, y + tile_size + 20), line2[:28], fill=(90, 90, 90), font=font)
        draw.text((x, y + tile_size + 38), line3, fill=(30, 80, 160), font=font)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="../outputs/baseline")
    ap.add_argument("--tiles_root", default="../data/tang_tiles")
    ap.add_argument("--dataset_csv", default="splits/dataset.csv")
    ap.add_argument("--out_dir", default="../outputs/baseline/false_positives")
    ap.add_argument("--condition", default="A")
    ap.add_argument("--version", default="v2_cosine")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile_size", type=int, default=192)
    ap.add_argument("--n_reference", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = load_results(a.results_dir, a.condition, a.version)
    labels = pd.read_csv(a.dataset_csv, usecols=["imagename", "cored", "diffuse", "CAA", "negative"])
    df = df.merge(labels, on="imagename", how="left", validate="many_to_one")
    assert df["negative"].notna().all(), "Some tiles are missing from dataset_csv"
    df["is_fp"] = is_false_positive(df)
    df["tile_path"] = [os.path.join(a.tiles_root, s, n) for s, n in zip(df["source"], df["imagename"])]

    # Consistency check: our FP count must reproduce the FPR the notebook reported.
    print("\nFalse positives per fold (check: must match the FPR in summary_A):")
    for fold, g in df.groupby("fold"):
        neg = g[g["label"] == 0]
        fpr = g["is_fp"].sum() / len(neg)
        ok = "OK" if abs(fpr - g["expected_fpr"].iloc[0]) < 1e-9 else "MISMATCH"
        print(f"  fold {fold}: {int(g['is_fp'].sum()):3d} FPs of {len(neg)} negatives "
              f"(hard {int(((g['neg_type'] == 'hard') & g['is_fp']).sum())}, "
              f"easy {int(((g['neg_type'] == 'easy') & g['is_fp']).sum())}) "
              f"-> FPR {fpr:.4f} vs notebook {g['expected_fpr'].iloc[0]:.4f} [{ok}]")

    # The 'negative' column is numeric with hundreds of distinct values (not a small set of codes),
    # so we compare its distribution between false positives and correctly rejected hard negatives.
    hard = df[df["neg_type"] == "hard"]
    group = hard["is_fp"].map({True: "false positive", False: "rejected"})
    print("\n'negative' column of hard negatives, by group:")
    print(hard.groupby(group)["negative"].describe().round(3).to_string())
    print(f"Spearman correlation between 'negative' and the model score (hard negatives): "
          f"{hard['negative'].corr(hard['score'], method='spearman'):.3f}")
    pos = df[df["label"] == 1]
    print(f"\nPositives that also have diffuse > 0: {int((pos['diffuse'] > 0).sum())} of {len(pos)} "
          f"({(pos['diffuse'] > 0).mean():.1%})")

    fps = df[df["is_fp"]].sort_values(["fold", "score"], ascending=[True, False]).copy()
    fps["rank_in_fold"] = fps.groupby("fold").cumcount() + 1
    fps["fp_id"] = [f"f{f}_{r:02d}" for f, r in zip(fps["fold"], fps["rank_in_fold"])]
    print(f"Total false positives: {len(fps)}")

    missing = [p for p in fps["tile_path"] if not os.path.isfile(p)]
    if missing:
        print(f"ERROR: {len(missing)} tile files not found. First ones:")
        for p in missing[:5]:
            print("  ", p)
        raise SystemExit(1)

    os.makedirs(a.out_dir, exist_ok=True)
    out = fps[["fp_id", "fold", "rank_in_fold", "slide", "neg_type", "negative", "score", "threshold", "imagename"]].copy()
    out["cause"] = ""   # to fill in by hand after looking at the mosaics
    out["notes"] = ""
    out.to_csv(os.path.join(a.out_dir, "false_positives.csv"), index=False)

    # Are the errors concentrated in a few slides?
    neg_per_slide = df[df["label"] == 0].groupby("slide").size().rename("n_negatives")
    summ = fps.groupby("slide").agg(fold=("fold", "first"), n_fp=("fp_id", "size"),
                                    n_hard=("neg_type", lambda s: int((s == "hard").sum())))
    summ = summ.join(neg_per_slide)
    summ["fp_rate"] = summ["n_fp"] / summ["n_negatives"]
    summ = summ.sort_values("n_fp", ascending=False)
    summ.to_csv(os.path.join(a.out_dir, "fp_summary_by_slide.csv"))
    print("\nFalse positives by slide (top 8):")
    print(summ.head(8).to_string(float_format=lambda x: f"{x:.3f}"))

    # Mosaics: one per fold, plus two references to compare against.
    mdir = os.path.join(a.out_dir, "mosaics")
    for fold, g in fps.groupby("fold"):
        items = [(r.tile_path, f"{r.fp_id}  score {r.score:.3f}", f"{r.slide} [{r.neg_type}]",
                  f"negative={r.negative:.2f}") for r in g.itertuples()]
        make_mosaic(items, os.path.join(mdir, f"fp_fold{fold}.jpg"), a.cols, a.tile_size,
                    f"False positives, fold {fold} ({len(items)} tiles, highest score first)")

    thr = df["threshold"].astype("float32")
    found = df[(df["label"] == 1) & (df["score"].astype("float32") >= thr)].sample(a.n_reference, random_state=a.seed)
    rejected = df[(df["neg_type"] == "hard") & ~df["is_fp"]].sample(a.n_reference, random_state=a.seed)
    for name, frame, title, line3 in [
        ("ref_true_cored", found, "Reference: random cored tiles the model found",
         lambda r: f"cored={r.cored:.2f} diffuse={r.diffuse:.2f}"),
        ("ref_rejected_hard", rejected, "Reference: random hard negatives the model rejected",
         lambda r: f"negative={r.negative:.2f}"),
    ]:
        items = [(r.tile_path, f"score {r.score:.3f}", f"{r.slide} [{r.neg_type}]", line3(r))
                 for r in frame.itertuples()]
        make_mosaic(items, os.path.join(mdir, f"{name}.jpg"), a.cols, a.tile_size, title)

    print(f"\nDone. Output in {a.out_dir}")
    print("Next: look at the mosaics and fill the 'cause' column of false_positives.csv.")


if __name__ == "__main__":
    main()
