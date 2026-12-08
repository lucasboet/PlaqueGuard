"""
summarize_results.py  --  One table with the results of all folds of a condition.

Reads metrics.json straight from the result zips that Colab downloads
(A_fold0_seed42.zip, A_fold1_seed42.zip, ...), without unzipping them.
Only runs with the given version are used (default: v2_cosine), so the v1
record (constant learning rate) does not get mixed in.

Run from PlaqueGuard/:
  python3 scripts/summarize_results.py
"""
import argparse
import glob
import json
import os
import zipfile

import pandas as pd

METRICS = ["fpr_at_recall90", "fpr_at_recall90_hard", "fpr_at_recall90_easy", "auroc", "auprc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="../outputs/baseline")
    ap.add_argument("--condition", default="A")
    ap.add_argument("--version", default="v2_cosine")
    a = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(a.results_dir, f"{a.condition}_fold*_seed*.zip"))):
        with zipfile.ZipFile(path) as zf:
            if "metrics.json" not in zf.namelist():
                continue
            m = json.loads(zf.read("metrics.json"))
        cfg = m["config"]
        if cfg.get("version", "v1") != a.version:
            print(f"Skipping {os.path.basename(path)} (version {cfg.get('version', 'v1')})")
            continue
        row = {"fold": cfg["val_fold"], "seed": cfg["seed"], "n_val": cfg["n_val"]}
        row.update({k: m["final"][k] for k in METRICS})
        lo, hi = m["ci95"]["fpr_at_recall90"]
        row["fpr_ci95"] = f"{lo:.3f}-{hi:.3f}"
        rows.append(row)

    if not rows:
        raise SystemExit(f"No results found in {a.results_dir} for {a.condition} / {a.version}")

    df = pd.DataFrame(rows).sort_values(["fold", "seed"]).reset_index(drop=True)
    pd.set_option("display.width", 200)
    print(f"\n=== Condition {a.condition} ({a.version}): per fold ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Mean and standard deviation ACROSS FOLDS: the spread says how much the
    # result depends on which slides are left out (e.g. fold 1 has NA4471).
    summ = df[METRICS].agg(["mean", "std", "min", "max"]).T
    print(f"\n=== Condition {a.condition}: across {df['fold'].nunique()} folds ===")
    print(summ.to_string(float_format=lambda x: f"{x:.3f}"))

    missing = sorted(set(range(5)) - set(df["fold"]))
    if missing:
        print(f"\nWARNING: folds without results yet: {missing}")

    out = os.path.join(a.results_dir, f"summary_{a.condition}_{a.version}.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
