"""Fill the `cause` column of false_positives.csv from fp_causes.csv and print counts.

Causes are a visual-similarity proposal (not a diagnosis); see the notes in the project docs.

Usage (from PlaqueGuard/scripts):
  python3 merge_fp_causes.py --fp_csv ../outputs/baseline/false_positives/false_positives.csv \
                             --causes_csv ../outputs/baseline/false_positives/fp_causes.csv
"""
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp_csv", required=True)
    ap.add_argument("--causes_csv", required=True)
    args = ap.parse_args()

    fp = pd.read_csv(args.fp_csv)
    causes = pd.read_csv(args.causes_csv)
    assert causes.fp_id.is_unique, "duplicate fp_id in causes file"
    unknown = set(causes.fp_id) - set(fp.fp_id)
    missing = set(fp.fp_id) - set(causes.fp_id)
    if unknown or missing:
        raise SystemExit(f"fp_id mismatch. Only in causes: {sorted(unknown)[:5]}  Missing in causes: {sorted(missing)[:5]}")

    fp = fp.drop(columns=["cause"], errors="ignore").merge(causes, on="fp_id", how="left")
    fp.to_csv(args.fp_csv, index=False)

    print("FP by cause:")
    print(fp.cause.value_counts().to_string())
    print("\nFP by fold and cause:")
    print(pd.crosstab(fp.fold, fp.cause).to_string())
    print("\nFP by cause and neg_type:")
    print(pd.crosstab(fp.cause, fp.neg_type).to_string())


if __name__ == "__main__":
    main()
