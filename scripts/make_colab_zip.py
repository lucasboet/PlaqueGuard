"""
make_colab_zip.py  --  Packs the tiles used by the baseline into one zip for Colab.

Why: Colab cannot see your laptop's files, and mounting Drive failed in the
smoke test. So we upload a single zip by hand.

What goes in:
  - only the dev tiles (folds 0-4) listed in splits/dataset.csv
    (the hold-out, fold -1, stays OUT on purpose: it cannot be touched by accident)
  - dev_dataset.csv: the same rows, with a 'path' column relative to the zip root

Zip layout:
  dev_dataset.csv
  tiles/<SLIDE>/<file>.jpg

Run from PlaqueGuard/:
  python3 scripts/make_colab_zip.py
"""
import argparse
import os
import zipfile

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_csv", default="splits/dataset.csv")
    ap.add_argument("--tiles_root", default="../data/tang_tiles")
    ap.add_argument("--out_zip", default="../outputs/baseline/colab_data.zip")
    a = ap.parse_args()

    df = pd.read_csv(a.dataset_csv)
    dev = df[df["fold"] >= 0].copy()  # folds 0-4 only; -1 (hold-out) excluded
    print(f"Dev tiles: {len(dev)}  |  hold-out tiles left out: {(df['fold'] == -1).sum()}")

    # Where each tile lives on disk: <tiles_root>/<source>/<imagename>
    # source is 'train' or 'validation' (Tang's original folders)
    dev["src_path"] = [
        os.path.join(a.tiles_root, src, name) for src, name in zip(dev["source"], dev["imagename"])
    ]
    missing = [p for p in dev["src_path"] if not os.path.isfile(p)]
    if missing:
        print(f"ERROR: {len(missing)} files not found. First ones:")
        for p in missing[:5]:
            print("  ", p)
        raise SystemExit(1)
    print("All files found.")

    # Path inside the zip (same for train and validation: the slide folder is unique)
    dev["path"] = "tiles/" + dev["imagename"]
    assert dev["path"].is_unique, "Two tiles would end up with the same path in the zip"

    os.makedirs(os.path.dirname(a.out_zip), exist_ok=True)
    # ZIP_STORED = no compression: JPGs are already compressed, so compressing
    # again would only make it slower without making it smaller.
    with zipfile.ZipFile(a.out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, (src, dst) in enumerate(zip(dev["src_path"], dev["path"]), 1):
            zf.write(src, dst)
            if i % 2000 == 0:
                print(f"  {i}/{len(dev)} tiles added")
        cols = ["path", "imagename", "slide", "label", "neg_type", "source", "fold"]
        zf.writestr("dev_dataset.csv", dev[cols].to_csv(index=False))

    size_mb = os.path.getsize(a.out_zip) / 1e6
    print(f"Done: {a.out_zip}  ({size_mb:.0f} MB)")
    print("\nPer fold (label 1 = cored, 0 = clean negative):")
    print(pd.crosstab(dev["fold"], dev["label"]))


if __name__ == "__main__":
    main()
