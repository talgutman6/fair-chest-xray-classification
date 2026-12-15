"""
verify_preproc.py - check the output of resize_images.py against the split CSVs.

Checks:
  * every image referenced by any split CSV (test + all seeds / ratios) exists in --img-dir;
  * every resized file is a 224x224, single-channel, uint8 PNG that is not blank (std > 0);
  * reports the number of files (expected 112,120) and the total size.

Usage:  python verify_preproc.py --img-dir data/NIH/preproc_224x224 --splits splits
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2
import pandas as pd

SIZE = 224


def check(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return f"unreadable: {path}"
    if img.shape != (SIZE, SIZE) or img.dtype != "uint8":
        return f"bad shape/dtype {img.shape} {img.dtype}: {path}"
    if img.std() == 0:
        return f"blank image: {path}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.img_dir, "*.png")))
    names = {os.path.basename(f) for f in files}
    size_gb = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"{len(files)} PNG files in {a.img_dir} ({size_gb:.2f} GB)")

    csvs = sorted(glob.glob(os.path.join(a.splits, "**", "*.csv"), recursive=True))
    csvs = [c for c in csvs if not c.endswith("prevalence_report.csv")]
    missing_total = 0
    for c in csvs:
        need = set(pd.read_csv(c, usecols=["path_preproc"])["path_preproc"])
        missing = need - names
        missing_total += len(missing)
        if missing:
            print(f"  {c}: {len(missing)} missing, e.g. {sorted(missing)[:3]}")
    print(f"checked {len(csvs)} CSVs: {missing_total} missing images")

    with Pool(a.workers) as p:
        errors = [e for e in p.imap_unordered(check, files, chunksize=512) if e]
    print(f"content check: {len(errors)} bad files")
    for e in errors[:20]:
        print("  " + e)

    ok = missing_total == 0 and not errors and len(files) == 112120
    print("ALL IMAGE CHECKS PASSED" if ok else "IMAGE CHECKS FAILED")


if __name__ == "__main__":
    main()
