"""
resize_images.py - one-off offline resize of the NIH images to 224x224 uint8 PNG.

Same idea as the preprocessing cell in chexploration/notebooks/chexpert.sample.ipynb
(resize once, save to 'preproc_224x224/', train from the small files), but with OpenCV
(INTER_AREA, much faster than skimage) and multiprocessing.

The NIH zip files unpack to images_001/images/*.png ... images_012/images/*.png;
this script searches the input folder recursively, so any layout works.
A few NIH images are RGBA - reading as grayscale handles them.

Usage:  python resize_images.py --src /data/NIH --dst /data/NIH/preproc_224x224 --workers 8
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2

SIZE = 224


def work(args):
    src, dst = args
    if os.path.exists(dst):
        return 0
    img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return f"cannot read {src}"
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, img)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = glob.glob(os.path.join(a.src, "**", "*.png"), recursive=True)
    files = [f for f in files if os.path.abspath(os.path.dirname(f)) != os.path.abspath(a.dst)]
    jobs = [(f, os.path.join(a.dst, os.path.basename(f))) for f in files]
    with Pool(a.workers) as p:
        res = p.map(work, jobs, chunksize=256)
    errors = [r for r in res if isinstance(r, str)]
    print(f"found {len(files)} images, resized {sum(r == 1 for r in res)}, errors {len(errors)}")
    for e in errors[:20]:
        print(e)


if __name__ == "__main__":
    main()
