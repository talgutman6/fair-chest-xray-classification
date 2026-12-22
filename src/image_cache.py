"""
image_cache.py - pack the 224x224 PNGs into one uint8 array on local disk, for fast data loading.

Why: a Kaggle GPU session has only 4 CPU cores, and the input folder is a network mount. Opening
and decoding ~100k small PNGs every epoch can leave the GPU waiting. The cache is decoded once per
session, then every training process maps the same file (np.load mmap_mode='r'),
so the operating system keeps it in RAM once, however many runs and workers read it.
The pixel values are exactly the PNG values: the cache changes speed only, never results.

Reading uses many threads (default 64), not one process per core: on the Kaggle input mount each
file takes ~0.1 s to arrive but ~1 ms to decode, so the time is spent waiting, and waiting threads
cost no CPU. With 4 processes a Kaggle session read only ~30 images/s (74,702 images in 42 min).
OpenCV releases Python's lock while it reads and decodes, so the threads really run in parallel.

Files written to <cache_dir>:
  images_uint8.npy   N x 224 x 224 uint8, one row per image
  names.txt          the file name of each row (the 'path_preproc' value of the split CSVs)

Usage:
  python src/image_cache.py --img-dir data/NIH/preproc_224x224 --cache-dir cache        # all PNGs
  python src/image_cache.py ... --csv splits/test.csv --csv splits/seed0/f43/train.csv  # only these
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

SIZE = 224
ARRAY, NAMES = "images_uint8.npy", "names.txt"


def _read(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:                       # same safety rule as NIHDataset: first channel
        img = img[..., 0]
    if img.shape != (SIZE, SIZE) or img.dtype != np.uint8:
        raise ValueError(f"{path}: {img.shape} {img.dtype}, expected {SIZE}x{SIZE} uint8")
    return img


def is_complete(cache_dir):
    return os.path.exists(os.path.join(cache_dir, ARRAY)) and os.path.exists(os.path.join(cache_dir, NAMES))


def build_cache(img_dir, cache_dir, names=None, threads=64, chunk=2048):
    """Decode the PNGs (all of img_dir, or only `names`) into cache_dir. Returns the number of images.
    Writes to temporary names first, so an interrupted build is never mistaken for a complete one."""
    if names is None:
        names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    names = sorted(set(names))
    os.makedirs(cache_dir, exist_ok=True)
    tmp_arr = os.path.join(cache_dir, ARRAY + ".part")
    arr = np.lib.format.open_memmap(tmp_arr, mode="w+", dtype=np.uint8, shape=(len(names), SIZE, SIZE))
    t0 = time.time()
    paths = [os.path.join(img_dir, n) for n in names]
    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(paths), chunk):
            for i, img in enumerate(pool.map(_read, paths[start:start + chunk]), start):   # keeps the order
                arr[i] = img
            done = min(start + chunk, len(paths))
            el = time.time() - t0
            print(f"  cache {done}/{len(paths)} images  {el:.0f}s  ({done / max(el, 1e-9):.0f} images/s)", flush=True)
    arr.flush()
    del arr
    with open(os.path.join(cache_dir, NAMES + ".part"), "w") as f:
        f.write("\n".join(names) + "\n")
    os.replace(tmp_arr, os.path.join(cache_dir, ARRAY))
    os.replace(os.path.join(cache_dir, NAMES + ".part"), os.path.join(cache_dir, NAMES))
    print(f"cache: {len(names)} images, {len(names) * SIZE * SIZE / 1e9:.2f} GB -> {cache_dir} "
          f"in {time.time() - t0:.0f}s", flush=True)
    return len(names)


def names_from_csvs(csv_files):
    names = set()
    for c in csv_files:
        names.update(pd.read_csv(c, usecols=["path_preproc"])["path_preproc"])
    return sorted(names)


class ImageCache:
    """Read access to a built cache. Picklable and cheap to send to DataLoader workers: the array is
    opened lazily in each process, and only the small name -> row index travels with the object."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, NAMES)) as f:
            self.row = {n: i for i, n in enumerate(f.read().split())}
        self._arr = None

    def rows_for(self, names):
        missing = [n for n in names if n not in self.row]
        if missing:
            raise KeyError(f"{len(missing)} images are not in the cache {self.cache_dir}, e.g. {missing[:3]}")
        return np.array([self.row[n] for n in names], dtype=np.int64)

    def get(self, r):
        if self._arr is None:
            self._arr = np.load(os.path.join(self.cache_dir, ARRAY), mmap_mode="r")
        return self._arr[r]

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_arr"] = None
        return state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--csv", action="append", default=None, help="only the images of these CSVs (repeatable)")
    ap.add_argument("--threads", type=int, default=64, help="files read at the same time")
    a = ap.parse_args()
    names = names_from_csvs(a.csv) if a.csv else None
    build_cache(a.img_dir, a.cache_dir, names, a.threads)


if __name__ == "__main__":
    main()
