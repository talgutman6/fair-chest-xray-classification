"""
read_speed_test.py - how fast can a Kaggle session read the PNGs of the image dataset?

Runs as its own Kaggle notebook WITHOUT a GPU (no GPU quota), self-contained (no git clone):
  python kaggle/read_speed_test.py --user talgutman6 --push     # build kaggle/build/read-speed-test and push
  python kaggle/fetch.py talgutman6/read-speed-test             # or read the log on the notebook page

In the session it reads a different set of images for each setting (so no setting profits from files
another one already pulled), with 4 processes (the old way) and with 16 / 32 / 64 / 128 threads, and
prints images/s. The setting after which the speed stops rising is the one to use in image_cache.py.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time

SETTINGS = [("processes", 4), ("threads", 16), ("threads", 32), ("threads", 64), ("threads", 128)]
PER_SETTING = 3000
WARMUP = 300


def _read(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert img is not None and img.shape[:2] == (224, 224), path
    return int(img[0, 0])


def find_img_dir(root="/kaggle/input"):
    for d, _, files in os.walk(root):
        if "00000001_000.png" in files:
            return d
    sys.exit(f"no image folder under {root}: is the dataset attached?")


def run_in_session():
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import Pool
    img_dir = find_img_dir()
    names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    print(f"{len(names)} PNGs in {img_dir}; {os.cpu_count()} CPUs", flush=True)
    random.Random(0).shuffle(names)
    paths = [os.path.join(img_dir, n) for n in names]
    with ThreadPoolExecutor(16) as pool:                       # the first files of a session can be slower
        list(pool.map(_read, paths[:WARMUP]))
    results, start = [], WARMUP
    for kind, n in SETTINGS:
        batch = paths[start:start + PER_SETTING]
        start += PER_SETTING
        t = time.time()
        if kind == "processes":
            with Pool(n) as pool:
                pool.map(_read, batch, chunksize=64)
        else:
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(_read, batch))
        rate = len(batch) / (time.time() - t)
        results.append({"setting": f"{n} {kind}", "images_per_s": round(rate, 1),
                        "minutes_for_74702": round(74702 / rate / 60, 1)})
        print(f"{n:4d} {kind:9s}: {rate:7.0f} images/s  -> 74,702 images in {74702 / rate / 60:5.1f} min", flush=True)
    with open("read_speed.json", "w") as f:
        json.dump(results, f, indent=2)


def build_and_push(user, name, dataset, send):
    here = os.path.dirname(os.path.abspath(__file__))
    build = os.path.join(here, "build", name)
    os.makedirs(build, exist_ok=True)
    shutil.copy(os.path.abspath(__file__), os.path.join(build, "read_speed_test.py"))
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "read_speed_test.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": False,
            "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    with open(os.path.join(build, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"notebook folder: {build}")
    if send:
        sys.path.insert(0, here)
        from push import kaggle_exe
        subprocess.run([kaggle_exe(), "kernels", "push", "-p", build], check=True)
    else:
        print("add --push to send it to Kaggle")


if __name__ == "__main__":
    if os.path.isdir("/kaggle/input"):
        run_in_session()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--user", required=True)
        ap.add_argument("--name", default="read-speed-test")
        ap.add_argument("--dataset", default="talgutman6/nih-cxr14-224")
        ap.add_argument("--push", action="store_true", help="without it: only build the notebook folder")
        a = ap.parse_args()
        build_and_push(a.user, a.name, a.dataset, a.push)
