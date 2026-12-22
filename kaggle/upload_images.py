"""
upload_images.py - upload data/NIH/preproc_224x224 (112,120 PNGs, 3 GB) once, as a private Kaggle dataset.

  python kaggle/upload_images.py --user <kaggle-username>            # check only
  python kaggle/upload_images.py --user <kaggle-username> --upload   # really upload (takes a while)

The folder goes up as one zip (much faster than 112k single files); Kaggle unpacks it, and
run_batch.py finds the images under /kaggle/input by itself. Afterwards, share the dataset with
your teammates on its Kaggle page (Settings -> Sharing), so nobody uploads it twice.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from push import kaggle_exe  # noqa: E402

EXPECTED = 112120


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default="nih-cxr14-224")
    ap.add_argument("--img-dir", default=os.path.join(REPO, "data", "NIH", "preproc_224x224"))
    ap.add_argument("--upload", action="store_true", help="really upload (default: only check and prepare)")
    a = ap.parse_args(argv)

    img_dir = os.path.abspath(a.img_dir)
    parent = os.path.dirname(img_dir)
    n = sum(1 for f in os.listdir(img_dir) if f.endswith(".png"))
    if n != EXPECTED:
        sys.exit(f"{img_dir}: {n} PNGs, expected {EXPECTED}. Run preprocessing/verify_preproc.py first.")
    others = [f for f in os.listdir(parent) if f not in (os.path.basename(img_dir), "dataset-metadata.json")]
    if others:
        sys.exit(f"{parent} must contain only {os.path.basename(img_dir)}/ (everything there is uploaded); "
                 f"also found: {others}")
    meta = {"title": "NIH ChestX-ray14 224x224 preprocessed", "id": f"{a.user}/{a.slug}",
            "licenses": [{"name": "other"}],
            "description": "NIH ChestX-ray14 (Wang et al. 2017, NIH Clinical Center), all 112,120 images "
                           "resized to 224x224 8-bit grayscale PNG by preprocessing/resize_images.py of "
                           "github.com/talgutman6/fair-chest-xray-classification. Private working copy."}
    with open(os.path.join(parent, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"ready: {n} images in {img_dir} -> private dataset {meta['id']}")
    if not a.upload:
        print("not uploaded (add --upload)")
        return 0
    cmd = [kaggle_exe(), "datasets", "create", "-p", parent, "--dir-mode", "zip"]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
