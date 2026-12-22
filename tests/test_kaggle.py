"""
test_kaggle.py - the Kaggle pipeline end to end on this machine, on tiny splits (CPU, a few minutes).
Nothing is sent to Kaggle.

  1. image cache: same pixels as the PNG files, and works with DataLoader worker processes;
  2. run_batch.py: two runs in parallel slots, cache built from the CSVs, evaluation, summary, zip;
  3. run_batch.py again: both runs are skipped (restartable);
  4. push.py: builds the notebook folder; a typo in the batch arguments is refused;
  5. the generated kaggle_entry.py runs locally (Kaggle paths replaced by temp folders).

Run from the repo root:  python tests/test_kaggle.py
"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "kaggle"))
from image_cache import ImageCache, build_cache, names_from_csvs  # noqa: E402
from nih_dataset import CLASSES, NIHDataset  # noqa: E402
import push  # noqa: E402
import run_batch  # noqa: E402

IMG = os.path.join(REPO, "data", "NIH", "preproc_224x224")
TRAIN_ARGS = "--epochs 1 --max-steps 2 --batch-size 16"


def tiny(df, n, seed, positives=0):
    """n rows; with positives > 0, first a few positives of every finding for each sex (so every AUC exists)."""
    keep = []
    for c in CLASSES if positives else []:
        for s in (0, 1):
            keep += df.index[(df[c] == 1) & (df.sex_label == s)][:positives].tolist()
    rest = df.drop(index=sorted(set(keep))).sample(n - len(set(keep)), random_state=seed)
    return pd.concat([df.loc[sorted(set(keep))], rest]).sort_index()


def make_splits(root):
    src = os.path.join(REPO, "splits")
    os.makedirs(root, exist_ok=True)
    tiny(pd.read_csv(os.path.join(src, "test.csv")), 400, 0, positives=4).to_csv(
        os.path.join(root, "test.csv"), index=False)
    for r in ("f43", "f05"):
        d = os.path.join(root, "seed0", r)
        os.makedirs(d, exist_ok=True)
        tiny(pd.read_csv(os.path.join(src, "seed0", r, "train.csv")), 96, 0).to_csv(
            os.path.join(d, "train.csv"), index=False)
        tiny(pd.read_csv(os.path.join(src, "seed0", r, "val.csv")), 300, 0, positives=3).to_csv(
            os.path.join(d, "val.csv"), index=False)


def check_cache(splits, cache_dir):
    csv = os.path.join(splits, "seed0", "f05", "val.csv")
    build_cache(IMG, cache_dir, names_from_csvs([csv]), threads=8)
    plain = NIHDataset(csv, IMG)
    cached = NIHDataset(csv, IMG, cache=ImageCache(cache_dir))
    for i in range(0, len(plain), 7):
        assert torch.equal(plain[i]["image"], cached[i]["image"]), f"cache differs at row {i}"
    dl = torch.utils.data.DataLoader(cached, batch_size=50, num_workers=2)    # pickled to worker processes
    n = sum(len(b["image"]) for b in dl)
    assert n == len(cached)
    print(f"1. cache OK: {len(plain)} images identical to the PNGs, also through 2 worker processes")


def batch_args(splits, out, cache, extra=()):
    return ["--ratios", "f43", "f05", "--seeds", "0", "--slots", "2", "--workers-per-run", "1",
            "--img-dir", IMG, "--splits", splits, "--out", out, "--cache-dir", cache,
            "--bootstrap", "50", "--train-args", TRAIN_ARGS, *extra]


def main():
    assert os.path.isdir(IMG), f"needs the images in {IMG}"
    with tempfile.TemporaryDirectory() as tmp:
        splits = os.path.join(tmp, "splits")
        make_splits(splits)
        check_cache(splits, os.path.join(tmp, "cache_check"))

        out, cache, zpath = os.path.join(tmp, "out"), os.path.join(tmp, "cache"), os.path.join(tmp, "out.zip")
        rc = run_batch.main(batch_args(splits, out, cache, ["--zip", zpath]))
        assert rc == 0, "batch failed, see the _logs folder"
        for r in ("f43", "f05"):
            d = os.path.join(out, "densenet121", "baseline", r, "seed0")
            for fn in ("config.json", "log.csv", "predictions_val.csv", "predictions_test.csv",
                       "features_test.npy", "metrics.json"):
                assert os.path.exists(os.path.join(d, fn)), f"missing {r}/{fn}"
            cfg = json.load(open(os.path.join(d, "config.json")))
            assert cfg["status"] == "done" and cfg["args"]["cache_dir"], cfg
        summary = pd.read_csv(os.path.join(out, "summary_densenet121_baseline.csv"))
        assert len(summary) == 2 and set(summary.ratio) == {"f43", "f05"}
        with zipfile.ZipFile(zpath) as z:
            assert sum(n.endswith("metrics.json") for n in z.namelist()) == 2
        print(f"2. batch OK: 2 runs in 2 slots, evaluated, summary + zip\n{summary[['ratio', 'auc_all', 'gap_auc']]}")

        rc = run_batch.main(batch_args(splits, out, cache))
        status = pd.read_csv(os.path.join(out, "_logs", "batch_status_densenet121_baseline.csv"))
        assert rc == 0 and (status.status == "done before").all(), status
        print("3. restart OK: finished runs are skipped")

        assert push.main(["--user", "test-user", "--name", "test-batch", "--",
                          "--ratios", "f05", "--seeds", "0"]) == 0
        build = os.path.join(REPO, "kaggle", "build", "test-batch")
        meta = json.load(open(os.path.join(build, "kernel-metadata.json")))
        assert meta["id"] == "test-user/test-batch" and meta["enable_gpu"] and meta["enable_internet"]
        assert meta["dataset_sources"] == [push.DEFAULT_DATASET] and meta["is_private"]
        code = open(os.path.join(build, "kaggle_entry.py")).read()
        assert 'BATCH_ARGS = ["--ratios", "f05", "--seeds", "0"]' in code
        try:
            push.main(["--user", "u", "--name", "bad-batch", "--", "--ratios", "f99"])
            raise AssertionError("a wrong ratio was accepted")
        except SystemExit:
            pass
        print("4. push.py OK: notebook folder built, bad arguments refused")

        # run the generated entry script as Kaggle would, with local folders instead of /kaggle/...
        assert push.main(["--user", "test-user", "--name", "test-entry", "--", "--ratios", "f05", "--seeds", "0",
                          "--img-dir", IMG, "--splits", splits, "--bootstrap", "20",
                          "--workers-per-run", "1", "--train-args", TRAIN_ARGS]) == 0
        work, scratch = os.path.join(tmp, "work"), os.path.join(tmp, "scratch")
        os.makedirs(work)
        os.makedirs(scratch)
        env = dict(os.environ, ENTRY_REPO_DIR=REPO, ENTRY_WORK=work, ENTRY_TMP=scratch)
        rc = subprocess.run([sys.executable, os.path.join(REPO, "kaggle", "build", "test-entry", "kaggle_entry.py")],
                            env=env, cwd=work).returncode
        assert rc == 0, "entry script failed"
        assert os.path.exists(os.path.join(work, "outputs.zip"))
        assert os.path.exists(os.path.join(work, "outputs", "densenet121", "baseline", "f05", "seed0", "metrics.json"))
        req = json.load(open(os.path.join(work, "batch_request.json")))
        assert req["batch_args"][:2] == ["--ratios", "f05"]
        print(f"5. entry script OK: ran like on Kaggle, code commit {req['commit']}")

        for name in ("test-batch", "bad-batch", "test-entry"):
            p = os.path.join(REPO, "kaggle", "build", name)
            if os.path.isdir(p):
                for f in os.listdir(p):
                    os.remove(os.path.join(p, f))
                os.rmdir(p)
    print("ALL KAGGLE PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()
