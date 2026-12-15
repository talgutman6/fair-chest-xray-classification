"""
test_evaluate.py - checks src/evaluate.py on synthetic predictions whose answers are known.

  perfect scores           -> AUC 1, TPR 1 for both sexes, gap 0
  random scores            -> AUC ~0.5, FPR at the validation threshold ~0.20 (val and test)
  worse scores for women   -> positive gap whose bootstrap CI excludes 0

Run:  python tests/test_evaluate.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from evaluate import evaluate_run  # noqa: E402
from nih_dataset import CLASSES  # noqa: E402


def fake_split(n, rng, score_fn):
    pid = np.repeat(np.arange(n // 2), 2)[:n] + rng.integers(0, 10**6) * 10**4   # 2 images per patient
    sex = (rng.random(n // 2 + 1) < 0.45).astype(int)[np.arange(n) // 2]
    prev = np.array([0.01 if c == "Hernia" else 0.12 for c in CLASSES])
    y = (rng.random((n, len(CLASSES))) < prev).astype(int)
    s = score_fn(y, sex, rng)
    cols = {"Image Index": [f"{i:08d}.png" for i in range(n)], "Patient ID": pid, "sex_label": sex}
    cols.update({f"label_{c}": y[:, k] for k, c in enumerate(CLASSES)})
    cols.update({f"prob_{c}": s[:, k] for k, c in enumerate(CLASSES)})
    cols.update({f"logit_{c}": np.log(s[:, k] / (1 - s[:, k])) for k, c in enumerate(CLASSES)})
    return pd.DataFrame(cols)


TMP = tempfile.TemporaryDirectory()                  # removed when the script ends


def make_run(score_fn, seed):
    rng = np.random.default_rng(seed)
    d = tempfile.mkdtemp(dir=TMP.name)
    fake_split(6000, rng, score_fn).to_csv(os.path.join(d, "predictions_val.csv"), index=False)
    fake_split(8000, rng, score_fn).to_csv(os.path.join(d, "predictions_test.csv"), index=False)
    return d


def perfect(y, sex, rng):
    return np.clip(0.1 + 0.8 * y + rng.normal(0, 0.01, y.shape), 0.01, 0.99)


def random_scores(y, sex, rng):
    return rng.uniform(0.01, 0.99, y.shape)


def worse_for_women(y, sex, rng):
    noise = np.where(sex[:, None] == 1, 1.5, 0.7)          # women: noisier scores -> lower AUC
    z = (y - 0.5) * 2 + rng.normal(0, 1, y.shape) * noise
    return 1 / (1 + np.exp(-z))


def main():
    m = evaluate_run(make_run(perfect, 0), n_boot=100)
    for g in ("all", "female", "male"):
        assert abs(m["groups"][g]["auc"] - 1) < 1e-9 and abs(m["groups"][g]["tpr"] - 1) < 1e-9, m["groups"][g]
    assert abs(m["gap_auc"]) < 1e-9
    print("perfect scores: AUC 1, TPR 1, gap 0 - OK")

    m = evaluate_run(make_run(random_scores, 1), n_boot=100)
    assert abs(m["groups"]["all"]["auc"] - 0.5) < 0.03, m["groups"]["all"]["auc"]
    assert abs(m["val_fpr_at_threshold"] - 0.20) < 0.01, m["val_fpr_at_threshold"]
    assert abs(m["groups"]["all"]["fpr"] - 0.20) < 0.03, m["groups"]["all"]["fpr"]
    print(f"random scores: AUC {m['groups']['all']['auc']:.3f}, FPR val {m['val_fpr_at_threshold']:.3f} "
          f"test {m['groups']['all']['fpr']:.3f} - OK")

    m = evaluate_run(make_run(worse_for_women, 2), n_boot=200)
    lo, hi = m["bootstrap"]["ci95"]["gap_auc"]
    assert m["gap_auc"] > 0.05 and lo > 0 and m["bootstrap"]["gap_auc_excludes_0"], (m["gap_auc"], lo, hi)
    assert m["groups"]["female"]["fnr"] > m["groups"]["male"]["fnr"]
    print(f"worse for women: gap {m['gap_auc']:+.3f} CI [{lo:+.3f}, {hi:+.3f}], FNR women "
          f"{m['groups']['female']['fnr']:.3f} > men {m['groups']['male']['fnr']:.3f} - OK")
    print("ALL EVALUATE TESTS PASSED")


if __name__ == "__main__":
    main()
