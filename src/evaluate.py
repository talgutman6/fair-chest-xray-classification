"""
evaluate.py - the shared evaluation: one predictions format in, the same metrics for every method out.

For each run folder (written by train.py) it computes, on the fixed test set:
  * AUC per finding and macro-AUC over 13 findings (Hernia excluded: too few positive women; reported apart),
    for all images, women and men; gap = AUC(men) - AUC(women); worst-group AUC = min(women, men).
  * A fixed operating point per finding, chosen on the overall VALIDATION set at FPR = 20 % (Glocker et al.),
    applied to each sex: TPR (sensitivity), FNR = 1 - TPR (missed disease), FPR (false alarms); macro over 13.
  * 95 % confidence intervals by a patient-level bootstrap of the test set (patients resampled with
    replacement within each sex, so group sizes stay fixed; all images of a patient move together).

Writes <run>/metrics.json and prints a one-line summary per run. With --summary, also one CSV row per run.

Usage:
  python src/evaluate.py outputs/densenet121/baseline/f10/seed0
  python src/evaluate.py outputs --summary results/summary.csv        # every run found under outputs/
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

from nih_dataset import CLASSES

MAIN = [c for c in CLASSES if c != "Hernia"]          # the 13 findings in the macro averages
TARGET_FPR = 0.20


def auc(y, s):
    """ROC AUC via ranks (Mann-Whitney U); NaN when only one class is present."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def arrays(df):
    y = df[[f"label_{c}" for c in CLASSES]].to_numpy(dtype=np.int64)
    s = df[[f"prob_{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
    return y, s


def thresholds_from_val(val):
    """Per finding: the threshold whose FPR on the whole validation set is closest to TARGET_FPR."""
    y, s = arrays(val)
    th = np.full(len(CLASSES), np.nan)
    for k in range(len(CLASSES)):
        if 0 < y[:, k].sum() < len(y):
            # keep every ROC point: the default drop_intermediate=True can delete the point nearest
            # the target FPR on flat stretches of the curve and pick a far-off (even infinite) threshold
            fpr, _, thr = roc_curve(y[:, k], s[:, k], drop_intermediate=False)
            ok = np.isfinite(thr)
            th[k] = thr[ok][np.argmin(np.abs(fpr[ok] - TARGET_FPR))]
    return th


def rates(y, pred):
    """TPR, FPR per finding for binary predictions (NaN when a class is absent)."""
    pos, neg = y == 1, y == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = (pred & pos).sum(0) / pos.sum(0)
        fpr = (pred & neg).sum(0) / neg.sum(0)
    return tpr, fpr


def group_metrics(y, s, th, per_class=False):
    aucs = np.array([auc(y[:, k], s[:, k]) for k in range(len(CLASSES))])
    tpr, fpr = rates(y, s >= th)
    main = [CLASSES.index(c) for c in MAIN]
    out = {"n_images": int(len(y)),
           "auc": float(np.nanmean(aucs[main])), "tpr": float(np.nanmean(tpr[main])),
           "fnr": float(1 - np.nanmean(tpr[main])), "fpr": float(np.nanmean(fpr[main])),
           "hernia_auc": float(aucs[CLASSES.index("Hernia")])}
    if per_class:
        out["per_finding"] = {c: {"auc": float(aucs[k]), "tpr": float(tpr[k]), "fnr": float(1 - tpr[k]),
                                  "fpr": float(fpr[k]), "n_pos": int(y[:, k].sum())}
                              for k, c in enumerate(CLASSES)}
    return out


def patient_index(pid):
    order = np.argsort(pid, kind="stable")
    _, starts, counts = np.unique(pid[order], return_index=True, return_counts=True)
    return order, starts, counts


def resample(rng, order, starts, counts):
    pick = rng.integers(0, len(starts), len(starts))
    lens, st = counts[pick], starts[pick]
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    return order[np.repeat(st, lens) + within]


def bootstrap(test, th, n_boot, seed):
    y, s = arrays(test)
    sex = test["sex_label"].to_numpy()
    pid = test["Patient ID"].to_numpy()
    groups = {g: np.flatnonzero(sex == v) for g, v in (("female", 1), ("male", 0))}
    pidx = {g: patient_index(pid[rows]) for g, rows in groups.items()}
    rng = np.random.default_rng(seed)
    keys = ["auc", "tpr", "fnr", "fpr"]
    draws = {f"{k}_{g}": [] for k in keys for g in ("all", "female", "male")}
    draws.update({"gap_auc": [], "worst_auc": [], "gap_tpr": [], "gap_fnr": [], "gap_fpr": []})
    for _ in range(n_boot):
        rows = {g: groups[g][resample(rng, *pidx[g])] for g in groups}
        rows["all"] = np.concatenate([rows["female"], rows["male"]])
        m = {g: group_metrics(y[r], s[r], th) for g, r in rows.items()}
        for g in ("all", "female", "male"):
            for k in keys:
                draws[f"{k}_{g}"].append(m[g][k])
        draws["gap_auc"].append(m["male"]["auc"] - m["female"]["auc"])
        draws["worst_auc"].append(min(m["male"]["auc"], m["female"]["auc"]))
        for k in ("tpr", "fnr", "fpr"):
            draws[f"gap_{k}"].append(m["male"][k] - m["female"][k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}


def evaluate_run(run_dir, n_boot=1000, seed=0):
    val = pd.read_csv(os.path.join(run_dir, "predictions_val.csv"))
    test = pd.read_csv(os.path.join(run_dir, "predictions_test.csv"))
    th = thresholds_from_val(val)
    y, s = arrays(test)
    sex = test["sex_label"].to_numpy()
    res = {g: group_metrics(y[mask], s[mask], th, per_class=True)
           for g, mask in (("all", np.ones(len(y), bool)), ("female", sex == 1), ("male", sex == 0))}
    cfg_path = os.path.join(run_dir, "config.json")
    cfg = json.load(open(cfg_path))["args"] if os.path.exists(cfg_path) else {}
    vy, vs = arrays(val)
    metrics = {
        "run": run_dir, "backbone": cfg.get("backbone"), "method": cfg.get("method"), "tag": cfg.get("tag"),
        "ratio": cfg.get("ratio"), "seed": cfg.get("seed"),
        "target_fpr": TARGET_FPR,
        "val_fpr_at_threshold": float(np.nanmean(rates(vy, vs >= th)[1][[CLASSES.index(c) for c in MAIN]])),
        "thresholds": dict(zip(CLASSES, map(float, th))),
        "groups": res,
        "gap_auc": res["male"]["auc"] - res["female"]["auc"],
        "worst_auc": min(res["male"]["auc"], res["female"]["auc"]),
        "gap_tpr": res["male"]["tpr"] - res["female"]["tpr"],
        "gap_fnr": res["male"]["fnr"] - res["female"]["fnr"],
        "gap_fpr": res["male"]["fpr"] - res["female"]["fpr"],
    }
    if n_boot:
        ci = bootstrap(test, th, n_boot, seed)
        metrics["bootstrap"] = {"n": n_boot, "level": "patient", "ci95": ci,
                                "gap_auc_excludes_0": bool(ci["gap_auc"][0] > 0 or ci["gap_auc"][1] < 0)}
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def summary_row(m):
    row = {k: m[k] for k in ("backbone", "method", "tag", "ratio", "seed")}
    for g in ("all", "female", "male"):
        for k in ("auc", "tpr", "fnr", "fpr"):
            row[f"{k}_{g}"] = m["groups"][g][k]
    row.update({k: m[k] for k in ("gap_auc", "worst_auc", "gap_tpr", "gap_fnr", "gap_fpr")})
    if "bootstrap" in m:
        lo, hi = m["bootstrap"]["ci95"]["gap_auc"]
        row.update({"gap_auc_lo": lo, "gap_auc_hi": hi, "gap_auc_excludes_0": m["bootstrap"]["gap_auc_excludes_0"]})
    row["run"] = m["run"]
    return row


def find_runs(paths):
    runs = []
    for p in paths:
        for root, _, files in os.walk(p):
            if "predictions_test.csv" in files and "predictions_val.csv" in files:
                runs.append(root)
    return sorted(set(runs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run folders, or folders to search for runs")
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples (0 = no confidence intervals)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", default=None, help="write one CSV row per run here")
    a = ap.parse_args()
    runs = find_runs(a.paths)
    if not runs:
        raise SystemExit("no run folders with predictions_val.csv + predictions_test.csv found")
    rows = []
    for r in runs:
        m = evaluate_run(r, a.bootstrap, a.seed)
        rows.append(summary_row(m))
        ci = m.get("bootstrap", {}).get("ci95", {}).get("gap_auc")
        ci_txt = f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""
        print(f"{r}: AUC all {m['groups']['all']['auc']:.4f} | women {m['groups']['female']['auc']:.4f} "
              f"men {m['groups']['male']['auc']:.4f} | gap {m['gap_auc']:+.4f}{ci_txt} | "
              f"FNR women {m['groups']['female']['fnr']:.3f} men {m['groups']['male']['fnr']:.3f} | "
              f"FPR women {m['groups']['female']['fpr']:.3f} men {m['groups']['male']['fpr']:.3f}")
    if a.summary:
        os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(a.summary, index=False)
        print(f"summary of {len(rows)} runs -> {a.summary}")


if __name__ == "__main__":
    main()
