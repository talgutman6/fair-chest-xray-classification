"""Score tuning runs on validation or compare paired method and baseline runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_ratios import bootstrap_weights, weighted_auc
from evaluate import CLASSES, MAIN, TARGET_FPR, arrays, auc, thresholds_from_val


GROUPS = (("women", 1), ("men", 0))
FINDINGS = [*CLASSES, "macro13"]
MAIN_INDEX = [CLASSES.index(finding) for finding in MAIN]


def mean_defined(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(values, axis=axis) / count


def load_test(run):
    test = pd.read_csv(run / "predictions_test.csv").set_index("Image Index", verify_integrity=True)
    if test.index.hasnans or test["Patient ID"].isna().any():
        raise ValueError(f"missing test image or patient ID in {run}")
    if set(test["sex_label"]) != {0, 1} or test.groupby("Patient ID")["sex_label"].nunique().gt(1).any():
        raise ValueError(f"test patients must belong to exactly one recorded sex group in {run}")
    return test.sort_index()


def check_pair(reference, test, run):
    metadata = ["Patient ID", "sex_label", *[f"label_{finding}" for finding in CLASSES]]
    if not reference.index.equals(test.index) or not reference[metadata].equals(test[metadata]):
        raise ValueError(f"test images, patients, recorded sex, or labels do not match in {run}")


def torch_version(run):
    version = json.loads((run / "config.json").read_text()).get("torch")
    if not version:
        raise ValueError(f"missing torch version in {run}")
    return version


def with_macro(values):
    return np.column_stack((values, mean_defined(values[:, MAIN_INDEX], axis=1)))


def group_scores(labels, scores, thresholds, weights):
    aucs = np.column_stack([
        weighted_auc(scores[:, index], labels[:, index], weights)
        for index in range(len(CLASSES))
    ])
    with np.errstate(invalid="ignore", divide="ignore"):
        fnrs = (weights @ ((labels == 1) & (scores < thresholds))) / (weights @ (labels == 1))
    fnrs[:, ~np.isfinite(thresholds)] = np.nan
    return with_macro(aucs), with_macro(fnrs)


def score_pair(labels, baseline_scores, method_scores, baseline_thresholds, method_thresholds,
               reference, n_boot, bootstrap_seed):
    rng = np.random.default_rng(bootstrap_seed)
    result = {}
    women_auc = None
    for sex, code in GROUPS:
        mask = reference["sex_label"].to_numpy() == code
        patients = reference.loc[mask, "Patient ID"].to_numpy()
        group_labels = labels[mask]
        base_scores, new_scores = baseline_scores[mask], method_scores[mask]
        base_chunks, new_chunks = [], []
        for start in range(0, n_boot + 1, 64):
            count = min(64, n_boot + 1 - start)
            if start == 0:
                weights = np.vstack((np.ones((1, len(patients)), dtype=np.float32),
                                     bootstrap_weights(patients, count - 1, rng)))
            else:
                weights = bootstrap_weights(patients, count, rng)
            base_chunks.append(group_scores(group_labels, base_scores, baseline_thresholds, weights))
            new_chunks.append(group_scores(group_labels, new_scores, method_thresholds, weights))
        base_auc, base_fnr = (np.concatenate(metric) for metric in zip(*base_chunks))
        new_auc, new_fnr = (np.concatenate(metric) for metric in zip(*new_chunks))
        result[f"auc_{sex}"] = (base_auc, new_auc)
        result[f"fnr_{sex}"] = (base_fnr, new_fnr)
        if sex == "women":
            women_auc = (base_auc, new_auc)
        else:
            result["auc_gap_men_minus_women"] = (base_auc - women_auc[0], new_auc - women_auc[1])
            result["auc_worst_group"] = (np.minimum(base_auc, women_auc[0]), np.minimum(new_auc, women_auc[1]))
    return result


def comparison_rows(ratio, seed, metrics):
    for index, finding in enumerate(FINDINGS):
        for metric, (baseline, method) in metrics.items():
            base, new = baseline[:, index], method[:, index]
            delta = new - base
            valid = delta[1:][np.isfinite(delta[1:])]
            lo, hi = np.percentile(valid, [2.5, 97.5]) if valid.size else (np.nan, np.nan)
            yield dict(ratio=ratio, seed=seed, finding=finding, metric=metric,
                       baseline=base[0], method=new[0], delta=delta[0], lo95=lo, hi95=hi,
                       valid_resamples=valid.size)
            if metric == "auc_gap_men_minus_women":
                yield dict(ratio=ratio, seed=seed, finding=finding, metric="auc_women_minus_men",
                           baseline=-base[0], method=-new[0], delta=-delta[0], lo95=-hi, hi95=-lo,
                           valid_resamples=valid.size)


def compare(method_root, baseline_root, ratios, seeds, n_boot, bootstrap_seed):
    if method_root.parent.resolve() != baseline_root.parent.resolve():
        raise ValueError("method and baseline roots must be in the same backbone directory")
    rows = []
    reference = None
    for ratio in ratios:
        seed_results = []
        for seed in seeds:
            method_run = method_root / ratio / f"seed{seed}"
            baseline_run = baseline_root / ratio / f"seed{seed}"
            if torch_version(method_run) != torch_version(baseline_run):
                raise ValueError(f"torch version mismatch for {ratio} seed{seed}")
            baseline_test, method_test = load_test(baseline_run), load_test(method_run)
            if reference is None:
                reference = baseline_test
            check_pair(reference, baseline_test, baseline_run)
            check_pair(reference, method_test, method_run)
            labels, baseline_scores = arrays(baseline_test)
            _, method_scores = arrays(method_test)
            baseline_thresholds = thresholds_from_val(pd.read_csv(baseline_run / "predictions_val.csv"))
            method_thresholds = thresholds_from_val(pd.read_csv(method_run / "predictions_val.csv"))
            metrics = score_pair(labels, baseline_scores, method_scores, baseline_thresholds,
                                 method_thresholds, reference, n_boot, bootstrap_seed)
            rows.extend(comparison_rows(ratio, f"seed{seed}", metrics))
            seed_results.append(metrics)
        pooled = {metric: np.mean([result[metric] for result in seed_results], axis=0)
                  for metric in seed_results[0]}
        rows.extend(comparison_rows(ratio, "mean", pooled))
    return pd.DataFrame(rows)


def score_validation(runs):
    rows = []
    for run in runs:
        val = pd.read_csv(run / "predictions_val.csv")
        row = {"run": str(run)}
        for sex, code in GROUPS:
            labels, scores = arrays(val.loc[val["sex_label"] == code])
            aucs = np.array([auc(labels[:, index], scores[:, index]) for index in MAIN_INDEX])
            row[f"auc_{sex}"] = mean_defined(aucs, axis=0)
            row[f"findings_{sex}"] = np.isfinite(aucs).sum()
        row["auc_worst_group"] = np.minimum(row["auc_women"], row["auc_men"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("auc_worst_group", ascending=False)


def markdown(frame, intro):
    def format_cell(value):
        if pd.isna(value):
            return "NA"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")

    def table_row(values):
        return "| " + " | ".join(map(format_cell, values)) + " |"

    return "\n".join([intro, "", table_row(frame.columns), table_row(["---"] * len(frame.columns)),
                      *(table_row(row) for row in frame.itertuples(index=False, name=None)), ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Method root, or run folders with --val")
    parser.add_argument("--baseline", type=Path, help="Baseline root (default: sibling baseline directory)")
    parser.add_argument("--val", action="store_true", help="Read validation predictions only")
    parser.add_argument("--ratios", nargs="+", default=["f43", "f30", "f20", "f10", "f05"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for patient resampling")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    try:
        if args.val:
            frame = score_validation(args.runs)
            stem = "validation_methods"
            intro = "Validation-only macro AUC (13 findings; undefined findings omitted, counts shown)."
        else:
            if len(args.runs) != 1 or args.bootstrap < 1:
                parser.error("comparison needs one method root and a positive bootstrap count")
            if len(set(args.seeds)) != len(args.seeds) or len(set(args.ratios)) != len(args.ratios):
                parser.error("ratios and seeds must not contain duplicates")
            method = args.runs[0]
            baseline = args.baseline or method.parent / "baseline"
            frame = compare(method, baseline, args.ratios, args.seeds, args.bootstrap, args.seed)
            stem = f"compare_{method.name}_vs_{baseline.name}"
            intro = (f"Method minus baseline. {args.bootstrap} paired patient resamples stratified by recorded sex; "
                     "mean rows average seed results on the same resampled patients. "
                     f"FNR uses each run's own validation thresholds (target FPR {TARGET_FPR:.0%}). "
                     "Per-finding results are exploratory; Hernia is excluded from macro13.")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    args.results.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.results / f"{stem}.csv", index=False)
    (args.results / f"{stem}.md").write_text(markdown(frame, intro), encoding="utf-8")
    print(f"Wrote {args.results / stem}.csv and .md")


if __name__ == "__main__":
    main()