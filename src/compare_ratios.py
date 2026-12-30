"""
compare_ratios.py - is the change between two training ratios real, or test-set noise?

For every finding and each sex it compares the models trained at a lower women share (e.g. f05) with the
models trained at the reference share (f43), on the SAME test patients:

  delta_women = AUC_women(f05) - AUC_women(f43)        negative = women lose
  delta_men   = AUC_men(f05)   - AUC_men(f43)
  did         = delta_women - delta_men                 negative = women lose MORE than men (the gap widens)

Seeds are paired (f05 seed k vs f43 seed k: same patients nested, same training seed) and the deltas are
averaged over seeds. Uncertainty comes from a paired, patient-level bootstrap of the test set, stratified by
sex: each resample draws patients with replacement and is applied to every model at once, so the
patient-to-patient difficulty cancels out of the differences. This captures test-sampling noise only,
not training (seed) noise; with few seeds read the per-seed columns as well.

Nothing is chosen with these numbers: checkpoints and thresholds were fixed on validation.

Usage:
  python src/compare_ratios.py outputs/densenet121/baseline --ref f43 --ratios f30 f20 f10 f05 --seeds 0 1
Writes <runs_dir>/compare_<ref>.csv and .md (the md is the report table).
"""
import argparse
import os

import numpy as np
import pandas as pd

from nih_dataset import CLASSES

MACRO = [c for c in CLASSES if c != "Hernia"]


def weighted_auc(scores, labels, W):
    """AUC of one score vector under many weightings at once (ties count one half).
    scores, labels: (n,); W: (B, n) non-negative weights (bootstrap counts). Returns (B,)."""
    order = np.argsort(scores, kind="mergesort")
    s, y, Ws = scores[order], labels[order].astype(bool), W[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])          # first index of each tie group
    neg = np.where(~y, Ws, 0.0)
    pos = np.where(y, Ws, 0.0)
    neg_g = np.add.reduceat(neg, starts, axis=1)                    # negative weight per tie group
    pos_g = np.add.reduceat(pos, starts, axis=1)
    neg_below = np.cumsum(neg_g, axis=1) - neg_g                    # negatives strictly below the group
    num = (pos_g * (neg_below + 0.5 * neg_g)).sum(axis=1)
    den = pos_g.sum(axis=1) * neg_g.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def load(runs_dir, ratio, seed, ref_index=None):
    p = pd.read_csv(os.path.join(runs_dir, ratio, f"seed{seed}", "predictions_test.csv"))
    if ref_index is not None:
        p = p.set_index("Image Index").loc[ref_index].reset_index()
    return p


def bootstrap_weights(patients, B, rng):
    """(B, n_images) weights: how often each image's patient was drawn."""
    uniq, inv = np.unique(patients, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=B).astype(np.float32)
    return counts[:, inv]


def summarize(x, point):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    p = 2 * min(np.mean(x <= 0), np.mean(x >= 0))
    return point, lo, hi, min(p, 1.0)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", help="e.g. outputs/densenet121/baseline")
    ap.add_argument("--ref", default="f43")
    ap.add_argument("--ratios", nargs="+", default=["f30", "f20", "f10", "f05"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap draws")
    a = ap.parse_args()

    ref0 = load(a.runs_dir, a.ref, a.seeds[0])
    index = ref0["Image Index"]
    rng = np.random.default_rng(a.seed)
    groups = {}
    for sex, code in (("women", 1), ("men", 0)):
        m = (ref0["sex_label"] == code).to_numpy()
        groups[sex] = (m, bootstrap_weights(ref0.loc[m, "Patient ID"].to_numpy(), a.bootstrap, rng))
        print(f"{sex}: {m.sum()} test images, {ref0.loc[m, 'Patient ID'].nunique()} patients", flush=True)

    findings = CLASSES + ["macro13"]

    def aucs(pred):
        """{sex: {finding: (point, (B,) bootstrap)}} for one model."""
        out = {}
        for sex, (m, W) in groups.items():
            d = {}
            for c in CLASSES:
                s = pred[f"prob_{c}"].to_numpy()[m]
                y = pred[f"label_{c}"].to_numpy()[m]
                d[c] = (weighted_auc(s, y, np.ones((1, len(s))))[0], weighted_auc(s, y, W))
            d["macro13"] = (np.mean([d[c][0] for c in MACRO]), np.mean([d[c][1] for c in MACRO], axis=0))
            out[sex] = d
        return out

    cache = {}
    for r in [a.ref] + a.ratios:
        for k in a.seeds:
            pred = load(a.runs_dir, r, k, index)
            assert (pred["Image Index"].to_numpy() == index.to_numpy()).all()
            cache[(r, k)] = aucs(pred)
            print(f"  AUCs of {r} seed {k} done", flush=True)

    rows = []
    for r in a.ratios:
        for c in findings:
            row = {"ratio": r, "finding": c}
            boot = {}
            for sex in ("women", "men"):
                pts = [cache[(r, k)][sex][c][0] - cache[(a.ref, k)][sex][c][0] for k in a.seeds]
                bs = np.mean([cache[(r, k)][sex][c][1] - cache[(a.ref, k)][sex][c][1] for k in a.seeds], axis=0)
                boot[sex] = (np.mean(pts), bs)
                row[f"auc_{sex}_ref"] = np.mean([cache[(a.ref, k)][sex][c][0] for k in a.seeds])
                row[f"auc_{sex}"] = np.mean([cache[(r, k)][sex][c][0] for k in a.seeds])
                for k, v in zip(a.seeds, pts):
                    row[f"delta_{sex}_seed{k}"] = v
                for name, val in zip(("delta", "lo", "hi", "p"), summarize(boot[sex][1], boot[sex][0])):
                    row[f"{name}_{sex}"] = val
            did = boot["women"][1] - boot["men"][1]
            for name, val in zip(("did", "lo", "hi", "p"), summarize(did, boot["women"][0] - boot["men"][0])):
                row[f"{name}_did" if name != "did" else "did"] = val
            rows.append(row)
    df = pd.DataFrame(rows)
    # Holm correction across the 13 macro findings, separately per ratio and per quantity
    for r in a.ratios:
        sel = (df.ratio == r) & df.finding.isin(MACRO)
        for q in ("p_women", "p_men", "p_did"):
            df.loc[sel, q + "_holm"] = holm(df.loc[sel, q])
    out_csv = os.path.join(a.runs_dir, f"compare_{a.ref}.csv")
    df.to_csv(out_csv, index=False)

    def fmt(d, lo, hi):
        return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines = [f"Reference {a.ref}; seeds {a.seeds} paired and averaged; {a.bootstrap} paired patient-level "
             f"bootstrap resamples (stratified by sex). p = two-sided bootstrap p; Holm = corrected over the 13 findings.", ""]
    for r in a.ratios:
        lines += [f"### {r} vs {a.ref}", "",
                  "| Finding | Women AUC | Δ women [95% CI] | p (Holm) | Δ men [95% CI] | p (Holm) | Women − men [95% CI] | p (Holm) | Δ women per seed |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, x in df[df.ratio == r].iterrows():
            ph = lambda q: f"{x[q]:.3f}" + (f" ({x[q + '_holm']:.3f})" if x.finding in MACRO else "")
            seeds = " / ".join(f"{x[f'delta_women_seed{k}']:+.3f}" for k in a.seeds)
            name = "**macro (13)**" if x.finding == "macro13" else x.finding
            lines.append(f"| {name} | {x.auc_women_ref:.3f} → {x.auc_women:.3f} | {fmt(x.delta_women, x.lo_women, x.hi_women)} | "
                         f"{ph('p_women')} | {fmt(x.delta_men, x.lo_men, x.hi_men)} | {ph('p_men')} | "
                         f"{fmt(x.did, x.lo_did, x.hi_did)} | {ph('p_did')} | {seeds} |")
        lines.append("")
    out_md = os.path.join(a.runs_dir, f"compare_{a.ref}.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
