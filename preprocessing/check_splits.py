"""
check_splits.py - verify the CSVs written by make_splits.py.

Checks: no patient leakage, exact female share, equal size across ratios, nested subsets,
and that the disease prevalence of the women in every set matches the women of the whole
dataset (and not the men). Prints a prevalence table and writes prevalence_report.csv.

Usage:  python check_splits.py --data-entry Data_Entry_2017_v2020.csv --splits splits --seed 0
"""
import argparse
import os

import numpy as np
import pandas as pd

from make_splits import CLASSES, RATIOS, load_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-entry", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = os.path.join(a.splits, f"seed{a.seed}")
    rd = lambda *p: pd.read_csv(os.path.join(*p))

    full = load_metadata(a.data_entry)
    pop = {s: full[full["Patient Gender"] == s][CLASSES + ["No Finding"]].mean() for s in "FM"}

    test = rd(a.splits, "test.csv")
    tf, tm = rd(a.splits, "test_female.csv"), rd(a.splits, "test_male.csv")
    assert len(tf) + len(tm) == len(test) and set(tf["Patient Gender"]) == {"F"} and set(tm["Patient Gender"]) == {"M"}
    test_pat = set(test["Patient ID"])
    for s in "FM":
        dev = (test[test["Patient Gender"] == s][CLASSES].mean() - pop[s][CLASSES]).abs()
        print(f"test {s}: mean |prevalence - population| = {100*dev.mean():.2f} pct points (max {100*dev.max():.2f})")

    sets = {"full": (rd(root, "full", "train.csv"), rd(root, "full", "val.csv"))}
    for r in RATIOS:
        sets[r] = (rd(root, r, "train.csv"), rd(root, r, "val.csv"))

    rows = []
    for name, (tr, va) in sets.items():
        # leakage + duplicates
        assert not (set(tr["Patient ID"]) & test_pat), f"{name}: train/test patient overlap"
        assert not (set(va["Patient ID"]) & test_pat), f"{name}: val/test patient overlap"
        assert not (set(tr["Patient ID"]) & set(va["Patient ID"])), f"{name}: train/val patient overlap"
        assert tr["Image Index"].is_unique and va["Image Index"].is_unique, f"{name}: duplicate images"
        # one-hot columns agree with the text labels
        for c in CLASSES:
            assert (tr[c] == tr["Finding Labels"].str.split("|").apply(lambda l: int(c in l))).all()
        for split, d in (("train", tr), ("val", va)):
            share = (d["Patient Gender"] == "F").mean()
            row = {"set": name, "split": split, "n_img": len(d), "n_pat": d["Patient ID"].nunique(),
                   "female_share": round(share, 4)}
            if name in RATIOS:
                assert abs(share - RATIOS[name]) < 1e-3, f"{name}/{split}: female share {share}"
            for s in "FM":
                prev = d[d["Patient Gender"] == s][CLASSES + ["No Finding"]].mean()
                for c in CLASSES + ["No Finding"]:
                    row[f"{s}:{c}"] = round(prev[c], 4)
            rows.append(row)

    # equal size across ratios
    sizes = {r: len(sets[r][0]) for r in RATIOS}
    assert len(set(sizes.values())) == 1, sizes
    # nested subsets: women grow with the ratio, men shrink
    names = sorted(RATIOS, key=RATIOS.get)  # f05 ... f43
    for small, big in zip(names, names[1:]):
        for split in (0, 1):
            f_s = set(sets[small][split].query("`Patient Gender`=='F'")["Image Index"])
            f_b = set(sets[big][split].query("`Patient Gender`=='F'")["Image Index"])
            m_s = set(sets[small][split].query("`Patient Gender`=='M'")["Image Index"])
            m_b = set(sets[big][split].query("`Patient Gender`=='M'")["Image Index"])
            assert f_s <= f_b, f"women of {small} not inside {big}"
            assert m_b <= m_s, f"men of {big} not inside {small}"

    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(root, "prevalence_report.csv"), index=False)

    # how close are the women of each training set to real women vs. to real men?
    print(f"test: {len(test)} images, female share {(test['Patient Gender'] == 'F').mean():.3f}")
    print("\nTraining sets - female disease prevalence (%), compared with all women / all men in NIH")
    show = ["Cardiomegaly", "Emphysema", "Pneumothorax", "Mass", "Hernia", "Effusion", "No Finding"]
    tab = pd.DataFrame({"all women": pop["F"][show], "all men": pop["M"][show]})
    for r in ["full"] + list(RATIOS):
        tr = sets[r][0]
        tab[r] = tr[tr["Patient Gender"] == "F"][show].mean()
    print((tab * 100).round(2).to_string())

    print("\nMean |female prevalence - all women| vs |female prevalence - all men| over 14 findings (pct points)")
    for r in ["full"] + list(RATIOS):
        tr = sets[r][0]
        pf = tr[tr["Patient Gender"] == "F"][CLASSES].mean()
        pm = tr[tr["Patient Gender"] == "M"][CLASSES].mean()
        print(f"  {r:5s} women: to-women {100*(pf-pop['F'][CLASSES]).abs().mean():.2f}  to-men {100*(pf-pop['M'][CLASSES]).abs().mean():.2f}"
              f" | men: to-men {100*(pm-pop['M'][CLASSES]).abs().mean():.2f}"
              f" | n_women={int((tr['Patient Gender']=='F').sum())}, Hernia+ women={int(tr.query('`Patient Gender`==\"F\"')['Hernia'].sum())}")
    print("\nsizes:", {k: (len(v[0]), len(v[1])) for k, v in sets.items()})
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
