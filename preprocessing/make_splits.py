"""
make_splits.py - build NIH ChestX-ray14 train/val/test CSVs with a controlled share of
female images (43%, 30%, 20%, 10%, 5%), keeping each sex's *own* natural disease distribution.

Design (see README):
  1. Patient-level split of the whole dataset into train / val / test pools (70/10/20 of the
     images), done per sex with the same greedy matching as below, so every pool keeps the
     natural female share and each sex's own disease distribution. No patient is in two pools.
  2. Test pool is FIXED and natural (~43.5% women) for every experiment.
     It is also written split by sex (test_female.csv / test_male.csv), as in GenderBias_CheXNet.
  3. For every female ratio p, a training set of FIXED total size N is drawn from the train pool:
       p*N images of women + (1-p)*N images of men.
     Women are drawn from a greedy random ordering of the female patients in which every prefix
     matches the real female image-level disease distribution; same for men. The subsets are therefore nested:
       women(5%) ⊂ women(10%) ⊂ ... ⊂ women(43%),   men(43%) ⊂ ... ⊂ men(5%).
     The validation set of each ratio is built the same way from the val pool.
  4. 'full' = the whole train / val pools (natural ratio, larger N) as a reference upper bound.

Output CSV columns are compatible with both code bases:
  * GenderBias_CheXNet / CheXNet-Keras: 'Image Index' + 14 one-hot columns named like the classes.
  * chexploration (PyTorch): 'path_preproc' + 'sex_label' (0 = male, 1 = female).

Usage:
  python make_splits.py --data-entry Data_Entry_2017_v2020.csv --out splits --seed 0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
           "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
           "Pleural_Thickening", "Hernia"]
MATCH_COLS = CLASSES + ["No Finding", "is_AP"]   # distribution kept equal to the real one, per sex
RATIOS = {"f43": 0.43, "f30": 0.30, "f20": 0.20, "f10": 0.10, "f05": 0.05}
POOL_FRAC = {"train": 0.70, "val": 0.10, "test": 0.20}


def load_metadata(path, views=None):
    df = pd.read_csv(path)
    # Column names differ a little between NIH releases; keep the ones we need.
    df = df.rename(columns={"Patient Sex": "Patient Gender"})
    labels = df["Finding Labels"].str.split("|")
    for c in CLASSES:
        df[c] = labels.apply(lambda l, c=c: int(c in l))
    df["No Finding"] = (df[CLASSES].sum(axis=1) == 0).astype(int)
    df["is_AP"] = (df["View Position"] == "AP").astype(int)   # matched too (bed-side vs standing)
    df["sex_label"] = (df["Patient Gender"] == "F").astype(int)
    df["path_preproc"] = df["Image Index"]  # filename inside the resized-image folder
    if views:
        df = df[df["View Position"].isin(views)]
    assert df.groupby("Patient ID")["Patient Gender"].nunique().max() == 1, "sex changes within a patient"
    return df.reset_index(drop=True)


def patient_table(df):
    """One row per patient: sex, image count, and a stratification key = rarest finding."""
    freq = df[CLASSES].mean()                      # global prevalence of each finding
    rank = {c: i for i, c in enumerate(freq.sort_values().index)}  # 0 = rarest
    pos = df.groupby("Patient ID")[CLASSES].max()   # finding ever present for the patient

    def rarest(row):
        present = [c for c in CLASSES if row[c] == 1]
        return min(present, key=rank.get) if present else "No Finding"

    pt = pd.DataFrame({
        "sex": df.groupby("Patient ID")["Patient Gender"].first(),
        "n_img": df.groupby("Patient ID").size(),
        "key": pos.apply(rarest, axis=1),
    })
    pt["stratum"] = pt["sex"] + "|" + pt["key"]
    return pt


def stratified_order(pt, rng):
    """Random order of patients in which every prefix is (approximately) stratified.

    Inside each stratum patients are shuffled; patient k of a stratum of size n gets the
    position (k + u) / n, u ~ U(0,1). Sorting by this position interleaves the strata
    proportionally, so taking the first m patients keeps the stratum proportions.
    """
    pos = pd.Series(index=pt.index, dtype=float)
    for _, idx in pt.groupby("stratum").groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx)
        pos.loc[idx] = (np.arange(n) + rng.random(n)) / n
    return pos.sort_values().index.to_numpy()


def greedy_order(df_sex, pt_sex, target, rng, n_candidates=256):
    """Order patients so that EVERY prefix matches 'target' image-level prevalence.

    Patients arrive in stratified random order (see stratified_order). At each step we look at
    the next n_candidates patients and append the one that brings the running image-level
    prevalence of the 14 findings + 'No Finding' + AP-view share closest to the target (distance scaled by the
    binomial std, so rare findings count as much as common ones). Because the result is one
    ordering, the subsets taken as prefixes stay nested. Needed because NIH has patients with
    up to 184 images: plain patient sampling drifts badly for small subsets (e.g. 5% women).
    """
    cols = MATCH_COLS
    sums = df_sex.groupby("Patient ID")[cols].sum()
    stream = list(stratified_order(pt_sex, rng))
    t = target[cols].to_numpy()
    scale = np.sqrt(t * (1 - t)) + 1e-3
    S = np.zeros(len(cols))
    n = 0
    order, cand = [], []
    pos = 0
    while pos < len(stream) or cand:
        while len(cand) < n_candidates and pos < len(stream):
            cand.append(stream[pos])
            pos += 1
        cs = sums.loc[cand].to_numpy()
        cn = pt_sex.loc[cand, "n_img"].to_numpy()
        new = (S + cs) / (n + cn)[:, None]
        score = (np.abs(new - t) / scale).sum(axis=1)
        k = int(np.argmin(score))
        S += cs[k]
        n += cn[k]
        order.append(cand.pop(k))
    return np.array(order)


def split_pools(df, pt, targets, rng):
    """Patient-level 20/10/70 (test/val/train) split, done separately for each sex.

    The patients of one sex are put in greedy order (every prefix matches that sex's real
    image-level disease distribution); the first ~20% of the images go to test, the next ~10%
    to val, the rest to train. Whole patients only, so there is no leakage, and each pool keeps
    both the natural female share and each sex's own disease distribution.
    """
    pool = pd.Series(index=pt.index, dtype=object)
    for s in ("F", "M"):
        pts = pt[pt.sex == s]
        order = greedy_order(df[df["Patient Gender"] == s], pts, targets[s], rng)
        cum = pts.loc[order, "n_img"].cumsum().to_numpy()
        total = cum[-1]
        n_te = int(np.searchsorted(cum, POOL_FRAC["test"] * total)) + 1
        n_va = int(np.searchsorted(cum, (POOL_FRAC["test"] + POOL_FRAC["val"]) * total)) + 1
        pool.loc[order[:n_te]] = "test"
        pool.loc[order[n_te:n_va]] = "val"
        pool.loc[order[n_va:]] = "train"
    return pool


def take_images(df_sex, order, n_target, rng):
    """Take whole patients in 'order' until n_target images; the last patient may be cut."""
    by_pat = {p: g for p, g in df_sex.groupby("Patient ID")}
    out, total = [], 0
    for p in order:
        g = by_pat[p]
        need = n_target - total
        if need <= 0:
            break
        if len(g) > need:  # partial last patient - keep a random subset of his/her images
            g = g.iloc[np.sort(rng.choice(len(g), need, replace=False))]
        out.append(g)
        total += len(g)
    if total < n_target:
        raise ValueError(f"pool too small: needed {n_target}, got {total}")
    return pd.concat(out)


def build_ratio_sets(df_pool, pt_pool, n_total, targets, rng):
    """Nested subsets for all ratios from one pool (train or val)."""
    dfs = {s: df_pool[df_pool["Patient Gender"] == s] for s in ("F", "M")}
    orders = {s: greedy_order(dfs[s], pt_pool[pt_pool.sex == s], targets[s], rng) for s in ("F", "M")}
    sets = {}
    for name, p in RATIOS.items():
        n_f = int(round(p * n_total))
        n_m = n_total - n_f
        f = take_images(dfs["F"], orders["F"], n_f, np.random.default_rng(rng.integers(1 << 31)))
        m = take_images(dfs["M"], orders["M"], n_m, np.random.default_rng(rng.integers(1 << 31)))
        sets[name] = pd.concat([f, m]).sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    return sets


def max_total(df_pool, margin=0.98):
    """Largest N for which every ratio fits in the pool (men limit the 5% set, women the 43%)."""
    n_m = (df_pool["Patient Gender"] == "M").sum()
    n_f = (df_pool["Patient Gender"] == "F").sum()
    lim = min(n_m / (1 - min(RATIOS.values())), n_f / max(RATIOS.values()))
    return int(lim * margin)


def write(df, path):
    cols = ["Image Index", "path_preproc", "Patient ID", "Patient Age", "Patient Gender",
            "sex_label", "View Position", "Finding Labels"] + CLASSES + ["No Finding"]
    df[cols].to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-entry", required=True, help="Data_Entry_2017(_v2020).csv[.gz]")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=0, help="seed for drawing the ratio subsets")
    ap.add_argument("--pool-seed", type=int, default=2026, help="seed for the train/val/test pools (keep fixed!)")
    ap.add_argument("--n-train", type=int, default=None, help="images per training set (default: max possible)")
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--views", default=None, help="e.g. PA or PA,AP (default: all)")
    a = ap.parse_args()

    df = load_metadata(a.data_entry, a.views.split(",") if a.views else None)
    pt = patient_table(df)

    # target = the real image-level disease distribution of each sex in the whole dataset
    cols = MATCH_COLS
    targets = {s: df[df["Patient Gender"] == s][cols].mean() for s in ("F", "M")}

    pool = split_pools(df, pt, targets, np.random.default_rng(a.pool_seed))
    df["pool"] = df["Patient ID"].map(pool)
    pools = {k: df[df.pool == k] for k in POOL_FRAC}
    pts = {k: pt[pool == k] for k in POOL_FRAC}

    out = os.path.join(a.out, f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    # fixed, natural test set (identical for every seed because it depends only on pool-seed)
    write(pools["test"], os.path.join(a.out, "test.csv"))
    write(pools["test"][pools["test"]["Patient Gender"] == "F"], os.path.join(a.out, "test_female.csv"))
    write(pools["test"][pools["test"]["Patient Gender"] == "M"], os.path.join(a.out, "test_male.csv"))

    n_tr = a.n_train or max_total(pools["train"])
    n_va = a.n_val or max_total(pools["val"])
    rng = np.random.default_rng(a.seed)
    tr_sets = build_ratio_sets(pools["train"], pts["train"], n_tr, targets, rng)
    va_sets = build_ratio_sets(pools["val"], pts["val"], n_va, targets, rng)

    os.makedirs(os.path.join(out, "full"), exist_ok=True)
    write(pools["train"], os.path.join(out, "full", "train.csv"))
    write(pools["val"], os.path.join(out, "full", "val.csv"))
    for name in RATIOS:
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        write(tr_sets[name], os.path.join(d, "train.csv"))
        write(va_sets[name], os.path.join(d, "val.csv"))

    meta = {"n_train": n_tr, "n_val": n_va, "seed": a.seed, "pool_seed": a.pool_seed,
            "ratios": RATIOS, "views": a.views,
            "pool_images": {k: int(len(v)) for k, v in pools.items()},
            "pool_patients": {k: int(v.shape[0]) for k, v in pts.items()}}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
