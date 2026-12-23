# Project context – Gender imbalance in chest X-ray classifiers

**Course:** Deep Learning 0460217, Technion
**Student:** Tal Gutman, working with teammates
**Context:** This file summarises a long planning session in the Claude app. It is the starting point for continuing the work in VS Code.

---

## 0. Notes for Claude Code (read first)

- **Language:** The user writes in Hebrew, so answer in Hebrew.
  - Hebrew and English mixed in the same line renders badly, and the user asked to avoid it. Start every line or bullet with Hebrew. Keep English terms (model names, acronyms) in the middle of a sentence, never at its start or end. Put code, paths and commands in code blocks.
  - Explain technical abbreviations the first time you use them, in plain words. The user said acronyms like AUC/TPR meant nothing to them until they were explained.
- **Preprocessing:** It was designed, implemented and verified in the earlier session, on the real NIH metadata. Section 7 reproduces it **exactly**, with the full code and the expected outputs. Do not redesign it; recreate the files and check that the outputs match.
- **Images:** The NIH images were *not* available in the earlier session, only the metadata CSV. The resize script was tested on synthetic images only.
- **Untested code:** `nih_dataset.py` was syntax-checked but never executed, because PyTorch was not installed there. Run a smoke test first.

---

## 1. Goal and research question

**Topic.** Demographic (sex) bias in deep-learning models that diagnose 14 findings from frontal chest X-rays.

**Goal.**
- Quantify how much a controlled shortage of female images in the training set hurts diagnosis of women, the minority group.
- Compare approaches that reduce the gap, on two fundamentally different architectures.
- Explain *why* each approach works, using analysis of the learned representations.

**Framing** (agreed after discussion). No large public chest X-ray dataset has a strong natural female minority (see section 6). So the project is framed as *a controlled study of which methods protect an under-represented demographic group, with sex as the test case*. This is the same methodology as Larrazabal et al., who created the imbalance artificially. An optional extension tests the winning method on a natural minority (section 9).

---

## 2. Background papers (attached to the original session)

1. **Larrazabal, Nieto, Peterson, Milone, Ferrante (2020).** *Gender imbalance in medical imaging datasets produces biased classifiers for computer-aided diagnosis.* PNAS 117(23):12592–12594.
   - DOI: https://doi.org/10.1073/pnas.1919012117 · code: https://github.com/N-Nieto/GenderBias_CheXNet
   - **Method:** DenseNet-121, plus ResNet and Inception-v3, trained on NIH ChestX-ray14 and CheXpert with 0/25/50/75/100 % women.
   - **Finding:** an under-represented sex gets lower AUC. A 50/50 model is as good as single-sex models for both sexes.
2. **Glocker, Jones, Bernhardt, Winzeck (2023).** *Algorithmic encoding of protected characteristics in chest X-ray disease detection models.* eBioMedicine 89:104467.
   - DOI: https://doi.org/10.1016/j.ebiom.2023.104467 · code: https://github.com/biomedia-mira/chexploration
   - **Main argument:** training a new head on a frozen backbone ("SPLIT") is not enough to decide whether a model *uses* sex or race. Even an ImageNet-only backbone predicts them.
   - **Proposed tools instead:** test-set resampling, multitask learning, and unsupervised inspection of features (PCA, t-SNE, Kolmogorov–Smirnov tests).
   - **Findings:** the "no finding" gap mostly disappears after resampling. A real gap remains for pleural effusion in Black patients.

---

## 3. Decisions made in the session

| topic | decision |
|---|---|
| dataset | NIH ChestX-ray14 is primary; it matches Larrazabal and has sex for every image. A small CheXpert version is optional, for generalisation. |
| imbalance | Controlled female share: **43 % (natural), 30, 20, 10, 5 %**. Total training size is fixed across ratios, so data quantity does not confound the result. |
| disease distribution | **Each sex keeps its own real disease distribution.** Larrazabal forced women's counts to equal men's; we deliberately do not. |
| test set | **One fixed, natural test set for all runs** (≈43.5 % women), also stored split by sex. |
| architectures | DenseNet-121 is the main architecture, on the full grid. A ViT-S/16 or DeiT-S (ImageNet-pretrained, via `timm`) runs all methods on **only the 10 % and 50 %/43 % ratios**, to save compute. Neither paper used a transformer; this is the original contribution. |
| methods | Originally 5. The *men-undersampling* method was **dropped**: it throws data away, and loss re-weighting is its "soft" version. Final: 4 approaches (section 4). |
| metrics | Per-sex AUC and the gap; sensitivity and false-positive rate at a fixed threshold; overall and worst-group AUC; seeds with bootstrap confidence intervals. Not accuracy. |
| analysis | PCA/t-SNE of penultimate features coloured by sex and disease; a linear sex probe; KS tests on score distributions (Glocker's toolkit). |

---

## 4. The four approaches

The base loss is binary cross-entropy (BCE) over 14 sigmoid outputs, averaged over labels:

```
L_BCE = -(1/14) * sum_k [ y_k log p_k + (1 - y_k) log(1 - p_k) ]
```

1. **Baseline.** Train normally on the imbalanced set.
2. **Data-level fix.** Increase the number of female images in two variants: plain duplication (oversampling) vs. augmentation of female images (geometric and intensity changes, plus mixup within the female group). Comparing the two shows whether augmentation adds information or only repeats it. The baseline augmentation must be identical in every method.
3. **Loss-level fix.**
   - (a) Group weighting: each sample is weighted inversely to its group size.
   - (b) **Group DRO** (Sagawa et al. 2020): keep a weight q_g for each group, update `q_g <- q_g * exp(eta * L_g)` and minimise `L = sum_g q_g * L_g`. This optimises the worst group.
4. **Architecture-level fix.** A small sex head (2-layer MLP) sits on the same feature vector, next to the 14-class disease head. Sex labels are used only in training.
   - (a) **Exploit sex (multitask):** `L = L_disease + lambda * L_sex`.
   - (b) **Remove sex (adversarial):** put a gradient-reversal layer (Ganin & Lempitsky 2015) between the features and the sex head. In effect, `L = L_disease - lambda * L_sex` for the backbone. Ramp `lambda` up from 0.
   - Afterwards, verify removal with a linear sex probe, whose AUC should be about 0.5.

   ```python
   class GradReverse(torch.autograd.Function):
       @staticmethod
       def forward(ctx, x, lam):
           ctx.lam = lam
           return x.view_as(x)
       @staticmethod
       def backward(ctx, g):
           return -ctx.lam * g, None

   h = backbone(x)
   disease_logits = disease_head(h)
   sex_logits = sex_head(GradReverse.apply(h, lam))   # adversarial
   # sex_logits = sex_head(h)                         # multitask
   ```

The ViT simply **replaces the backbone**. Heads, losses and methods are unchanged, so write the code modularly. For ViT use AdamW, a lower learning rate and warm-up. The questions the ViT answers:
- Is its gap curve steeper (transformers are data-hungry)?
- Does augmentation help it more?
- Does it encode sex more strongly?
- Optional: compare attention maps with DenseNet saliency maps.

---

## 5. Metrics and analysis (plain-language definitions)

- **Sensitivity (TPR, true positive rate):** of the truly sick, the share the model flags.
- **False-positive rate (FPR):** of the truly healthy, the share wrongly flagged.
- **ROC curve:** sensitivity against FPR, swept over all thresholds.
- **AUC (area under the ROC curve):** the probability that a random sick image scores higher than a random healthy one. 0.5 is chance and 1 is perfect. It does not depend on a threshold and is robust to rare labels.
- **Per-sex AUC:** macro-average over findings, computed separately for women and men. **Gap = AUC(men) − AUC(women).**
- **Fixed-threshold check** (Glocker): choose one threshold on validation, for example FPR = 20 %, and apply it to each group. Lower sensitivity for women means under-diagnosis even when AUCs are similar.
- **Also report** overall AUC and worst-group AUC. Closing the gap by hurting men is not a success.
- **Statistics:** 3 seeds, and bootstrap confidence intervals on the test set (resample with replacement about 1000 times). A gap counts as real only if its interval excludes 0.
- **Hernia:** too rare for reliable per-sex AUC in small sets (only 4–6 positive women in the 5 % set). Report a 13-finding macro-AUC, or flag Hernia separately.
- **Main figure:** x = female share in training, y = AUC gap, one line per method and architecture.
- **Representation analysis:** extract the penultimate features (1024-d for DenseNet; the CLS token for ViT), standardise, then PCA/t-SNE coloured by sex and by disease.
  - If the sex direction aligns with the disease direction, that is a possible bias source.
  - Add a linear sex probe and KS tests on per-group score distributions.

---

## 6. Data facts found during the session

- **No large public chest X-ray dataset has a strong natural female minority.**
  - Yi et al. 2022 (*Demographic reporting in publicly available chest radiograph data sets*) reviewed 13 datasets: on average 55.2 % male, ranging 47.8–69.7 %.
  - NIH has 56.5 / 43.5 % (M/F); CheXpert about 59 / 41 %; PadChest about 50 / 50 %.
  - UKA-CXR has about 35 % women but is not public.
- **Natural imbalance at the disease level does exist.** In PadChest, COPD signs appear in 21.8 % of male vs. 6.8 % of female images.
- **Real NIH per-sex differences** (image-level prevalence, women vs. men; this is why each sex keeps its own distribution):

  | finding | women | men |
  |---|---|---|
  | Cardiomegaly | 3.01 % | 2.06 % |
  | Emphysema | 1.86 % | 2.54 % |
  | Pneumothorax | 5.30 % | 4.29 % |
  | Mass | 4.62 % | 5.57 % |
  | Hernia | 0.27 % | 0.15 % |
  | Effusion | 12.06 % | 11.74 % |
  | No Finding | 54.20 % | 53.56 % |

- **NIH structure:** 112,120 images; 30,805 patients; up to 184 images per patient, with heavy follow-up patients. About 47 % of female pneumothorax images come from patients with ≥20 images. Sex is constant within each patient.
- **What the Larrazabal splits look like** (checked in their repo, folder `Cross_validation_splits/`):
  - The repo contains only the 0 % and 100 % female splits (20 folds). There is **no script that creates splits**, and no 25/50/75 % splits.
  - Each fold has train 33,998, dev 4,859 and test 9,711 images per sex.
  - Per-disease positive counts in the female training set were **matched to the male set**, e.g. Effusion 4,972 vs 4,990.
  - Train patients have about 6.4 images each; test patients about 1.4.
- **chexploration code** (`prediction/chexpert.disease.py`, PyTorch Lightning):
  - Offline resize to 224×224, pseudo-RGB (one channel repeated 3 times).
  - Augmentation: horizontal flip and RandomAffine (15°, scale 0.9–1.1) with p = 0.5.
  - BCE loss; DenseNet-121 from torchvision with the classifier replaced.
  - **No ImageNet normalisation:** raw 0–255 floats go into the network.
  - Uses the **old Lightning API** (`gpus=`, multiple optimizers with `optimizer_idx`). Pin `pytorch-lightning<2.0`, or port it to Lightning 2 or a plain PyTorch loop (recommended, because the methods need custom losses).
  - Use `weights="IMAGENET1K_V1"` instead of the deprecated `pretrained=True`.
  - Its multitask script (`chexpert.multitask.py`) is a ready template for approach 4a.

---

## 7. PREPROCESSING – exact reproduction

### 7.1 What it produces

```
splits/test.csv  test_female.csv  test_male.csv      # fixed, natural (43.5 % women), same for every run
splits/seed0/full/{train,val}.csv                     # whole train/val pools - "original" reference
splits/seed0/f43|f30|f20|f10|f05/{train,val}.csv      # 45,737 train / 6,532 val images each
splits/seed0/meta.json, prevalence_report.csv
splits/seed1/...                                      # second independent draw (same test set)
```

**CSV columns:**

```
Image Index, path_preproc, Patient ID, Patient Age, Patient Gender, sex_label,
View Position, Finding Labels, <14 one-hot columns>, No Finding
```

- `sex_label`: 1 = female, 0 = male.
- The format works with both code bases. GenderBias/CheXNet-Keras need `Image Index` and the one-hot columns; chexploration needs `path_preproc` and `sex_label`.

### 7.2 Method (why it looks like this)

1. **Pools.** A patient-level split into test, val and train (≈20 / 10 / 70 % of images), done **separately for each sex**.
   - The patients of one sex are put in a **greedy order**: candidates arrive in stratified random order (strata = sex × the patient's rarest finding).
   - At each step, out of the next 256 candidates, the algorithm appends the patient who brings the running image-level prevalence closest to that sex's real prevalence. The prevalence covers the 14 findings, *No Finding* and the AP-view share; distances are scaled by the binomial std.
   - Every prefix of the order therefore matches the target, and the pools are contiguous blocks of it. No patient is in two pools.
2. **Ratio subsets.** Every ratio uses the same total N, the largest that fits (the 5 % set needs almost all men).
   - Women are a prefix of a greedy order of the female train patients, and men likewise.
   - The subsets are therefore **nested**: women(5 %) ⊂ … ⊂ women(43 %), and men(43 %) ⊂ … ⊂ men(5 %).
   - The last patient may be cut to hit the exact count; that patient stays in train only.
   - The val set of each ratio is built the same way from the val pool.
3. **Why greedy and not random.** With plain stratified patient sampling, the 5 % set got 3.4 % pneumothorax instead of 5.3 %. Its mean distance to real women was 0.56 percentage points, almost as far as to men (0.80). Heavy follow-up patients cause this.
   - Greedy with 64 candidates reduced the distance to 0.16; with 256 candidates, to about 0.1.
   - Adding the AP/PA share to the target fixed a drift in the small sets (they had 67 % PA instead of 62 %).
4. **Seeds.** `--pool-seed 2026` fixes the pools and the test set, so it must stay constant. `--seed` gives an independent draw of the ratio subsets.

### 7.3 Environment used

- Versions: Python 3.13.18, pandas 3.0.5, numpy 2.5.3, OpenCV 5.0.0 (also needs scikit-image, torch and torchvision for the dataset).
- The algorithm is deterministic given the seeds. **Bit-identical CSVs** (the md5 values in 7.6) are expected only with the same pandas/numpy versions and metadata file.
- With other versions, the numbers in 7.6 should still match to within about ±0.05 percentage points, and all checks must pass.

### 7.4 Get the metadata file

Use the **NIH `Data_Entry_2017_v2020.csv`**, the same file used in the session.

- **Option A** (used in the session): download it from torchxrayvision (commit `7d4bc53f937ddf86c24b2251986cd1adafd6ccab`):

  ```bash
  git clone --depth 1 --filter=blob:none --sparse https://github.com/mlmed/torchxrayvision.git txv
  cd txv && git sparse-checkout set torchxrayvision/data && cd ..
  cp txv/torchxrayvision/data/Data_Entry_2017_v2020.csv.gz .
  md5sum Data_Entry_2017_v2020.csv.gz        # expected f46907c35dc859ceb79e9210c2071b13
  zcat Data_Entry_2017_v2020.csv.gz | md5sum # expected 27d223bb367648f1fd40e28dd42a0af3 (112,121 lines incl. header)
  ```
- **Option B:** use the same file from the official NIH box (link in section 11), together with the images.
  - The scripts accept `.csv` or `.csv.gz`.
  - Older files that name the column "Patient Sex" are renamed automatically.

### 7.5 Create the four files (verbatim)

#### `make_splits.py`

```python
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
```

#### `check_splits.py`

```python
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
```

#### `resize_images.py`

Adapted from the preprocessing cell of `chexploration/notebooks/chexpert.sample.ipynb`.

```python
"""
resize_images.py - one-off offline resize of the NIH images to 224x224 uint8 PNG.

Same idea as the preprocessing cell in chexploration/notebooks/chexpert.sample.ipynb
(resize once, save to 'preproc_224x224/', train from the small files), but with OpenCV
(INTER_AREA, much faster than skimage) and multiprocessing.

The NIH zip files unpack to images_001/images/*.png ... images_012/images/*.png;
this script searches the input folder recursively, so any layout works.
A few NIH images are RGBA - reading as grayscale handles them.

Usage:  python resize_images.py --src /data/NIH --dst /data/NIH/preproc_224x224 --workers 8
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2

SIZE = 224


def work(args):
    src, dst = args
    if os.path.exists(dst):
        return 0
    img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return f"cannot read {src}"
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, img)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = glob.glob(os.path.join(a.src, "**", "*.png"), recursive=True)
    files = [f for f in files if os.path.abspath(os.path.dirname(f)) != os.path.abspath(a.dst)]
    jobs = [(f, os.path.join(a.dst, os.path.basename(f))) for f in files]
    with Pool(a.workers) as p:
        res = p.map(work, jobs, chunksize=256)
    errors = [r for r in res if isinstance(r, str)]
    print(f"found {len(files)} images, resized {sum(r == 1 for r in res)}, errors {len(errors)}")
    for e in errors[:20]:
        print(e)


if __name__ == "__main__":
    main()
```

#### `nih_dataset.py`

Adapted from `CheXpertDataset` in `chexploration/prediction/chexpert.disease.py`. Not executed yet; smoke-test it first.

```python
"""
nih_dataset.py - PyTorch Dataset / DataLoaders for the CSVs from make_splits.py.

Adapted from CheXpertDataset in chexploration/prediction/chexpert.disease.py with three changes:
  1. the 14 NIH labels instead of the 14 CheXpert labels;
  2. the image is scaled to [0,1] and normalised with ImageNet mean/std (the DenseNet weights are
     ImageNet-pretrained; GenderBias_CheXNet does this, chexploration feeds raw 0-255 values);
  3. the batch also carries 'sex' (0 = male, 1 = female) for per-group metrics, loss re-weighting,
     Group DRO and the sex head (multitask / adversarial), plus 'index' to join predictions to the CSV.

The returned dict keeps chexploration's keys ('image', 'label'), so its DenseNet LightningModule
and its test()/embeddings() functions work unchanged with num_classes = 14.
"""
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from skimage.io import imread
from torch.utils.data import DataLoader, Dataset

CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
           "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
           "Pleural_Thickening", "Hernia"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class NIHDataset(Dataset):
    def __init__(self, csv_file, img_dir, augmentation=False, pseudo_rgb=True, normalize=True):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.do_augment = augmentation
        self.pseudo_rgb = pseudo_rgb
        self.normalize = normalize
        # same augmentation as chexploration (GenderBias_CheXNet uses only the horizontal flip)
        self.augment = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply(transforms=[T.RandomAffine(degrees=15, scale=(0.9, 1.1))], p=0.5),
        ])
        self.paths = [os.path.join(img_dir, p) for p in self.data["path_preproc"]]
        self.labels = self.data[CLASSES].to_numpy(dtype="float32")
        self.sex = self.data["sex_label"].to_numpy(dtype="int64")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        image = imread(self.paths[i]).astype(np.float32) / 255.0   # 224x224 uint8 -> [0,1]
        if image.ndim == 3:                                           # safety for RGB(A) files
            image = image[..., 0]
        image = torch.from_numpy(image).unsqueeze(0)                  # 1 x H x W
        if self.do_augment:
            image = self.augment(image)
        if self.pseudo_rgb:
            image = image.repeat(3, 1, 1)
            if self.normalize:
                image = (image - IMAGENET_MEAN) / IMAGENET_STD
        return {"image": image,
                "label": torch.from_numpy(self.labels[i]),
                "sex": torch.tensor(self.sex[i]),
                "index": torch.tensor(i)}


def make_loaders(splits_root, ratio, img_dir, seed=0, batch_size=64, num_workers=4):
    """ratio: 'full', 'f43', 'f30', 'f20', 'f10' or 'f05'."""
    d = os.path.join(splits_root, f"seed{seed}", ratio)
    train = NIHDataset(os.path.join(d, "train.csv"), img_dir, augmentation=True)
    val = NIHDataset(os.path.join(d, "val.csv"), img_dir)
    test = NIHDataset(os.path.join(splits_root, "test.csv"), img_dir)
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers, generator=g, drop_last=True),
            DataLoader(val, batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(test, batch_size, shuffle=False, num_workers=num_workers))
```

### 7.6 Run and verify

```bash
python make_splits.py  --data-entry Data_Entry_2017_v2020.csv.gz --out splits --seed 0   # ~1-2 min on CPU
python make_splits.py  --data-entry Data_Entry_2017_v2020.csv.gz --out splits --seed 1
python check_splits.py --data-entry Data_Entry_2017_v2020.csv.gz --splits splits --seed 0
python check_splits.py --data-entry Data_Entry_2017_v2020.csv.gz --splits splits --seed 1
```

**Expected `splits/seed0/meta.json`** (must match exactly):

```json
{
  "n_train": 45737,
  "n_val": 6532,
  "seed": 0,
  "pool_seed": 2026,
  "ratios": {
    "f43": 0.43,
    "f30": 0.3,
    "f20": 0.2,
    "f10": 0.1,
    "f05": 0.05
  },
  "views": null,
  "pool_images": {
    "train": 78443,
    "val": 11244,
    "test": 22433
  },
  "pool_patients": {
    "train": 20942,
    "val": 3122,
    "test": 6741
  }
}
```

**Expected output of `check_splits.py --seed 0`:**

```
test F: mean |prevalence - population| = 0.09 pct points (max 0.29)
test M: mean |prevalence - population| = 0.05 pct points (max 0.21)
test: 22433 images, female share 0.435

Training sets - female disease prevalence (%), compared with all women / all men in NIH
              all women  all men   full    f43    f30    f20    f10    f05
Cardiomegaly       3.01     2.06   3.04   3.06   3.05   3.01   2.56   2.89
Emphysema          1.86     2.54   1.89   1.87   1.85   1.79   1.86   1.79
Pneumothorax       5.30     4.29   5.31   5.29   5.28   5.30   5.31   5.25
Mass               4.62     5.57   4.62   4.49   4.58   4.61   4.61   4.63
Hernia             0.27     0.15   0.28   0.27   0.25   0.28   0.31   0.22
Effusion          12.06    11.74  12.03  11.90  11.95  11.92  12.02  11.46
No Finding        54.20    53.56  54.23  54.20  54.03  54.21  54.18  53.91

Mean |female prevalence - all women| vs |female prevalence - all men| over 14 findings (pct points)
  full  women: to-women 0.01  to-men 0.55 | men: to-men 0.01 | n_women=34106, Hernia+ women=94
  f43   women: to-women 0.05  to-men 0.56 | men: to-men 0.04 | n_women=19667, Hernia+ women=54
  f30   women: to-women 0.04  to-men 0.54 | men: to-men 0.02 | n_women=13721, Hernia+ women=34
  f20   women: to-women 0.04  to-men 0.53 | men: to-men 0.02 | n_women=9147, Hernia+ women=26
  f10   women: to-women 0.05  to-men 0.51 | men: to-men 0.01 | n_women=4574, Hernia+ women=14
  f05   women: to-women 0.13  to-men 0.49 | men: to-men 0.02 | n_women=2287, Hernia+ women=5

sizes: {'full': (78443, 11244), 'f43': (45737, 6532), 'f30': (45737, 6532), 'f20': (45737, 6532), 'f10': (45737, 6532), 'f05': (45737, 6532)}
ALL CHECKS PASSED
```

**Expected md5** (only with identical pandas/numpy versions):

```
107917fadb809c188346afba904f99e5  splits/test.csv
129f8f81fe72bcee7a714afec930baea  splits/seed0/f43/train.csv
b004c63a5e310b45e8f8c7049fe41bbc  splits/seed0/f05/train.csv
a93363cb8adf43e9696ac2bbce75c14a  splits/seed1/f05/train.csv
```

### 7.7 Images

1. Download the 12 NIH image zips (about 42 GB). Each unpacks to `images_0XX/images/*.png`, 1024×1024, 8-bit; a few files are RGBA.
2. Resize them once:
   ```bash
   python resize_images.py --src /data/NIH --dst /data/NIH/preproc_224x224 --workers 8
   ```
   - The script searches recursively and skips files that already exist, so it is safe to re-run.
   - Expect "found 112120 images".
3. `path_preproc` in the CSVs is the bare file name, so pass `img_dir=/data/NIH/preproc_224x224` to `NIHDataset`.

### 7.8 Connecting to the DenseNet (next step)

1. Clone chexploration and take `DenseNet` from `prediction/chexpert.disease.py`, with `num_classes=14`.
2. Replace its dataset with `nih_dataset.NIHDataset`, or use `make_loaders(splits_root, ratio, img_dir, seed)`.
3. Choose the Lightning setup (see section 6), then run a smoke test: one epoch on a few hundred images of `f43`. Check tensor shapes (B×3×224×224, labels B×14, sex B) and that the loss decreases.
4. Evaluate on `test_female.csv` and `test_male.csv` separately, and keep the predictions joined to `Image Index`.
5. Normalisation: `NIHDataset` uses [0,1] scaling plus ImageNet mean/std, as GenderBias does; chexploration feeds raw 0–255. Keep one choice fixed for all runs.

---

## 8. Experiment grid and compute

- **Full grid:** about 7 configurations (baseline + 2 variants × 3 approaches) × 5 ratios × 3 seeds × 2 architectures ≈ 170+ runs, which is too many.
- **Plan:** DenseNet on everything; ViT on the 10 % and 43 % ratios only. That is about 85 runs; add ratios if time allows.
- **Time per run:** neither paper reports training time; an earlier estimate of about 2 h per run in the chat was *not* verified. Measure the time per epoch in the smoke test and multiply by the run count before committing to the grid. Use mixed precision and the pre-resized images.
- **Measured (2026-12-22/23, Kaggle T4, mixed precision):** 1 DenseNet-121 epoch on 45,737 images ≈ 3.9 min; a full run (8–10 epochs with early stopping, plus evaluation) took 31–38 min. Two runs at a time on the two T4s, with no slowdown. 10 runs used 3.2 GPU-hours, so Kaggle's 30 GPU-hours a week cover about 90 DenseNet runs. All runs are logged in `RUNS.md`.

---

## 9. Optional extensions (if time allows)

- **External validation on a natural imbalance.**
  - The Shenzhen TB set: 662 images; 442 men, 213 women, 7 unknown; binary TB label, so it needs separate training. Small, so confidence intervals will be wide.
  - Or CheXpert race: Black patients are about 7 %, and Glocker found a real gap for pleural effusion. The race labels come in a separate file that needs registration; check access early.
- **Disease-level natural imbalance:** PadChest COPD. It needs a request form, so check access early.
- MIMIC-CXR needs PhysioNet credentialing, so avoid it.

---

## 10. Proposal text (Hebrew, as last agreed; the submitted .docx template had a one-page limit)

**שם הפרויקט**
השפעת חוסר איזון מגדרי בדאטה על מסווגי רנטגן חזה, והשוואה בין גישות לצמצום הפער

**תיאור ותוכנית**

**מטרה:** לכמת כמה חוסר איזון מגדרי בסט האימון פוגע באבחון של קבוצת המיעוט, נשים, ולהשוות שלוש גישות שונות מהותית לצמצום הפער: תיקון בדאטה, תיקון בפונקציית ההפסד ותיקון בארכיטקטורה. כל הניסויים ירוצו על רשת קונבולוציה DenseNet-121 ועל טרנספורמר ויזואלי קטן, שתיהן מאותחלות מאימון מקדים. בעבודות הקודמות נבדקו רק רשתות קונבולוציה.

**דאטה:** המאגר NIH ChestX-ray14 משמש כמאגר ראשי, והגרסה המוקטנת של CheXpert משמשת לבדיקת הכללה. ההכנה כוללת:
- חלוקה לפי מטופל.
- הקטנה מראש ל־224 ונרמול.
- סטי אימון בגודל קבוע עם 43%, 30%, 20%, 10% ו־5% נשים, כשכל מין שומר על התפלגות המחלות האמיתית שלו.
- הערכה על סט בדיקה טבעי וקבוע.

**שיטות:** ההפסד הבסיסי הוא אנטרופיה צולבת בינארית על 14 יציאות.
1. **קו בסיס:** אימון רגיל.
2. **תיקון בדאטה:** הגדלת מספר תמונות הנשים, בשכפול פשוט מול אוגמנטציה ושיטת mixup.
3. **תיקון בהפסד:** שקלול הפוך לגודל הקבוצה, מול שיטת Group DRO.
4. **תיקון בארכיטקטורה:** ראש לחיזוי מין, בגרסה שמנצלת את מידע המין ובגרסה שמסירה אותו בעזרת היפוך גרדיאנט.

**מדדים וניתוח:**
- ערך AUC לכל מין, והפער ביניהם.
- רגישות ושיעור התראות שווא בסף קבוע.
- כמה זרעים עם רווחי סמך.
- עקומת הפער מול אחוז הנשים.
- ניתוח ייצוגים בהורדת ממדים.

**אתגרים:**
- עלות חישוב.
- רעש בתוויות.
- הטרנספורמר זקוק להרבה דאטה.

**עבודה קודמת:** המאמר של Larrazabal וחבריו הראה את הפגיעה, אך לא בדק תיקון. המאמר של Glocker וחבריו הציע כלי ניתוח. נשחזר, נשווה גישות וארכיטקטורות, ונשתמש בכלי הניתוח.

**הערכה בעזרת בינה מלאכותית:**

*האם הרעיון היה פשוט מדי?* חלקית. תכננו רשת אחת וחמש שיטות על המאגר המלא, שבו יש כ־43% נשים, ולכן ייתכן שאין פער לתקן. בנוסף, דיוק אינו מדד מתאים, ושיטת הורדת הגברים זורקת דאטה, ולכן השמטנו אותה.

*מה הוצע להוסיף?*
- חוסר איזון מבוקר ועקומת פער.
- הפרדה בין שכפול לאוגמנטציה.
- שיטת Group DRO.
- השוואה בין ניצול מידע המין להסרתו.
- טרנספורמר ויזואלי.
- מדדים לכל קבוצה עם רווחי סמך.
- ניתוח ייצוגים.

---

## 11. Links and references

**Papers**
- Larrazabal et al. 2020, PNAS: https://doi.org/10.1073/pnas.1919012117
- Glocker et al. 2023, eBioMedicine: https://doi.org/10.1016/j.ebiom.2023.104467
- Sagawa et al. 2020, *Distributionally Robust Neural Networks for Group Shifts* (Group DRO): https://arxiv.org/abs/1911.08731
- Ganin & Lempitsky 2015, *Unsupervised Domain Adaptation by Backpropagation* (gradient reversal): https://arxiv.org/abs/1409.7495
- Zhang et al. 2018, *mixup: Beyond Empirical Risk Minimization*: https://arxiv.org/abs/1710.09412
- Dosovitskiy et al. 2021, *An Image is Worth 16x16 Words* (ViT): https://arxiv.org/abs/2010.11929
- Wang et al. 2017, *ChestX-ray8* (the NIH dataset): https://arxiv.org/abs/1705.02315
- Yi et al. 2022, *Demographic Reporting in Publicly Available Chest Radiograph Data Sets*: source of the sex-distribution survey numbers.
- Jaeger et al. 2014, *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases* (Shenzhen / Montgomery): https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233

**Code** (with the commits read in the session)
- https://github.com/N-Nieto/GenderBias_CheXNet (`bb37cfa`): Keras, splits only for 0/100 % women
- https://github.com/biomedia-mira/chexploration (`faf41b3`): PyTorch Lightning DenseNet, multitask, analysis notebooks
- https://github.com/brucechou1983/CheXNet-Keras (`b80afc8`): base of GenderBias; CSV format origin
- https://github.com/mlmed/torchxrayvision (`7d4bc53`): source of `Data_Entry_2017_v2020.csv.gz`
- https://github.com/huggingface/pytorch-image-models (`timm`): ViT-S/16 and DeiT-S pretrained weights

**Data**
- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC (mirror: https://www.kaggle.com/datasets/nih-chest-xrays/data)
- CheXpert: https://stanfordmlgroup.github.io/competitions/chexpert/
- Shenzhen / Montgomery TB sets: https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html
