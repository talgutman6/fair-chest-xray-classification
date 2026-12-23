# Gender imbalance in chest X-ray classifiers

Deep Learning 0460217, Technion.

We train classifiers for the 14 NIH ChestX-ray14 findings on training sets with a controlled share of
female images (43 % = natural, 30, 20, 10, 5 %), measure how much the under-represented group (women)
loses, and compare methods that close the gap, on DenseNet-121 and a ViT-S/16.
Full background, design decisions and references: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## Who does what

| area | methods |
|---|---|
| preprocessing + data-level fixes | splits and images; raise women to 50 % of the samples by duplication vs. by augmentation |
| baseline + loss-level fixes | shared training core and plain baseline; group-weighted loss; Group DRO |
| architecture-level fixes | sex head: multitask (use sex) vs. adversarial with gradient reversal (remove sex) |

Everyone runs on the same five ratio sets and is evaluated on the same fixed test set.

## Repository layout

```
preprocessing/          build and verify the data (done, see below)
  make_splits.py        patient-level splits with a controlled female share
  check_splits.py       verifies the splits (leakage, ratios, nesting, per-sex prevalence)
  download_nih.sh       downloads the 12 NIH image archives
  resize_images.py      1024x1024 PNG -> 224x224 uint8 grayscale PNG
  verify_preproc.py     checks the resized images against every split CSV
  logs/                 outputs of the verification runs
src/
  nih_dataset.py        PyTorch Dataset + make_loaders() for the split CSVs
  models.py             backbones (densenet121, vit_s16) + Classifier (disease head, returns logits + features)
  train.py              the shared training loop - every method runs through it unchanged
  evaluate.py           the shared evaluation (per-sex AUC, gap, TPR/FNR/FPR, bootstrap CIs)
  methods/              one file per method; base.py defines the plug-in points, baseline.py is the reference
  smoke_test.py         end-to-end check: data -> DenseNet-121 and ViT-S/16
  image_cache.py        packs the PNGs into one array for fast loading (train.py --cache-dir; speed only)
kaggle/                 running batches of trainings on Kaggle GPUs from your computer (see kaggle/README.md)
tests/
  test_evaluate.py      evaluate.py on synthetic predictions with known answers
  test_plugin.py        a method using every plug-in point runs through train.py (also a worked example)
  test_kaggle.py        the Kaggle pipeline end to end on this machine (cache, batch, restart, entry script)
HYPERPARAMETERS.md      shared settings and experiment rules (agreed by the team, then frozen)
RUNS.md                 log of every Kaggle batch: what ran, which code, status, results
splits/                 the split CSVs (in git, about 68 MB)
data/                   NOT in git: metadata and images (see "Data")
outputs/                NOT in git: training runs
```

## Setup

```bash
uv venv --python 3.13 .venv            # or: python -m venv .venv
uv pip install --python .venv -r requirements.txt
```

On a GPU machine, install the CUDA build of torch / torchvision first (https://pytorch.org/get-started/locally/).

## Data

Images are not in git. Each of us needs the folder `data/NIH/preproc_224x224/` (112,120 PNGs, 224x224,
8-bit grayscale, 3.0 GB). Get it from the team's shared copy, or rebuild it:

```bash
bash preprocessing/download_nih.sh data/NIH/archives      # 12 archives, 42 GB, official NIH links
for i in 01 02 03 04 05 06 07 08 09 10 11 12; do
  mkdir -p data/NIH/raw/images_0$i && tar -xzf data/NIH/archives/images_$i.tar.gz -C data/NIH/raw/images_0$i
done
python preprocessing/resize_images.py --src data/NIH/raw --dst data/NIH/preproc_224x224 --workers 8
python preprocessing/verify_preproc.py --img-dir data/NIH/preproc_224x224 --splits splits
```

Afterwards `data/NIH/archives` and `data/NIH/raw` can be deleted; training only uses the 224x224 files.
519 of the NIH files are RGBA with R = G = B and a fully opaque alpha channel; reading them as grayscale loses nothing.

## Splits

Already generated and committed in `splits/`; no need to rebuild them.

```
splits/test.csv, test_female.csv, test_male.csv   fixed natural test set (22,433 images, 43.5 % women), same for every run
splits/seed{0,1}/full/{train,val}.csv             whole train / val pools (reference)
splits/seed{0,1}/f43|f30|f20|f10|f05/{train,val}.csv   45,737 train / 6,532 val images each
```

- Patient-level split: no patient appears in two of train / val / test.
- Every ratio has the same total size, so only the female share changes.
- Each sex keeps its own real disease distribution.
- The subsets are nested: women(f05) ⊂ … ⊂ women(f43), and men(f43) ⊂ … ⊂ men(f05).
- `seed0` and `seed1` are two independent draws of the ratio subsets; the test set is the same for both.

Columns: `Image Index, path_preproc, Patient ID, Patient Age, Patient Gender, sex_label (1 = female),
View Position, Finding Labels`, 14 one-hot finding columns, `No Finding`.

To rebuild and verify them:

```bash
mkdir -p data && cd data   # metadata: NIH Data_Entry_2017_v2020.csv.gz from torchxrayvision, commit 7d4bc53
git clone --filter=blob:none --no-checkout https://github.com/mlmed/torchxrayvision.git txv
cd txv && git sparse-checkout set torchxrayvision/data && git checkout 7d4bc53f937ddf86c24b2251986cd1adafd6ccab
cp torchxrayvision/data/Data_Entry_2017_v2020.csv.gz .. && cd ../..   # md5 f46907c35dc859ceb79e9210c2071b13
python preprocessing/make_splits.py  --data-entry data/Data_Entry_2017_v2020.csv.gz --out splits --seed 0
python preprocessing/make_splits.py  --data-entry data/Data_Entry_2017_v2020.csv.gz --out splits --seed 1
python preprocessing/check_splits.py --data-entry data/Data_Entry_2017_v2020.csv.gz --splits splits --seed 0
```

With numpy 2.5.3 and pandas 3.0.5 the files are bit-identical (LF line endings; git stores them that way):
`splits/test.csv` 107917fadb809c188346afba904f99e5, `splits/seed0/f43/train.csv` 129f8f81fe72bcee7a714afec930baea.

## Using the data in training

```python
from nih_dataset import make_loaders            # run from src/, or add src/ to the path

train_dl, val_dl, test_dl = make_loaders("splits", "f10", "data/NIH/preproc_224x224", seed=0, batch_size=64)
batch = next(iter(train_dl))
# batch["image"]: B x 3 x 224 x 224 float, batch["label"]: B x 14, batch["sex"]: B (1 = female),
# batch["index"]: row in the CSV, to join predictions back to "Image Index"
```

- Normalisation defaults to ImageNet mean/std, which is right for torchvision DenseNet-121 and timm DeiT-S.
- timm ViT-S `augreg` weights expect mean = std = 0.5. Pass them in:

  ```python
  cfg = timm.data.resolve_data_config(model=vit)
  make_loaders(..., mean=cfg["mean"], std=cfg["std"])
  ```
- Training-time augmentation (flip + affine, as in chexploration) is applied in the loader, the same for every method.

## Training

```bash
python src/train.py --ratio f10 --seed 0 --backbone densenet121 --method baseline
python src/train.py --ratio f10 --seed 0 --backbone vit_s16     --method baseline
# quick check on a CPU: add  --limit-train 256 --limit-eval 256 --epochs 1
```

- Run from the repo root. Defaults: `--img-dir data/NIH/preproc_224x224 --splits splits --out outputs`.
- `--seed` picks both the split draw (`splits/seed<k>`) and the training seed.
- Mixed precision is used automatically on a GPU.
- Method knobs go in `--method-args '{"lam": 0.1}'`.
- Use `--tag` to keep a hyper-parameter variant in its own folder.

**Shared settings, the same for every method.** These are starting values; confirm them as a team, then freeze them.
The full list, the evaluation rules, the method knobs and the open decisions are in [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

| | DenseNet-121 | ViT-S/16 |
|---|---|---|
| optimizer | Adam, lr 1e-4, no weight decay | AdamW, lr 5e-5, weight decay 0.05 |
| schedule | lr × 0.1 when val loss stops improving (patience 1) | 1-epoch warm-up, then cosine |
| both | batch 64, at most 20 epochs, early stop after 3 epochs without improvement | |

**Checkpoint rule:** the lowest validation BCE of the disease head. This is the same rule for every method, so methods are compared on equal terms.

**Output** of each run, in `outputs/<backbone>/<method>[-<tag>]/<ratio>/seed<k>/`:

| file | content |
|---|---|
| `config.json` | all settings, versions, git commit, best epoch, timings |
| `log.csv` | per epoch: train loss (+ method extras), val loss, val macro-AUC, lr, seconds |
| `best.pt` | the best checkpoint (not in git) |
| `predictions_val.csv`, `predictions_test.csv` | `Image Index, Patient ID, sex_label`, then `label_*`, `prob_*`, `logit_*` for the 14 findings |
| `features_val.npy`, `features_test.npy` | penultimate features (1024-d DenseNet / 384-d ViT, float16), same row order as the predictions; for PCA / t-SNE / sex probe |

## Evaluation

```bash
python src/evaluate.py outputs/densenet121/baseline/f10/seed0        # one run -> metrics.json
python src/evaluate.py outputs --summary results/summary.csv         # every run, one CSV row each
```

Everything is computed on the fixed test set:

- **AUC per finding**, then macro-averaged over 13 findings. Hernia is reported separately, because it has too few positive women. The macro-AUC is given for all images, for women and for men.
- **Gap** = AUC(men) − AUC(women). **Worst-group AUC** = the lower of the two.
- **Operating point:** one threshold per finding, chosen on the overall validation set at FPR = 20 %, then applied to each sex. This gives TPR (sensitivity), FNR = 1 − TPR (missed disease) and FPR (false alarms).
- **95 % confidence intervals** from a patient-level bootstrap: 1000 resamples, patients drawn within each sex. A gap counts as real only if its interval excludes 0.

## Adding a method

1. Create `src/methods/<name>.py` with a subclass of `Method` (see `src/methods/base.py`), and register it in `src/methods/__init__.py`.
2. Override only the plug-in points you need. `train.py` stays unchanged.

| plug-in point | typical use |
|---|---|
| `setup(train_dataset)` | count women / men (`train_dataset.sex`) for loss weights |
| `train_sampler(dataset)` | 50/50 weighted sampler; keep `num_samples=len(dataset)` so the epoch length matches the baseline |
| `wrap_train_dataset(dataset)` | extra per-image augmentation for women; keep the length and the row order |
| `transform_batch(batch)` | batch-level changes on the device, e.g. mixup within women |
| `extra_modules(feat_dim)` | a sex head on `outputs["features"]` (multitask / adversarial) |
| `loss(batch, outputs, modules, progress)` | the training loss; return `loss` or `(loss, {name: value})` to log extras; `progress` goes 0 → 1, e.g. for the gradient-reversal λ ramp |

`bce_per_sample(logits, labels)` in `base.py` gives one loss per image, useful for weighting and Group DRO.
`tests/test_plugin.py` is a worked example that uses every plug-in point.

## Branch workflow

```bash
git checkout main && git pull
git checkout -b data-methods            # or loss-methods / model-methods
# add src/methods/<name>.py, register it, train with --method <name>
git push -u origin data-methods         # open a pull request into main when a method works
```

- Method code lives in `src/methods/` only.
- A change to the shared core (`train.py`, `evaluate.py`, `models.py`, `nih_dataset.py`) goes in its own pull request that all three agree on.
- Merge `main` into your branch regularly.
- Never commit images, checkpoints or `outputs/`. Share run folders outside git, and commit only summary tables and figures.

## Tests

```bash
python tests/test_evaluate.py                         # seconds, no images needed
python tests/test_plugin.py --backbone densenet121    # tiny CPU training, needs the images
```

## Verification status (2026-12-15)

- **Splits:** `check_splits.py` passes for seeds 0 and 1. Every number matches the expected output in PROJECT_CONTEXT.md.
- **Images:** `verify_preproc.py` passes. 112,120 images, none missing from any split CSV, none corrupt or blank.
- **Networks:** `src/smoke_test.py --ratio f05` passes:
  - batch shapes are right, and labels and sex match the CSVs;
  - loss falls on a fixed batch for both DenseNet-121 (0.73 → 0.18) and ViT-S/16 (0.77 → 0.02);
  - the penultimate features come out at 1024-d (DenseNet) and 384-d (ViT CLS).
- **Compute:** a CPU step of 32 images takes about 7 s, so training has to run on a GPU.
- **Shared core:**
  - `train.py` runs end to end on CPU for both backbones and writes every output file.
  - `evaluate.py` reads those outputs back.
  - `tests/test_evaluate.py` passes. Perfect scores give AUC 1, random scores give AUC 0.50 and an FPR of 0.20 at the threshold, and a built-in gap is detected with a CI excluding 0.
  - `tests/test_plugin.py` passes on both backbones. A 50/50 sampler moves women from 5 % to 46 % of each batch, and the sex head trains and is saved.

Logs: [preprocessing/logs/](preprocessing/logs/).
