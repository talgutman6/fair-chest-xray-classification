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
  smoke_test.py         end-to-end check: data -> DenseNet-121 and ViT-S/16
splits/                 the split CSVs (in git, about 68 MB)
data/                   NOT in git: metadata and images (see "Data")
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

## Verification status (2026-12-15)

- **Splits:** `check_splits.py` passes for seeds 0 and 1. Every number matches the expected output in PROJECT_CONTEXT.md.
- **Images:** `verify_preproc.py` passes. 112,120 images, none missing from any split CSV, none corrupt or blank.
- **Networks:** `src/smoke_test.py --ratio f05` passes:
  - batch shapes are right, and labels and sex match the CSVs;
  - loss falls on a fixed batch for both DenseNet-121 (0.73 → 0.18) and ViT-S/16 (0.77 → 0.02);
  - the penultimate features come out at 1024-d (DenseNet) and 384-d (ViT CLS).
- **Compute:** a CPU step of 32 images takes about 7 s, so training has to run on a GPU.

Logs: [preprocessing/logs/](preprocessing/logs/).
