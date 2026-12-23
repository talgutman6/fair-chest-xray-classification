# Hyperparameters and experiment rules

**Status: PROPOSED.** Starting values, to be confirmed at the team meeting. Once agreed, change the status to
FROZEN with the date, and after that change this file only through a pull request that all three of us approve.

Why freeze: every method must be trained and evaluated under the same settings. If two methods differ in
learning rate, epochs or checkpoint rule, part of the measured gap difference comes from that and not from the method.

## A. Shared training settings (identical for every method)

Defaults are in `src/train.py` (`DEFAULTS` and the CLI arguments). Do not override them in method runs.

| Setting | DenseNet-121 | ViT-S/16 | Where |
|---|---|---|---|
| Pretrained weights | torchvision `IMAGENET1K_V1` | timm `vit_small_patch16_224.augreg_in21k_ft_in1k` | `src/models.py` |
| Input | 224×224, grayscale repeated to 3 channels | same | `src/nih_dataset.py` |
| Normalisation | ImageNet mean/std | mean = std = 0.5 (from timm) | `src/models.py` |
| Optimizer | Adam | AdamW | `train.py` `DEFAULTS` |
| Learning rate | 1e-4 | 5e-5 | `--lr` |
| Weight decay | 0 | 0.05 | `--weight-decay` |
| LR schedule | ×0.1 when val loss does not improve for 1 epoch | 1-epoch linear warm-up, then cosine | `--lr-patience`, `--warmup-epochs` |
| Batch size | 64 | 64 | `--batch-size` |
| Max epochs | 20 | 20 | `--epochs` |
| Early stopping | stop after 3 epochs without val-loss improvement | same | `--early-stop` |
| Checkpoint kept | lowest validation BCE of the disease head | same | `train.py` |
| Mixed precision | fp16 on GPU | same | automatic |
| Training augmentation | horizontal flip (p = 0.5); rotation ±15° and scale 0.9–1.1 (applied with p = 0.5) | same | `src/nih_dataset.py` |
| Epoch length | one pass over the 45,737 training images | same | methods with a sampler keep this length |

To decide:
- [ ] Are these values OK for both backbones? (Optional: a short lr check of the baseline on f43 validation only.)
- [ ] Does early stopping use val loss (current) or val macro-AUC?

## B. Data and seeds

| Item | Value |
|---|---|
| Ratios | f43 (natural), f30, f20, f10, f05: 45,737 training images each, same patients nested |
| Validation | 6,532 images per ratio, with the **same women share as its training set** (f05 val = 5 % women, about 330 images) |
| Test | `splits/test.csv`, 22,433 images, the same for every run |
| `full` ratio | whole training and validation pools (78,443 / 11,244 images); a reference only, not comparable to the others |
| Seeds | 0 and 1 exist; seed *k* sets both the split draw and the training seed |

To decide:
- [ ] 2 seeds or 3? (Seed 2: `python preprocessing/make_splits.py --seed 2`, about 1 minute.)
- [ ] Validation follows the training share, as it would in a real hospital that has few women. The consequence:
  at f05 the checkpoint, the thresholds and any tuning are chosen almost entirely on men. Keep it this way
  (realistic, current), or use the natural-share validation (`f43/val.csv`) for every ratio?

## C. Evaluation rules (`src/evaluate.py`)

| Item | Value |
|---|---|
| Main AUC | macro-average over 13 findings; Hernia reported separately (too few positive women) |
| Gap | AUC(men) − AUC(women), on the test set |
| Worst-group AUC | the lower of the two |
| Threshold | per finding, on the run's whole validation set (both sexes together), at FPR = 20 %; then applied to each sex |
| Error rates | TPR, FNR = 1 − TPR (missed disease), FPR (false alarms), per sex, at that threshold |
| Confidence intervals | patient-level bootstrap, 1000 resamples, patients drawn within each sex |
| "Real" gap | 95 % interval excludes 0 |

To decide:
- [ ] Keep FPR = 20 % as the operating point?
- [ ] Hernia separate (current) or included?

## D. Method knobs (each owner tunes their own)

These are passed with `--method-args '{...}'` and saved in the run's `config.json`.

| Owner | Method | Knobs to tune |
|---|---|---|
| Teammate 2 | Weighted loss | group weights (e.g. inverse group frequency, or a power of it) |
| Teammate 2 | Group DRO | group step size η; stronger weight decay or early stopping (Sagawa et al.) |
| Teammate 3 | Multitask sex head | sex-loss weight λ, head size |
| Teammate 3 | Adversarial (gradient reversal) | λ, ramp schedule (Ganin: 2/(1+exp(−10p)) − 1), head size |
| Tal | 50/50 duplication | none (sampler draws women and men equally) |
| Tal | Augmentation for women | augmentation type and strength (must go beyond the shared flip/rotation above) |

Tuning rule, the same for everyone:
- Tune **only on the f10 validation set** (about 650 women), seed 0. Never look at test while tuning.
- Same budget for every method: at most **N** trials (decide N at the meeting).
- Pick by **validation worst-group AUC** (or another single criterion agreed at the meeting).
- Then keep the chosen values fixed for every ratio, seed and backbone.

To decide:
- [ ] Tuning budget N per method.
- [ ] Selection criterion on validation.

## E. Run plan

| Runs | Count |
|---|---|
| Baseline: 5 ratios × 2 seeds × 2 backbones | 20 |
| Each mitigation method: same grid | 20 each |
| First runs (before everything else) | baseline DenseNet-121, f43 and f05, seed 0: measure epoch time and check the f05 gap |

Progress (details in [RUNS.md](RUNS.md)):
- 2026-12-22: only DenseNet-121 for now; ViT later. Measured on a Kaggle T4: 1 epoch ≈ 4 min, so a full run ≈ 45 min.
- 2026-12-22: baseline DenseNet-121, all 5 ratios × seeds 0 1 (10 runs), launched on Kaggle with these PROPOSED settings.
- 2026-12-23: that baseline is complete. Real time: 31–38 min per run (8–10 epochs), 3.2 GPU-hours for all 10 runs.
  Results and a first reading are in RUNS.md.

To decide:
- [ ] Who runs the ViT version of each method (suggestion: each owner runs their own methods on both backbones).
- [ ] If compute is short: drop ViT for some methods, or drop seed 1? (Decide after the epoch time is known.)

## Agreed at the meeting

Date: ____ &nbsp; Present: ____

Decisions:
-
