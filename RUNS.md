# Run log

Every training batch and every infrastructure test on Kaggle, newest first. One entry per Kaggle notebook
version. Results live in `outputs/` (not in git): fetch them with `python kaggle/fetch.py <user>/<notebook>`.

**Current status (2026-12-23):** the DenseNet-121 baseline is complete: 10 of 10 runs, results below, to be
reviewed by the team. The GPU quota left this week is 26.0 of 30 h (it resets 2026-12-26).

| Date | Notebook (version) | What | Code | Status | Result |
|---|---|---|---|---|---|
| 2026-12-22 | `talgutman6/baseline-densenet121` (v1) | Baseline, DenseNet-121, 5 ratios × seeds 0 1 = 10 runs | `3c164b7` | COMPLETE | 10/10 runs; 3.2 h; see below |
| 2026-12-22 | `talgutman6/read-speed-test` (v1) | Image read speed on Kaggle, no GPU | not in a commit at the time; now `3c164b7` | COMPLETE | 64 threads: 570 images/s (4 processes: 54) |
| 2026-12-22 | `talgutman6/check-densenet121` (v2) | Pipeline check: f05 seed 0, 1 epoch, tag `check` | `ceb4ae0` | COMPLETE | works end to end; test AUC 0.790 after 1 epoch |
| 2026-12-22 | `talgutman6/check-densenet121` (v1) | Same | `ceb4ae0` | ERROR | no GPU and no internet: the account was not phone-verified yet |

## Baseline, DenseNet-121 (`baseline-densenet121` v1)

- **Launched:** 2026-12-22, about 23:00 Israel time, with `python kaggle/push.py --user talgutman6 --name baseline-densenet121 --ref 3c164b7 --push`.
- **Settings:** the defaults of [HYPERPARAMETERS.md](HYPERPARAMETERS.md) (status PROPOSED), no overrides.
  Validation follows the training women share, as in the splits.
- **Session:** 2× T4, 2 runs at a time, 2 data-loader workers per run, budget 11 h.
  The cache took 189 s for 104,184 images (5.23 GB).
- **Actual:** 31–38 min per run (8–10 epochs, about 3.9 min each, early stop after 3 epochs without a better
  validation loss). The session took 3.2 h and used 3.2 GPU-hours (quota 29.2 h before, 26.0 h after).
  Two runs in parallel did not slow each other: epochs took the same time as in the single-run check.
- **Run order:** f43, f30, f20, f10, f05; seeds 0 and 1 of each ratio in parallel.
- **Results:** fetched 2026-12-23 with `python kaggle/fetch.py talgutman6/baseline-densenet121` into
  `outputs/summary_densenet121_baseline.csv` and `outputs/densenet121/baseline/<ratio>/seed<k>/`.
  The per-sex AUCs were recomputed independently from `predictions_test.csv`: they match `metrics.json`.

| Ratio | Seed | Epochs run (best) | Val AUC | Test AUC | Women | Men | Gap (M−W) [95 % CI] | FNR W / M | FPR W / M | Min |
|---|---|---|---|---|---|---|---|---|---|---|
| f43 | 0 | 9 (6) | 0.821 | 0.818 | 0.820 | 0.817 | −0.003 [−0.015, +0.008] | 0.328 / 0.311 | 0.194 / 0.211 | 36 |
| f43 | 1 | 10 (7) | 0.826 | 0.817 | 0.821 | 0.813 | −0.009 [−0.020, +0.002] | 0.315 / 0.306 | 0.197 / 0.213 | 38 |
| f30 | 0 | 9 (6) | 0.826 | 0.819 | 0.822 | 0.816 | −0.005 [−0.016, +0.006] | 0.311 / 0.309 | 0.199 / 0.208 | 36 |
| f30 | 1 | 9 (6) | 0.829 | 0.820 | 0.821 | 0.819 | −0.002 [−0.013, +0.009] | 0.320 / 0.304 | 0.196 / 0.208 | 34 |
| f20 | 0 | 9 (6) | 0.826 | 0.819 | 0.821 | 0.817 | −0.004 [−0.014, +0.008] | 0.313 / 0.312 | 0.204 / 0.207 | 36 |
| f20 | 1 | 9 (6) | 0.821 | 0.819 | 0.819 | 0.819 | +0.000 [−0.011, +0.012] | 0.314 / 0.307 | 0.199 / 0.206 | 34 |
| f10 | 0 | 10 (7) | 0.826 | 0.815 | 0.814 | 0.814 | −0.000 [−0.011, +0.011] | 0.325 / 0.316 | 0.201 / 0.201 | 38 |
| f10 | 1 | 9 (6) | 0.827 | 0.820 | 0.820 | 0.820 | +0.000 [−0.011, +0.011] | 0.323 / 0.310 | 0.198 / 0.201 | 36 |
| f05 | 0 | 8 (5) | 0.824 | 0.811 | 0.811 | 0.811 | +0.000 [−0.011, +0.013] | 0.349 / 0.328 | 0.186 / 0.201 | 32 |
| f05 | 1 | 8 (5) | 0.822 | 0.814 | 0.814 | 0.814 | +0.000 [−0.011, +0.012] | 0.327 / 0.323 | 0.203 / 0.205 | 31 |

AUC = 13-finding macro AUC (Hernia separate). Gap = AUC(men) − AUC(women), so positive means worse for women.
FNR / FPR = missed findings / false alarms at the per-finding threshold set to FPR 20 % on validation, averaged over the 13 findings.

**Mean of the 2 seeds, macro AUC:**

| Ratio | All | Women | Men | Gap (M−W) |
|---|---|---|---|---|
| f43 | 0.818 | 0.821 | 0.815 | −0.006 |
| f30 | 0.820 | 0.821 | 0.818 | −0.004 |
| f20 | 0.819 | 0.820 | 0.818 | −0.002 |
| f10 | 0.817 | 0.817 | 0.817 | −0.000 |
| f05 | 0.813 | 0.812 | 0.813 | +0.000 |

**Mean of the 2 seeds, missed findings (FNR) and false alarms (FPR)**: averaged over the 13 findings, at the
per-finding threshold set to FPR 20 % on the whole validation set and applied to both sexes:

| Ratio | FNR women | FNR men | W − M | FPR women | FPR men | W − M |
|---|---|---|---|---|---|---|
| f43 | 0.321 | 0.309 | +0.013 | 0.196 | 0.212 | −0.017 |
| f30 | 0.316 | 0.306 | +0.009 | 0.198 | 0.208 | −0.010 |
| f20 | 0.313 | 0.310 | +0.004 | 0.201 | 0.206 | −0.005 |
| f10 | 0.324 | 0.313 | +0.011 | 0.200 | 0.201 | −0.001 |
| f05 | 0.338 | 0.325 | +0.012 | 0.195 | 0.203 | −0.008 |

Per finding, f43 → f05: nodule FNR women 0.465 → 0.562 (men 0.435 → 0.447); pneumothorax women 0.206 → 0.255
(men 0.270 → 0.261); atelectasis women 0.410 → 0.432 (men 0.321 → 0.335). No CIs on these seed means yet.

**Per finding, mean of the 2 seeds** (women's AUC and the gap; women positives in the test set in brackets):

| Finding (women +) | Women f43 | Women f05 | Change | Gap f43 | Gap f20 | Gap f05 |
|---|---|---|---|---|---|---|
| Pneumothorax (496) | 0.850 | 0.824 | −0.026 | +0.012 | +0.032 | +0.034 |
| Nodule (510) | 0.757 | 0.732 | −0.025 | −0.013 | +0.004 | +0.012 |
| Fibrosis (154) | 0.817 | 0.805 | −0.012 | −0.018 | −0.010 | −0.004 |
| Atelectasis (925) | 0.801 | 0.790 | −0.011 | +0.010 | +0.018 | +0.019 |
| Mass (450) | 0.829 | 0.818 | −0.010 | −0.014 | −0.016 | −0.009 |
| Pleural thickening (272) | 0.801 | 0.791 | −0.010 | −0.020 | −0.019 | −0.014 |
| Infiltration (1710) | 0.696 | 0.688 | −0.009 | −0.004 | −0.001 | +0.002 |
| Edema (219) | 0.899 | 0.893 | −0.006 | −0.018 | −0.020 | −0.005 |
| Effusion (1154) | 0.878 | 0.874 | −0.004 | −0.004 | +0.003 | +0.003 |
| Cardiomegaly (296) | 0.875 | 0.873 | −0.002 | +0.016 | +0.016 | +0.012 |
| Consolidation (394) | 0.804 | 0.803 | −0.001 | −0.006 | −0.000 | −0.007 |
| Pneumonia (118) | 0.766 | 0.765 | −0.000 | −0.039 | −0.041 | −0.053 |
| Emphysema (153) | 0.897 | 0.902 | +0.005 | +0.016 | +0.011 | +0.015 |
| Hernia (26, not in the macro) | 0.917 | 0.895 | −0.022 | −0.129 | −0.162 | −0.146 |

**First reading (to discuss, not conclusions yet):**
- The pipeline matches the literature: test macro AUC 0.81–0.82; Larrazabal's DenseNet is about 0.80.
- As the women's share falls from 43 % to 5 %, women's macro AUC drops by 0.009 while men's drops by only 0.002,
  so the gap moves from favouring women (−0.006) to zero. The effect is small, as the papers predicted.
- The macro average hides the per-finding effect. Pneumothorax and nodule lose about 0.025 for women and their gap
  grows by about 0.02–0.025. Pneumothorax was also among Larrazabal's most sensitive findings
  (women 0.70 → 0.745 as their share rose from 0 to 50 %).
- Some gaps exist at every ratio, even f43: pneumonia, mass and pleural thickening favour women; atelectasis,
  cardiomegaly and emphysema favour men. The share does not create these; the hypothesis is only that it widens them.
- Caveats: only 2 seeds, and bootstrap CIs exist for the macro gap only (each about ±0.012, all include 0).
  The per-finding numbers have no CIs here; see the paired test below, which is much tighter. Hernia has only 26 positive women, so its numbers are noise.
- Missed findings: women's FNR is higher than men's in every run (by 0.001–0.021), most at f05 seed 0.
- Validation AUC (0.82–0.83) does not fall at f05. Validation follows the training share, so at f05 it is 95 % men
  and cannot show the women's drop (the open question in HYPERPARAMETERS.md section B).

### Paired test: are the changes real? (2026-12-23)

`python src/compare_ratios.py outputs/densenet121/baseline --ref f43 --ratios f30 f20 f10 f05 --seeds 0 1`
(full tables in `outputs/densenet121/baseline/compare_f43.md` / `.csv`). It compares each ratio with f43
**on the same test patients**:
- Seeds are paired (seed k vs seed k) and averaged.
- Uncertainty comes from 2,000 patient-level bootstrap resamples, stratified by sex, each applied to all models at once.
- p values are two-sided bootstrap p; Holm = corrected over the 13 findings.
- "Women − men" = Δwomen − Δmen. Negative means women lose more than men, i.e. the gap widens.
- No choice was made with the test set: checkpoints and thresholds were fixed on validation.

**Macro AUC (13 findings), change from f43:**

| Ratio | Δ women [95 % CI] | p | Δ men [95 % CI] | p | Women − men [95 % CI] | p | Δ women seed 0 / 1 | Δ men seed 0 / 1 |
|---|---|---|---|---|---|---|---|---|
| f30 | +0.000 [−0.002, +0.003] | 0.69 | +0.003 [+0.001, +0.005] | 0.01 | −0.003 [−0.006, +0.001] | 0.15 | +0.002 / −0.001 | −0.000 / +0.006 |
| f20 | −0.001 [−0.004, +0.002] | 0.66 | +0.004 [+0.001, +0.006] | 0.001 | −0.004 [−0.008, −0.001] | 0.03 | +0.001 / −0.002 | +0.001 / +0.007 |
| f10 | −0.004 [−0.007, +0.000] | 0.05 | +0.003 [−0.000, +0.005] | 0.06 | −0.006 [−0.011, −0.002] | 0.006 | −0.006 / −0.002 | −0.002 / +0.007 |
| f05 | **−0.009 [−0.012, −0.005]** | <0.001 | −0.002 [−0.005, +0.001] | 0.19 | **−0.006 [−0.011, −0.002]** | 0.005 | −0.009 / −0.008 | −0.006 / +0.002 |

**Per finding, f05 vs f43** (findings with a women's change of at least 0.01 or a significant result):

| Finding | Women AUC | Δ women [95 % CI] | p (Holm) | Δ men | Women − men [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|
| Pneumothorax | 0.850 → 0.824 | −0.026 [−0.044, −0.010] | <0.001 (<0.001) | −0.004 | −0.021 [−0.043, −0.003] | 0.024 (0.28) |
| Nodule | 0.757 → 0.732 | −0.025 [−0.041, −0.010] | 0.002 (0.024) | −0.001 | −0.024 [−0.044, −0.005] | 0.018 (0.23) |
| Atelectasis | 0.801 → 0.790 | −0.011 [−0.018, −0.003] | 0.004 (0.044) | −0.002 | −0.008 [−0.017, +0.001] | 0.09 (0.80) |
| Fibrosis | 0.817 → 0.805 | −0.012 [−0.030, +0.004] | 0.16 (1.0) | +0.002 | −0.013 [−0.036, +0.009] | 0.24 (1.0) |
| Mass | 0.829 → 0.818 | −0.010 [−0.023, +0.003] | 0.13 (1.0) | −0.005 | −0.005 [−0.022, +0.011] | 0.56 (1.0) |
| Pleural thickening | 0.801 → 0.791 | −0.010 [−0.022, +0.004] | 0.14 (1.0) | −0.004 | −0.006 [−0.023, +0.013] | 0.55 (1.0) |
| Infiltration | 0.696 → 0.688 | −0.009 [−0.016, −0.001] | 0.022 (0.22) | −0.003 | −0.006 [−0.015, +0.004] | 0.22 (1.0) |

Men: no finding changes significantly at any ratio.

**Pneumothorax, women's change from f43:** f30 +0.003, f20 −0.008, f10 −0.018, f05 −0.026.
The women − men difference at f10 is −0.026 [−0.047, −0.009], Holm p 0.039: the only per-finding gap widening
that survives the correction.

**What it shows:**
- **At f05 the drop for women is real**, as far as test-set noise goes. Macro −0.009, CI excluding 0; both seeds
  agree (−0.009 / −0.008). Men show no significant change.
- **Women lose more than men.** The macro women − men difference is −0.006 at f10 and at f05 (p 0.006 / 0.005):
  the gap widens.
- **The effect is graded**, not a step. For women's macro AUC: f30 0.000, f20 −0.001, f10 −0.004, f05 −0.009.
  Pneumothorax gives 0.003, −0.008, −0.018, −0.026.
- **Three findings drop for women at f05 after correction:** pneumothorax and nodule (about −0.025 each) and atelectasis
  (−0.011). Pneumothorax and atelectasis are the two findings Larrazabal showed as examples.
- **Limitation, training noise.** The bootstrap covers test-set noise only, not training (seed) noise. The two seeds
  can differ by up to about 0.008 in men's macro change (f20: +0.001 vs +0.007; f10: −0.002 vs +0.007).
  That is as large as the f10 and f20 effects. The f05 result is consistent across both seeds; the f10/f20 ones need
  more seeds (Larrazabal used 20 runs, Seyyed-Kalantari 5).

## Read speed test (`read-speed-test` v1)

The check run built its image cache at only about 30 images/s (74,702 images in 42 min). The reason is that
Kaggle's input folder makes each file wait about 0.1 s. The test read a different 3,000 images per setting:

| Setting | Images/s | 74,702 images |
|---|---|---|
| 4 processes (old) | 54 | 23 min |
| 16 threads | 213 | 5.8 min |
| 32 threads | 398 | 3.1 min |
| 64 threads (now the default) | 570 | 2.2 min |
| 128 threads | 587 | 2.1 min |

Locally, all 112,120 cached images were compared with their PNGs: 0 mismatches.

## Pipeline check (`check-densenet121` v2)

- f05, seed 0, 1 epoch (`--tag check --train-args "--epochs 1"`), on one T4 with mixed precision; torch 2.11.0+cu130.
- **Timing:** 1 epoch = 714 steps, 221 s of training (233 s with validation). The whole run, with test predictions
  and evaluation with a 1000-sample bootstrap, took 4.7 min.
- **After 1 epoch:** val loss 0.1554, val AUC 0.795. Test AUC 0.790 (women 0.791, men 0.789, gap −0.003,
  95 % CI [−0.014, +0.010]). FNR women 0.386 / men 0.378. FPR women 0.191 / men 0.199 (FPR on validation = 0.200).
- Not a result: 1 epoch is too short to show a gap. It only shows that the pipeline is sound
  (Larrazabal's fully trained DenseNet reaches about 0.80 macro AUC).
- Stored locally in `outputs/densenet121/baseline-check/f05/seed0/`.
