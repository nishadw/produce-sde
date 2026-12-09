# Generative emission (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_generative-emission/` · **Run:** `bash run_umiacs.sh exp 2026-12-08_generative-emission <stage>`

## Question
With a generative photo emission p(x | R) (predictive coding: the filter must predict each photo from ripeness), do photos finally move the grid filter's forecast: same-age ranking, CRPS in distribution and at held-out temperatures?

## Why
Every grid filter so far scored a same-age C-index of 0.50 ([rate features](../2026-12-06_rate-features/report.md),
[pinned stages](../2026-12-06_pinned-stages/report.md)): its forecast is the same for every photo at a given age. The
stage emission `sum_k q_k(x) P(stage = k | R)` is not a density of the photo. A flat `q` makes it constant in `R`, and
the likelihood does not penalise that, so ignoring the photos is a free optimum. A normalised density of the photo
features, `x ~ N(a + b R + f(R), diag s^2)`, has to be explained: when photos drift with ripeness, the "ignore" point is
no longer stationary (`tests/test_generative_emission.py::test_ignoring_the_photos_costs_likelihood`). The prediction
error of each photo is what moves the filter's belief (predictive coding in its Bayesian-filtering form).

## Setup
- Data and splits: public avocado; in distribution (E1) and the three held-out temperatures (T10, T20, Tamb).
- Photo features: ResNet-18 means per visit -> whitened PCA(k) fit on the training fruit of each run (`feature_pca=k`;
  a learned projection would let the likelihood grow without bound).
- Models (grid filter as in 12-03: lr 1e-2, 120 epochs, patience 40, CRPS selection, Bayesian Arrhenius clock,
  `clock_lr_mult=3`; `model.emission=generative model.aux_stage_weight=0`, labels never used):
  - `gen8`: PCA 8.
  - `gen8_frail`: PCA 8 + per-fruit speed (photos can now inform how fast this fruit ripens).
  - `gen16_frail`: PCA 16 + per-fruit speed.
- Baselines (linked from 12-03, same seeds): `gf_bayes`, `gf_full` (stage emission, with frailty), transformer; and
  `anchored` (E1, T10; [photo emission](../2026-12-08_photo-emission/report.md): same-age C 0.587, E1 0.780, T10 4.02),
  added before running once that study finished.
- Seeds 1-3.

## Success criteria (fixed before running)
1. Photos matter: same-age C-index (E1) >= 0.58 for some generative variant (stage emission: 0.50; transformer 0.63).
2. No loss in distribution: recalibrated E1 CRPS <= 0.88 (gf_bayes 0.83 + 0.05).
3. Cold transfer kept: T10 CRPS <= 2.5 with 80 % coverage >= 0.8.
4. Against `anchored`: same-age C not lower, and T10 better (the anchored emission lost cold transfer).
Secondary: whether warm held-out groups (T20, Tamb) improve; temperature inference from photos (`gen8_frail` E1).

## Log
- 2026-12-09: the first submission (jobs 8821514-8821552) died with non-finite loss (A) or was cancelled before running
  (D). Root cause and fix: commits 7a40b18 (train loop skips steps with a NaN gradient) and 6a28e0e (hidden visits divide
  by 1; collapse floor Z_MIN = 1e-15, was 1e-20). All runs resubmitted on the fixed code; the two pre-fix A runs discarded.
- 2026-12-09: baseline `anchored` and criterion 4 added before submission (photo-emission study finished).
- 2026-12-08: planned. Code + tests: `GridFilter(emission="generative")`, `ripen.data.features.fit_feature_pca`,
  `ripen.pipeline.whiten_features`.
