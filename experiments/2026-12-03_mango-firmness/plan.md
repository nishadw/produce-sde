# Mango: learned ripeness vs measured firmness (2026-12-03)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-03_mango-firmness/` · **Run:** `bash run_umiacs.sh exp mango-firmness data`, then `main`

Experiment 4 of 4: the paper's second fruit, and the test of whether the model's hidden ripeness is a physical quantity.

## Question
Does the model's learned ripeness track measured flesh firmness on mangoes it never trained on?

## Data (University of Alabama lab, one storage room)
| Batch | Fruit | Photos | Measured | Labels |
|---|---|---|---|---|
| Spring 2026 (in the repo since 2026-11-06) | 48 | one per fruit, on its cut day (days 0–14) | firmness (N), hue, Brix | ripeness class 1–5, derived from firmness |
| Fall 2026 (new; `scripts/data/download_mango_fall.py`, `ingest_mango_fall.py`) | 24 | 3 views on day 0 and on the cut day (photo days 0–8; 3 fruit cut per day, 12 on day 8) | 7 × 7 flesh grid: firmness, Brix, L\*a\*b\* | none |

Fall firmness falls from 12–30 at the first session to ~2.3 on day 8; no Fall fruit reached the senescent line
(≤ 1 N), so Fall has no spoilage events: days-until-spoilage cannot be scored on it, and this study does not try.
Photos are lab-camera images (Canon EOS R10) on a stand, with an ink grid drawn on every fruit in both batches.

## Method (`scripts/run/mango_firmness.py`)
- Grid filter as in `2026-12-03_grid-filter` (photo emissions, labels only as cross-entropy targets).
- Training: Spring snapshots only (photo + class label + spoiled-now / right-censored), photo features reduced to 8
  principal components fitted on each fold's training photos. (First design: Fall series as unlabelled training data;
  abandoned, see the log.)
- Six folds over the 48 Spring fruit, seeds 1–5; every Fall fruit is scored by every fold's model and averaged
  (cross-batch transfer). Firmness, Brix and colour never train.
- For each held-out fruit, the posterior mean ripeness at its cut day from the photo series and from the cut-day
  photo alone; Spearman correlation with firmness (expected negative), with Brix and flesh a\* (secondary).
- Controls: age (days since the first photo); within one cut day (Fall day 8, 12 fruit), where age is constant.

## Success criteria (fixed before running)
1. Fall (clean: no labels, no firmness in training): |ρ(ripeness, firmness)| ≥ 0.7, negative.
2. Reported either way: whether ripeness beats age, and whether it ranks the 12 same-day fruit (the 2026-11-06 mango
   study found no model could rank fruit of the same age; within-day ρ −0.37 to +0.08).
3. Spring results are reported but not counted: its classes come from firmness.

## Log
- 2026-12-03: planned. Fall data download + ingest (job 8711909): 135 photos. Only the fruit cut that day were
  photographed on days 2, 4, 6, so each Fall fruit has two photos (day 0 and its cut day), one if cut on day 0.
- 2026-12-04: first run (job 8714293, raw 512-d photo features): Fall ρ(ripeness, firmness) = +0.34 ± 0.16, the wrong sign; Spring −0.45; age −0.93. A ridge on the same features (`scripts/analysis/mango_ridge.py`) ranks Fall fruit by firmness (leave-one-out ρ +0.75 to +0.84; Spring → Fall +0.53 to +0.77), so the photos carry the signal and the filter's 512-input emission overfits ~60 training fruit. Rerun with 8 principal components fitted on each fold's training photos (`--pca 8`, the mango loader's reduction); the raw run's table is kept as `tables/summary_raw512.md`.
- 2026-12-04: PCA rerun (job 8716637): Fall ρ = +0.56 ± 0.18, Brix +0.28, a* −0.32: the ripeness scale is inverted on Fall. Cause: Fall fruit trained as unlabelled series whose only supervision is "unspoiled at the cut", which rewards mapping late photos to low ripeness (far from the spoilage boundary). Final design: train on Spring only, score every Fall fruit with every fold's model (cross-batch transfer, as the ridge check). The two earlier runs are kept (`raw512/`, `tables/summary_raw512.md`, `train_fall_pca/`).
- 2026-12-04: final run (job 8717093): Fall ρ −0.81 ± 0.04 (series), −0.75 (photo); criterion 1 met. See report.md.
