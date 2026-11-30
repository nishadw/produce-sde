# 2026-11-13 · Results brief: latent ODE, latent SDE, AML

> **Superseded in part (2026-11-17).** Every A2SL row that reads photo features was computed with the photo-key bug fixed in commit 1d78ff7: each visit received the fruit's *last* photo. Those rows are invalid; the reruns are logged under [2026-11-17](../2026-11-17_a2sl-imputation-random-start/plan.md). Microwave-only and mango rows are unaffected.

Plain-language version: `../results/2026-11-13_results-brief-ode-sde-aml.docx`, outside the repo
(built by `scripts/reports/views_aml_figs.py`, `brief_figs.py`, then `brief_report.py`).

## What was run
- **Training-schedule ladder (avocado, 5 seeds × 4 leave-one-tracked-fruit-out folds, CPU).** Starting from a plain
  photo-only model, each ingredient of the reset-style (SAMD) schedule was added one at a time: early stopping on the
  all-visits validation loss (`photo_valall`), training in rounds (`rounds_only`), the take-turns copy step with a
  photo-only teacher (`reset_only --teacher-photo-only`), then the scanner teacher (`reset_only`, `samd`, `ours`,
  `ours_rkd`), plus CAML (`kd`, frozen teacher) and the teacher itself. Driver: `scripts/run/a2sl_aml.py ... --view
  0+120+240 --out outputs/a2sl_schedule --seeds 1 2 3 4 5`. Table: [`tables/avocado_training_schedule.md`](tables/avocado_training_schedule.md).
- **Mango correction fitted to the mango score** (`scripts/analysis/mango_recal_pop.py --compare`): isotonic, Platt
  and Platt + horizon maps, and a guarded choice by inner leave-one-fold-out. Table: [`tables/mango_corrections.md`](tables/mango_corrections.md).

## Findings
- The reset-style gain is the take-turns copy step: latent ODE log score 0.71 → 0.45 with no scanner anywhere, while
  MAE worsens 0.40 → 0.69 d (sharper forecasts, 80 % interval 3.7 → 2.4 d, with the median further from the day the fruit was first seen spoiled). No teaching method beats that fair baseline.
- The scanner teacher itself is barely better than photo only (0.66 vs 0.71), so there is little to distil. CAML
  (no rounds) matches photo only.
- The earlier latent SDE gain (`reset_only` 0.95 → 0.55, 3 seeds) did not reproduce with 5 seeds (0.95 → 0.89; fair
  baseline 0.90, SAMD 0.87, `ours_rkd` 0.86, none significant against the fair baseline).
- Mango: the score-fitted correction helps only weak models (one-scan photo 0.246 → 0.206) and hurts the good ones,
  so mango forecasts are reported uncorrected.
