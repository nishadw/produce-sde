# One photo + storage: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md).
Run outputs: `outputs/2026-12-03_one-photo-storage/` (cluster). Fruit-only ResNet-18 features, one photo per example,
storage temperature known (except the blind transformer), 3 seeds.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. In-distribution: best grid filter within 0.10 log score of the storage-aware transformer | **Met** by the stage-unit grid filter: CRPS 1.10 vs 1.08, Δ +0.041 [−0.003, +0.083], not significant; log score 1.91 vs 1.87. |
| 2. T10: grid filter beats the storage-aware transformer, with 80 % coverage ≥ 0.7 | **Half met.** Lower CRPS (5.34 vs 5.77, −0.42 ✱) but coverage 0.24. Every one-photo model is ~6 days off at 10 °C. |
| 3. Storage helps the transformer in-distribution | **Met, strongly.** 1.86 → 1.08 CRPS (−0.78 ✱); at T20 2.83 → 0.69, ambient 3.32 → 0.74. |

## Results (CRPS; in-distribution recalibrated, held-out raw)

| Model | In-dist. | T10 (cov.) | T20 | Ambient | C-index (in-dist.) |
|---|---|---|---|---|---|
| grid filter, stage units | 1.11 | **5.34** (0.24) | 0.93 | 0.83 | 0.89 |
| grid filter, full, stage units | 2.76 | 5.32 (0.46) | 2.38 | 1.91 | 0.65 |
| grid filter, free thresholds | 2.74 | 5.95 (0.39) | 1.56 | 1.45 | 0.66 |
| transformer + storage | **1.06** | 5.77 (0.18) | **0.69** | **0.74** | 0.89 |
| transformer, no storage | 1.85 | 5.72 (0.19) | 2.83 | 3.32 | 0.83 |

## What the numbers say

1. **Asking "fridge or counter" is worth more than any model choice.** Storage halves the transformer's error
   in-distribution and cuts it 4× at a held-out warm temperature.
2. **From one photo, the physics model ties the transformer in-distribution**, once its stage thresholds are pinned.
   With free thresholds the four thresholds collapsed onto one point and the photo said nothing about ripeness
   (`scripts/analysis/inspect_one_photo_gf.py`: ripeness posterior sd 0.0002 across photos; C-index 0.66).
   One photo per fruit does not identify the stage spacing.
3. **No one-photo model handles 10 °C.** The grid filter is better than the transformer there, but both are ~6 days
   off and under-cover. The multi-photo study's cold-storage result (2.05, coverage 0.98) came from the Bayesian
   clock; in the one-photo setting the Bayesian clock + per-fruit speed variant degenerated again (C-index 0.50–0.65),
   even with fixed thresholds. Unidentified here: one photo gives no information about speed, so the clock's and the
   speed's uncertainty are learned from censoring alone.
4. The fruit-only transformer with storage (1.06) improves on the 2026-11-22 public one-photo result, which had no
   storage input.

## What this changes

- The app should ask where the fruit is stored; that single input is the largest gain measured in any study.
- For a fridge, a single photo is not enough with these models; a second photo (multi-photo grid filter, 2.05 at
  T10) or real fridge data is needed.
- The one-photo grid filter must use fixed stage-unit thresholds.
