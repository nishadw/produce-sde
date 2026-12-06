# Grid filter: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md).
Run outputs: `outputs/2026-12-03_grid-filter/` (cluster). Grid filter: lr 1e-2, up to 120 epochs, patience 40, model kept
by validation CRPS; 3 variants × 4 splits × 5 seeds. Baselines are the 2026-11-30 runs (same splits and seeds).

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. In-distribution within 0.10 CRPS of the transformer, or not significantly worse | **Met.** `gf_full` 0.830 vs 0.739 (recalibrated): +0.091 [−0.065, +0.310]; `gf_bayes` +0.087 [−0.067, +0.307]. First latent model not significantly behind the transformer. |
| 2. T10: CRPS ≤ 2.5 with 80 % coverage ≥ 0.8 | **Met.** `gf_bayes` 2.05 (coverage 0.98), `gf_full` 2.08 (0.98). Best T10 score of any study; ties the Wiener process on CRPS (−0.12 [−0.30, +0.06]) and beats it on MAE (−0.55 days ✱). |
| 3. In-distribution raw coverage 0.80–0.90 | **Not met.** Raw coverage 0.96; recalibration brings it to 0.93. |

## Results

CRPS (in-distribution recalibrated, held-out raw), mean of 5 seeds; 80 % coverage in brackets where it matters.

| Model | In-dist. | T10 (cold) | T20 | Ambient |
|---|---|---|---|---|
| grid filter, point clock | 0.95 | 7.93 (0.05) | 1.04 | 1.02 |
| + Bayesian clock | 0.83 | **2.05** (0.98) | 3.76 ± 1.72 | 5.39 ± 1.39 |
| + per-fruit speed | 0.83 | 2.08 (0.98) | 2.98 ± 1.06 | 4.34 ± 1.60 |
| latent SDE, CRPS-selected (11-30) | 0.91 | 4.19 (0.13) | **0.52** | 1.15 |
| latent SDE, full (11-30) | 0.95 | 2.52 (0.98) | 0.73 | 1.30 |
| transformer | **0.74** | 7.36 (0.16) | 0.54 | **0.71** |
| Wiener (reads labels) | 1.24 | 2.20 (0.74) | 0.78 | 0.93 |

## What the numbers say

1. **Exact training closes most of the in-distribution gap.** With the Bayesian clock the grid filter reaches 0.83,
   against 0.91–0.95 for every latent SDE, and is statistically tied with the transformer.
2. **The Bayesian clock decides cold storage.** The point clock fails at T10 (7.9, coverage 0.05) like the
   transformer; with clock uncertainty, now trained properly (`clock_lr_mult`), it is the best model at T10.
3. **The same clock fails the warm held-out groups.** At T20 and ambient it is worse than every baseline, with large
   seed spread (±1–2 CRPS). With only two training groups (T10 + ambient, or T10 + T20), the Arrhenius curve and the
   per-group offsets can trade off; at clock learning rate 3e-2 each seed lands somewhere different. Unverified:
   the next check is to drop the group offsets and keep only Ea uncertainty, or to fix the offsets of seen groups.
4. **Per-fruit speed adds nothing in-distribution or at T10** (+0.004, +0.035), as in 2026-11-30; it softens the warm
   failures slightly.
5. Learning rate mattered more than any modelling choice: at lr 1e-3 the filter scored 1.38 raw in-distribution, at
   1e-2 0.97 (probe, plan log).

## What this changes

- The paper's method claim holds in-distribution and at a colder unseen temperature: exact training + Bayesian clock
  is tied with the transformer where data exist and the best model where they do not.
- It does not yet hold for warm held-out temperatures; the clock's group offsets need fixing before the paper claims
  "calibrated everywhere".
- `gf_bayes` / `gf_full` are the models used by the temperature-inference study.

## Correction (2026-12-06)

The grid filter in this study does not use the photos. Its four stage thresholds sit in a narrow band (3.4–3.8) with a
sharp link, and the ripeness it reads from a photo is the same for every photo (`inspect_one_photo_gf.py`; same-age
C-index 0.50, chance). Its forecasts come from elapsed time since the first photo plus the clock. "Tied with the
transformer in-distribution" therefore means **elapsed time + a physical clock comes within 0.09 CRPS of a transformer
that reads the photos**, and the cold-storage result is a property of the clock, not of photo reading. Pinning the
thresholds did not change this ([2026-12-06 pinned stages](../2026-12-06_pinned-stages/report.md)). The per-fruit speed
rerun after the far-censoring fix also changed nothing (in-distribution +0.001, T10 +0.14).
