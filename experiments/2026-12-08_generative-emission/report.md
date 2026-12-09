# Generative emission: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md),
[`tables/same_age.json`](tables/same_age.json), [`tables/same_age_T10.json`](tables/same_age_T10.json),
[`tables/temperature/summary.md`](tables/temperature/summary.md). Run outputs: `outputs/2026-12-08_generative-emission/`
(cluster). 3 seeds, all runs on the fixed filter (commit 6a28e0e; the first submission died of NaN gradients, see
plan log). Every comparison here uses seeds 1-3, so the 12-03 baselines differ slightly from that study's 5-seed means.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Same-age C-index (E1) ≥ 0.58 | **Not met.** 0.537 (PCA 8), 0.544 (+ speed), 0.560 (PCA 16 + speed). Above the stage emission (0.50), below the anchored emission (0.587) and the transformer (0.634). |
| 2. E1 recalibrated CRPS ≤ 0.88 | **Not met.** 1.30, 1.39, 1.32; worse than `gf_bayes` by +0.47 to +0.57 ✱ and than the transformer by +0.58 to +0.66 ✱. |
| 3. T10 CRPS ≤ 2.5 with coverage ≥ 0.8 | **Not met.** 2.80 / 2.56 / 2.59, coverage 0.68-0.69 (stage emission 2.00, 0.98). |
| 4. Against `anchored`: same-age not lower, T10 better | **Half.** T10 better by 1.2-1.5 days ✱; same-age lower (0.54-0.56 vs 0.59). |

## Results (CRPS in days; E1 recalibrated, held-out raw; 80 % coverage in brackets)

| Model | E1 | T10 | T20 | Ambient |
|---|---|---|---|---|
| generative, PCA 8 | 1.30 | 2.80 (0.68) | **0.74** (0.98) | 1.08 (0.95) |
| generative, PCA 8 + per-fruit speed | 1.39 | 2.56 (0.69) | 0.88 (0.96) | 1.06 (0.96) |
| generative, PCA 16 + per-fruit speed | 1.32 | 2.59 (0.69) | 0.99 (0.93) | **0.94** (0.95) |
| stage emission (`gf_bayes`, 12-03) | 0.83 | **2.00** (0.98) | 4.51 (0.27) | 6.11 (0.07) |
| anchored stage emission (12-08) | 0.78 | 4.02 (0.47) | — | — |
| transformer | **0.74** | 7.33 (0.14) | 0.55 | 0.59 |

## What the numbers say

1. **The generative emission fixes the Bayesian clock's warm failure.** At held-out 20 C and ambient the stage-emission
   filter was off by 4.5-6.1 days with intervals that missed; the generative filter is at 0.74-1.08 with 93-98 %
   coverage (Δ −2.8 to −5.0 days ✱ in every pairing). It is still 0.3-0.5 days behind the transformer there ✱.
   Photos that must be explained pin down how far along each fruit is, so the group offsets can no longer drift.
2. **It costs in-distribution accuracy.** E1 error rises by about 0.5 days ✱. The photo term dominates the likelihood
   (8-16 whitened features per visit against one spoilage observation per fruit), and the fit spends its capacity on
   predicting photos rather than on the timing of spoilage.
3. **Photos matter a little.** Same-age ranking 0.54-0.56: above chance, below the anchored emission and the
   transformer.
4. **Cold transfer sits between the two earlier filters.** 2.6 days at 10 C, better than the anchored emission (4.0) and
   much better than the transformer (7.3), worse than ignoring photos (2.0), with intervals too narrow (0.69).
5. **Temperature is inferable from photos.** Two photos 4 days apart: temperature error 2.5-2.8 C, cold call 86-91 %,
   and forecasts with the inferred temperature (1.5-1.8) close to those with the true one (1.4) and about half the error
   of assuming 20 C (3.0-3.3).
6. Per-fruit speed and more features change little (within seed spread, except per-fruit speed helping at T10).

## What this changes

- No photo model so far wins everywhere: the stage emission ignores photos and is best in distribution and at 10 C;
  the anchored emission reads photos and fails cold; the generative emission is robust across held-out temperatures
  (worst case 2.8 days, against 6.1 and 7.3 for the alternatives) at the price of in-distribution accuracy.
- For the paper this is the clearest statement of the trade-off and the best held-out robustness of any latent model.
  The likely next step is weighting the photo term against the spoilage term (not tried; it would be a new study).
