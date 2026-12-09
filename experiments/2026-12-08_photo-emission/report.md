# Photo emission: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md),
[`tables/same_age.json`](tables/same_age.json), [`tables/temperature/summary.md`](tables/temperature/summary.md).
Run outputs: `outputs/2026-12-08_photo-emission/` (cluster). 3 seeds; anchored continuous emission (stage units, fixed
link sharpness, spread capped at 1.0, supervised read-out), Bayesian Arrhenius clock, otherwise as `gf_bayes` (12-03).

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Same-age C-index ≥ 0.58 | **Met:** 0.587 ± 0.033 (free emission 0.503, transformer 0.634). The filter reads the photos for the first time. |
| 2. Temperature from photos (cold call ≥ 75 % at an 8-day gap) | **Partly met.** At a 4-day gap the cold call is right 90-96 % and the temperature error is 2.2 C; at 8 days it is 55 % from day 0 (fewer fruit, warm fruit drift to "cold") and 100 % from day 2 (25 fruit). |
| 3. In-distribution no worse than `gf_bayes`, T10 ≤ 2.5 | **Split.** In distribution better: 0.780 vs 0.826 (Δ −0.046 [−0.100, +0.006]; MAE −0.12 days ✱), tied with the transformer (+0.043, n.s.). T10 **fails**: 4.02 (coverage 0.47) vs 2.00 (0.98) ✱. |

## What the numbers say

1. **Anchoring the photo emission makes photos matter.** With the emission in stage units and its sharpness fixed,
   the filter can no longer flatten it; same-age ranking rises from chance to 0.59, close to the transformer's 0.63,
   and in-distribution error drops (MAE −0.12 days, significant).
2. **Temperature becomes inferable from photos.** Two photos 4 days apart place the storage temperature within about
   2 C and call cold vs warm correctly 90-96 % of the time; forecasting with the inferred temperature (CRPS 2.0-2.4)
   matches forecasting with the true one and halves the error of assuming 20 C (4.5-4.9). The 12-03 study found this
   impossible; the difference is that the photos now carry the ripening rate.
3. **Reading photos costs cold extrapolation.** At an unseen 10 C the anchored filter is 2 days worse than the
   free-emission filter, and its intervals are too narrow (coverage 0.47). A photo read through a mapping trained at
   warm temperatures pins ripeness confidently; cold fruit look different for their stage, so confident readings are
   wrong. The free filter's cold result came from ignoring photos and trusting the clock.

## What this changes

- The paper can claim photos and physics together in distribution (photos matter, error down, temperature
  inferable), and must state the trade-off at an unseen temperature.
- Motivates the generative emission (2026-12-08_generative-emission: a density of the photo, not a read-out of
  stage) and the two-process model (colour and softening can respond differently to cold).
