# Two process: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md),
[`tables/same_age.json`](tables/same_age.json). Run outputs: `outputs/2026-12-08_two-process/` (cluster). 3 seeds,
fixed filter (commit 6a28e0e). `tp8`: colour and softening as separate diffusions (24 x 48 grid), shared per-fruit
speed, generative photo density of both, PCA 8. Compared with `gen8_frail` (one ripeness, same features and speed).

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Same-age C-index above `gen8_frail` by ≥ 0.03 (or ≥ 0.58) | **Not met.** 0.548 vs 0.544. |
| 2. E1 not worse than `gen8_frail` + 0.05; T10 ≤ 2.5 with coverage ≥ 0.8 | **Mostly met.** E1 1.27 vs 1.39 (better, −0.13 ✱); T10 2.43 but coverage 0.78, just under 0.8. |

## Results (CRPS in days; E1 recalibrated, held-out raw; 80 % coverage in brackets)

| Model | E1 | T10 | T20 | Ambient |
|---|---|---|---|---|
| two-process (`tp8`) | **1.27** | **2.43** (0.78) | 0.90 (0.95) | **0.95** (0.94) |
| one process, generative + speed (`gen8_frail`) | 1.39 | 2.56 (0.69) | **0.88** (0.96) | 1.06 (0.96) |
| stage emission (`gf_bayes`, 12-03) | 0.83 | 2.00 (0.98) | 4.51 | 6.11 |
| transformer | 0.74 | 7.33 | 0.55 | 0.59 |

Two-process minus one process (paired fruit bootstrap): E1 −0.126 [−0.207, −0.042] ✱, T10 −0.135 [−0.195, −0.076] ✱,
T20 +0.019 [−0.014, +0.049], ambient −0.113 [−0.153, −0.070] ✱.

## What the numbers say

1. **Separating colour from softening helps the forecasts.** Significantly better than the one-process generative
   filter in distribution, at 10 C (with better-calibrated intervals, 0.78 vs 0.69) and at ambient; tied at 20 C.
2. **Not by reading photos better.** Same-age ranking is unchanged (0.548 vs 0.544). The gain is in the timing of
   spoilage, consistent with the softening coordinate no longer being forced to explain the photos.
3. **It keeps the generative filter's warm-temperature robustness** (0.90 and 0.95 against 4.5 and 6.1 for the stage
   emission) and inherits its in-distribution cost (1.27 vs 0.83).
4. The colour clock learns the same temperature response as the softening clock: activation-energy difference
   0.1-0.9 J/mol in all six runs (prior sd 20,000), colour 20-33 % slower (log ratio −0.22 to −0.39; storage-planning
   study). With three constant temperatures the data give the two processes no reason to respond differently.

## What this changes

- The two-process filter is the best generative latent model: the one to carry into the paper as the photo-reading
  variant, with the in-distribution cost stated.
- Its colour/softening split is what a storage plan would need (study 2026-12-08_storage-planning), but the data give
  it no reason to learn different temperature responses.
