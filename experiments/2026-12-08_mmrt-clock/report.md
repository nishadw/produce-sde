# MMRT clock: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md).
Run outputs: `outputs/2026-12-08_mmrt-clock/` (cluster). 3 seeds. Three `mmrt_nooff` runs (seed 1 T20 and ambient,
seed 2 E1) died of the NaN-gradient bug on pre-fix code and were rerun on the fixed filter (commit 6a28e0e); see the
plan log. Ratkowsky has 2 seeds at T20 and ambient (12-06 study).

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. One clock good everywhere held out (T10 ≤ 2.5, coverage ≥ 0.8; T20, ambient ≤ 1.2) | **Not met.** With offsets: T10 2.69 (0.98) but T20 3.50, ambient 3.47. Without: T20 0.83, ambient 1.05 but T10 5.53 (0.16). |
| 2. E1 ≤ 0.88 | **Met with offsets** (0.822, tied with `gf_bayes`); not without (0.983). |
| Partial: `mmrt_nooff` beats `arr_nooff` at T10 without losing T20 / ambient | **Mostly.** T10 −0.70 ✱ (5.53 vs 6.22); ambient −0.10 ✱; T20 +0.08 ✱ (slightly worse). |

## Results (CRPS in days; E1 recalibrated, held-out raw; 80 % coverage in brackets)

| Clock | E1 | T10 | T20 | Ambient |
|---|---|---|---|---|
| MMRT + offsets | 0.82 | 2.69 (0.98) | 3.50 (0.44) | 3.47 (0.38) |
| MMRT, no offsets | 0.98 | 5.53 (0.16) | 0.83 (0.79) | 1.05 (0.83) |
| Arrhenius + offsets (12-03) | 0.83 | **2.00** (0.98) | 4.51 (0.27) | 6.11 (0.07) |
| Arrhenius, no offsets (12-06) | 0.99 | 6.22 (0.09) | **0.75** (0.96) | 1.15 (0.81) |
| Ratkowsky (12-06) | 0.84 | 2.78 (0.39) | 0.88 | **0.82** |

## What the numbers say

1. **Curvature softens the trade-off but does not remove it.** With group offsets, MMRT cuts the warm failures
   (T20 −1.02 ✱, ambient −2.64 ✱ against straight Arrhenius) at a cost at 10 C (+0.69 ✱). Without offsets it gains
   0.7 days at 10 C (still 5.5, intervals far too narrow).
2. **Likely the prior does the work.** With two training temperatures the data can hardly identify the curvature
   `dCp`, so its `N(0, 4000^2)` prior probably sets most of the widening and bending (the posterior was not inspected;
   unverified). A physically meaningful curvature helps less than letting photos pin each fruit's state: the
   generative emission, with the same Bayesian Arrhenius clock and offsets, brings T20 and ambient under 1.1 days.
3. In distribution the clock law does not matter (0.82-0.84 with offsets).

## What this changes

- The cold/warm trade-off is not a wrong functional form for temperature that one extra parameter fixes; most likely
  it is the offsets and `Ea` trading off with only two training groups (an inference, not tested directly). The generative-emission result shows the remedy is evidence
  about each fruit, not a better curve. MMRT is reported as a partial improvement over straight Arrhenius.
