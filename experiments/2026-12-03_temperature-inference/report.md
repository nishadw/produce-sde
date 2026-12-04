# Temperature from photos: results

Plan: [plan.md](plan.md). Table: [`tables/summary.md`](tables/summary.md). Run outputs:
`outputs/2026-12-03_temperature-inference/` (cluster). Inverts the `2026-12-03_grid-filter` models (`gf_base`,
`gf_full`), seeds 1–5; starts 0/2/4 days, gaps 2/4/8 days; flat prior on 2–30 °C.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Cold call ≥ 90 % at a 4-day gap (E1) | **Not met.** 40–60 %, chance level (`gf_full` 0.60, `gf_base` 0.40). |
| 2. Inferred-T forecast within 0.10 CRPS of true-T, better than 20 °C for cold fruit | **Not met in-distribution** (e.g. `gf_full`, start 0, gap 4: true T 2.78, inferred 4.02, fixed 20 °C 4.87). At held-out T10 the inferred-T forecast does beat a fixed 20 °C (2.3–3.8 vs 4.9–8.8), only because the inference leans cold for every fruit. |

**Unresolved anomaly.** The forecast scores for 2- and 4-day gaps from the same start are identical to four decimals
on two seeds checked (e.g. seed 1, start 0: true-T CRPS 2.5487 for both, on 71 vs 70 fruit), which forecasts from
different "now" days should not be. `collate` places "now" at the second photo correctly, and on synthetic data the two
gaps differ (1.613 vs 1.629), so the cause is not found. The temperature conclusion below does not depend on these
columns (the inferred temperature itself differs between the two gaps); the forecast comparisons in criterion 2 should
be treated as unverified.

## What the numbers say

**The photos carry no usable temperature information through this model.** The inferred temperature is the same for
every fruit at a given start and gap, whatever its true storage (e.g. 10 → 16.0, 18.7 → 16.0, 20 → 16.0 °C): the
evidence is nearly flat over temperature, so the posterior is the prior's midpoint, drifting colder as the gap grows
(the "no movement" bias seen in `tests/test_grid_filter.py`, where 5 photos at 10 °C pushed the evidence to the slowest
clock and 10 photos were needed).

Why, from the model's structure:
1. The photo emission says only which ripeness stage a photo shows. Over 2–8 days most fruit move less than one stage
   at 10 °C and about one at 20 °C, so two photos rarely differ in what the emission can express.
2. With per-fruit speed integrated out (`gf_full`), a slow fruit at 20 °C and a normal fruit at 10 °C explain the same
   photos equally well: the confound predicted in the planning discussion.

## What this changes

- Temperature inference is dropped as a paper claim with these photo features. It needs a continuous photo emission
  (photo → ripeness directly, not through five stages) and photos far enough apart to show movement, or a logged
  temperature (see the data request).
- The app should ask the user where the fruit is stored rather than infer it.
