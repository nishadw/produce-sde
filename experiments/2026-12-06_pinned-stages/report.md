# Pinned stages: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/same_age.json`](tables/same_age.json),
[`tables/temperature/summary.md`](tables/temperature/summary.md).

## Verdict
**Pinning the stage thresholds did not make photos matter** (criteria 1 and 3 not met; 2 not met: worse).

| | In-dist. CRPS (recal.) | T10 | T20 | Ambient | Same-age C |
|---|---|---|---|---|---|
| pinned, Bayesian Arrhenius | 0.91 | 3.43 | 1.91 | 3.85 | 0.51 |
| pinned, Ratkowsky (1–3 seeds) | — | 2.35 | 0.40 | 0.54 | — |
| free, Bayesian Arrhenius (12-03) | 0.83 | 2.00 | 4.51 | 6.11 | 0.50 |
| transformer | 0.74 | 7.33 | 0.55 | 0.59 | 0.63 |

The temperature tables have no Ratkowsky rows: temperature inference crashed on that clock (fixed 2026-12-09), so the
temperature result covers the Arrhenius run only. The inferred temperature is still the same for every fruit. With thresholds pinned the photo emission stays flat, so
the cause is elsewhere: most likely the learned link scale (how sharply ripeness maps to a stage) growing until a photo's
stage says little about ripeness. In the one-photo setting the photo is the only evidence and the scale stays sharp; with
a time series, elapsed time explains the data and the likelihood does not need the photos.

Next: fix the link scale (or train the photo emission to predict ripeness directly with its own supervised loss).
Pinned Ratkowsky shows the best warm held-out scores of any latent model (0.40, 0.54) but on 1–2 seeds of 3; its
instability (see clock law) left E1 without a finished run.
