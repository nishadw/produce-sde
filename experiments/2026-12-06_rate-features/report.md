# Rate features: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/same_age.json`](tables/same_age.json),
[`tables/temperature/summary.md`](tables/temperature/summary.md).

## Verdict
**No criterion met, and the reason is the model, not the features.**

| | In-dist. CRPS (recal.) | T10 CRPS (cov.) | Same-age C-index |
|---|---|---|---|
| ResNet, full photo | 0.83 | 2.00 (0.98) | 0.50 |
| ResNet, fruit only | 0.82 | 2.08 (0.98) | 0.50 |
| calibrated colour | 0.83 | 3.41 (0.56) | 0.50 |
| pair-trained encoder | 0.83 | 3.06 (0.65) | 0.51 |
| transformer (ResNet) | 0.74 | 7.36 (0.16) | 0.62 |

The pair-trained encoder works on its own task (predicted vs true gap between two photos of a held-out fruit: r = 0.86
on E1, 0.91 on T10), yet nothing changes downstream: every feature set gives the same in-distribution score, the same
chance-level same-age ranking, and the same inferred temperature for every fruit.

## Why
The grid filter does not use the photos (found here, confirmed in [pinned stages](../2026-12-06_pinned-stages/report.md)):
its stage thresholds sit in a narrow band with a sharp link and the ripeness read from a photo is identical for every
photo (sd 1e-8, `inspect_one_photo_gf.py`). Its forecasts come from elapsed time and the clock. No feature can help
until the photo emission carries information.

Also found and fixed while debugging: the forecast's posterior over per-fruit speed and `log_evidence` conditioned on
surviving 10^6 days (see the 2026-12-03 grid-filter plan log). Rerunning after the fix changed nothing measurable here.
