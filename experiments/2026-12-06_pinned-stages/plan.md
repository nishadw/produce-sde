# Pinned stages (2026-12-06)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-06_pinned-stages/` · **Run:** `bash run_umiacs.sh exp pinned-stages main`

## Question
Once the grid filter's stage thresholds are pinned so photos can move the ripeness estimate, do photos start to matter:
better forecasts, same-age ranking, temperature inference?

## Why
`inspect_one_photo_gf.py` on the 2026-12-03 multi-photo grid filters (`gf_bayes`, `gf_base`, E1): the four stage thresholds
sit within 3.4–3.8 with a sharp link (scale 0.09–0.15), the starting ripeness is ≈ 0, and the ripeness read from a photo
is the same for every photo (sd 1e-8). The photo can only say "stage 1 or later". The filter's forecasts therefore come
from elapsed time and the clock. This explains the same-age C-index at chance (0.50 vs the transformer's 0.62), the
failed temperature inference, and why no photo-feature change (2026-12-06 rate features) made a difference. In the
one-photo study, thresholds fixed in stage units fixed the same collapse.

## Arms (grid filter, `gf_bayes` training settings, `model.fixed_thresholds=true`; 4 splits × 3 seeds)
| Run | Clock |
|---|---|
| `pin_bayes` | Bayesian Arrhenius with offsets |
| `pin_ratkowsky` | Ratkowsky square-root law |
| linked | `gf_bayes` (free thresholds), `transformer`, `wiener` |

Plus same-age C-index and temperature inference (starts 0 and 2, gaps 2/4/8) on the `E1` models.

## Success criteria (fixed before running)
1. Photos matter: same-age C-index of a pinned arm ≥ 0.58 (free thresholds: 0.50; transformer: 0.62).
2. In-distribution CRPS no worse than `gf_bayes` (paired bootstrap).
3. Temperature inference: inferred temperatures differ by true storage (cold call ≥ 75 % at an 8-day gap).

## Log
- 2026-12-06: planned.
- 2026-12-06: done; see report.md.
