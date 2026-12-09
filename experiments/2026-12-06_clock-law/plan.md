# Clock law (2026-12-06)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-06_clock-law/` · **Run:** `bash run_umiacs.sh exp clock-law main`

## Question
Does a clock with fewer free parameters (Arrhenius without group offsets, or the Ratkowsky square-root law) fix the grid
filter at warm held-out temperatures without losing cold storage?

## Why
The 2026-12-03 grid filter with the Bayesian Arrhenius clock (curve + one rate offset per storage group) was tied with the
transformer in-distribution and best at 10 °C (2.05, coverage 0.98) but collapsed at held-out 20 °C and ambient (3.76 and
5.39 CRPS, seed spread ±1.4–1.7). With two training groups the curve and the offsets can trade off.

## Arms (grid filter, `gf_bayes` settings of 2026-12-03; 4 splits × 5 seeds)
| Run | Clock |
|---|---|
| `gf_bayes` (linked, 2026-12-03) | Bayesian Arrhenius, curve + per-group offsets (prior sd 0.3) |
| `arr_nooff` | Bayesian Arrhenius, offsets pinned at 0 (prior sd 1e-4): uncertainty in Ea only |
| `ratkowsky` | Ratkowsky square-root law, `sqrt(rate) = b (T − T_min)`, Bayesian `T_min ~ N(2 °C, 4²)`, no offsets |
| `transformer`, `wiener` (linked) | baselines |

## Success criteria (fixed before running)
1. One new arm has T20 and ambient CRPS within 0.2 of the transformer, with 80 % coverage ≥ 0.8.
2. The same arm keeps T10 CRPS ≤ 2.5 with coverage ≥ 0.8.
3. The same arm stays not significantly worse than the transformer in-distribution.

## Log
- 2026-12-06: planned.
- 2026-12-06: four runs (`arr_nooff` T20; `ratkowsky` E1, T20, ambient) crashed on a non-finite loss in some seeds, which also stopped their remaining seeds. The trainer now skips a non-finite step (keeping parameters and optimiser state) and fails only if more than half of an epoch's steps are non-finite (test: `test_nonfinite_steps_are_skipped`); the four runs reran with every seed.
- 2026-12-06: done; see report.md.
