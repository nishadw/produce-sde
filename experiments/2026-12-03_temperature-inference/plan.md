# Temperature from photos (2026-12-03)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-03_temperature-inference/` · **Run:** `bash run_umiacs.sh exp temperature-inference main` (after grid-filter)

Experiment 3 of 4. No new training: it inverts the grid filters trained in `2026-12-03_grid-filter`.

## Question
Can two photos a few days apart tell how warm a fruit was stored, and does forecasting with the inferred temperature
match forecasting with the true one?

## Method (`scripts/run/infer_temperature.py`)
Ripening speed is an Arrhenius function of temperature, `kappa(T) = kappa_ref exp(-Ea/R (1/T - 1/T_ref))`. For a fruit
photographed on days `s` and `s + g`, the grid filter gives the photo evidence `log p(photos | kappa(T))` with the
fruit's own speed integrated out. A flat prior on 2–30 °C turns it into a posterior over T. The clock is the
Arrhenius curve with no storage-group offset, so the group label cannot leak. Forecasts after the second photo are
scored under the true T, the posterior over T, and a fixed 20 °C (an app that never asks).

Known limit, found while testing (`tests/test_grid_filter.py`): over a short window at a cold temperature the fruit
barely moves, the photos carry stage-level information only, and the evidence prefers ever-slower clocks. The gap is
therefore varied.

## Setup
- Models: `gf_full` and `gf_base` from `2026-12-03_grid-filter`, seeds 1–5, splits `E1` (all three temperatures in
  training) and `T10` (cold never seen in training: the honest app case), plus `T20`.
- Starts `s` ∈ {0, 2, 4} days, gaps `g` ∈ {2, 4, 8} days; every test fruit unspoiled at `s + g`.
- Truth: 10, 18.7 and 20 °C (the ambient group's 18.7 is a mean; T20 and ambient are not separable).

## Success criteria (fixed before running)
1. With `g` = 4 days, the cold call (P(T < 15 °C) > 0.5) is right for ≥ 90 % of fruit on `E1`.
2. Forecasting with the inferred T is within 0.10 CRPS of the true T, and better than a fixed 20 °C for cold fruit.
3. Reported either way: how the answer changes with the gap, and on `T10` where cold was never trained.

## Log
- 2026-12-03: planned.
- 2026-12-04: done; see report.md.
- 2026-12-06: **bug fixed** (`GridFilter._forecast_one_clock`, `log_evidence`): both conditioned on surviving to day 10^6 instead of "unspoiled at the last photo", adding log 1e-20 ≈ −46 to every per-fruit-speed node. The speed posterior in forecasts was pushed to the slowest node, and the photo evidence for temperature was swamped (every fruit got the same inferred temperature). Models with per-fruit speed (`gf_full`, one-photo `_full`) and every temperature inference were rerun; models without it have one node and were unaffected.
