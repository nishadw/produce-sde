# Photo emission (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_photo-emission/` · **Run:** `bash run_umiacs.sh exp photo-emission main`

The last experiment before writing (time-boxed: one run, no iteration).

## Question
With the photo emission anchored (stage units, fixed link sharpness, capped spread, supervised read-out), do photos
finally move the grid filter's ripeness estimate?

## Why
The grid filter ignores photos (2026-12-06 rate features, pinned stages): same-age C-index 0.50 vs the transformer's 0.62,
the same inferred temperature for every fruit. Pinning the thresholds alone did not help. The remaining ways the
emission can go flat are the learned link sharpness and, for a continuous emission, a learned spread. This run closes
all of them at once.

## Arm (E1 and T10, 3 seeds; `gf_bayes` training settings)
`anchored`: `model.emission=continuous model.fixed_thresholds=true model.learn_link_scale=false model.link_scale=0.5
model.emission_sd_max=1.0` with the Bayesian Arrhenius clock. The continuous read-out mu(photo) is supervised by the stage
labels through the fixed ordinal head (cross-entropy), so it is in stage units; labels never enter a forecast.
Compared with `gf_bayes` (free) and the transformer, linked from 2026-12-03.

## Success criteria (fixed before running)
1. Same-age C-index ≥ 0.58 in-distribution.
2. Inferred temperatures differ by true storage (cold call ≥ 75 % at an 8-day gap).
3. In-distribution CRPS no worse than `gf_bayes`, and T10 CRPS ≤ 2.5.
If 1 fails, the paper reports the photo emission as an open limitation.

## Log
- 2026-12-08: planned; `emission_sd_max` added (test `test_emission_sd_cap`).
