# Two process (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_two-process/` · **Run:** `bash run_umiacs.sh exp 2026-12-08_two-process <stage>`

## Question
Does a two-process ripening model (colour and softening as separate diffusions with a shared per-fruit speed) let photos inform how fast a fruit softens, beating the one-dimensional generative filter?

## Why
With one ripeness number, what a photo shows (colour) and what ends shelf life (softening) are forced onto one axis.
Here colour `C` and softening `S` are separate monotone diffusions; spoilage is `S` crossing its boundary; photos are
a generative density of `(C, S)`. The fruit's speed `e^rho` is shared by both and integrated out exactly, so a fruit
whose colour moves fast is inferred to soften fast (`tests/test_grid_filter_2d.py::test_fast_colour_means_sooner_spoilage`).
Colour has its own activation energy (`dEa`), which is what makes a storage schedule matter (idea E).

## Setup
- Data and splits: public avocado; E1, T10, T20, Tamb.
- Model `tp8`: `model=grid_filter_2d` (24 x 48 grid, 11 propagator powers, Bayesian Arrhenius softening clock, colour clock ratio + `dEa`,
  shared frailty, 5 nodes), `feature_pca=8`; training as the 12-03 grid filter (lr 1e-2, 120 epochs, patience 40,
  CRPS selection, `clock_lr_mult=3`).
- Comparison: `gen8_frail` (1-D generative filter, same features and frailty; study 2026-12-08_generative-emission),
  `gf_bayes` and transformer (12-03).
- Seeds 1-3.

## Success criteria (fixed before running)
1. Same-age C-index (E1) above `gen8_frail`'s by >= 0.03, or >= 0.58 if `gen8_frail` is below 0.55.
2. E1 recalibrated CRPS not worse than `gen8_frail` + 0.05; T10 CRPS <= 2.5 with coverage >= 0.8.

## Log
- 2026-12-09: the first submission (jobs 8821514-8821552) died with non-finite loss (A) or was cancelled before running
  (D). Root cause and fix: commits 7a40b18 (train loop skips steps with a NaN gradient) and 6a28e0e (hidden visits divide
  by 1; collapse floor Z_MIN = 1e-15, was 1e-20). All runs resubmitted on the fixed code; the two pre-fix A runs discarded.
- 2026-12-08: planned. Code + tests: `ripen.models.grid_filter_2d.GridFilter2D`, `fpt_pde.reflecting_generator`.
