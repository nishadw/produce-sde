# Filter adjoint (2026-12-08)

**Status:** done · **Outputs:** `experiments/2026-12-08_filter-adjoint/tables/` (local, CPU) · **Run:** `python scripts/analysis/gradient_cost.py --out experiments/2026-12-08_filter-adjoint/tables/gradient_cost.json`

## Question
Is reverse-mode differentiation of the grid filter the backward Kolmogorov solve, and does its gradient cost stay flat as the observation span grows, unlike backprop through an SDE solver?

## Setup
- Identity: `tests/test_filter_adjoint.py` runs the backward recursion by hand (transposed propagator = backward
  Kolmogorov operator, emissions multiplied in, from the censoring observation back to the first photo) and compares
  `g_0 / (g_0 . p_0)` with `jax.grad` of the filter's log-likelihood with respect to the initial density.
- Cost: `scripts/analysis/gradient_cost.py`, 16 fruit x 6 photos x 8 features spread over 8 ... 256 days; compiled
  gradient of each training loss (generative grid filter vs ELBO latent SDE, both Bayesian Arrhenius clock); XLA
  temporary memory and median time of 3 calls, CPU.

## Success criteria (fixed before running)
1. The autodiff gradient equals the backward message to numerical precision (rtol 2e-3), for spoiled and censored fruit.
2. Grid-filter gradient memory constant (within 5 %) as the span grows 16x.

## Log
- 2026-12-08: planned and run (local CPU).
