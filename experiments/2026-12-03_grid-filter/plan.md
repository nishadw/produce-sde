# Grid filter (2026-12-03)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-03_grid-filter/` · **Run:** `bash run_umiacs.sh exp grid-filter main`

Experiment 1 of 4 in the paper plan (avocado: exact training, one photo + storage, temperature inference; mango:
ripeness vs firmness). Every later study uses the model chosen here.

## Question
Does exact grid-filter training of the ripeness coordinate fix the latent SDE's over-wide intervals and close its
in-distribution gap to the transformer, while keeping cold-storage extrapolation?

## Why
The latent SDE is trained on an ELBO with a ~2-nat gap that biases rates and inflates the noise 30–45 % (verifier
report). Without test-time labels it trails the transformer by 0.17–0.23 CRPS in-distribution (2026-11-30). Its
ripeness coordinate is one-dimensional, so its density can be carried exactly on a 160-node grid: forward Kolmogorov
propagation between photos, photo emissions at each visit, the exact marginal likelihood as the training objective.
The old FPT filter (removed 2026-11-17) was the most stable model of the October study (CRPS 0.89 ± 0.008, with labels).

## Model (code: `src/ripen/models/grid_filter.py`)
- Photos are the only evidence in the filter, in training and at test; stage labels supervise the photo's soft stage
  by cross-entropy (`aux_stage_weight=1`) and never enter a forecast.
- `frailty=true`: each fruit's speed `e^rho` is integrated out by 7-node Gauss–Hermite quadrature (exact Bayesian
  inference over the speed, not an amortised posterior).
- `clock=bayes_arrhenius`: as in 2026-11-30; 8 clock draws per forecast; the clock's parameters train at 30× the
  learning rate (`train.clock_lr_mult`, 3× on top of lr 1e-2). `inspect_clock.py` on the 2026-11-30 models showed why: the posterior
  spreads barely left their priors even for groups seen in training (Ea 0.35 → 0.25–0.33; group offsets
  0.30 → 0.21–0.25), because a few hundred steps at lr 1e-3 move a log-spread by at most ~0.5. That explains the
  over-wide intervals of the 2026-11-30 Bayesian-clock variants.
- Model selection on validation CRPS over prefixes of 1, 3, 5, 8 and 12 photos.

## Setup
| Variant | Config |
|---|---|
| `gf_base` | grid filter, point Arrhenius clock |
| `gf_bayes` | + Bayesian clock |
| `gf_full` | + per-fruit speed (quadrature) |
| baselines (reused, same splits and seeds) | `transformer`, `wiener`, `sde_crps`, `sde_full` from 2026-11-30, linked into this study's output root |

Mendeley avocados, ResNet-18 features; splits `E1` (fixed random) and held-out `T10`, `T20`, `Tamb`; seeds 1–5.
Before the runs: `inspect_clock.py` on the 2026-11-30 `sde_bayes` models to see whether the clock posterior shrank.

## Success criteria (fixed before running)
1. In-distribution (recalibrated): the best grid-filter variant is within 0.10 CRPS of the transformer, or not
   significantly worse (paired fruit bootstrap).
2. T10 (raw): CRPS ≤ 2.5 with 80 % coverage ≥ 0.8.
3. In-distribution raw 80 % coverage between 0.80 and 0.90 without recalibration (the latent SDE: 0.91–0.99).
4. If criterion 1 fails but 2 holds, the later studies use the grid filter anyway (exact, simulation-free, and it
   gives the photo evidence that temperature inference needs); the paper drops the in-distribution claim.

## Log
- 2026-12-03: planned; model and tests in place (fast suite + slow evidence-recovery test pass).
- 2026-12-03: first submission cancelled: with patience 10 a gf_base E1 run stopped at epoch 11 (test CRPS 3.3, C 0.58) while
  validation CRPS still fell elsewhere (T10 split: 0.49 by epoch 31); resubmitted with patience 30, up to 100 epochs.
- 2026-12-03: clock inspection (job 8711662) confirms the under-trained clock posterior; added `clock_lr_mult`.
- 2026-12-03: learning-rate probe (job 8712109; gf_base, E1, seed 1, 60 epochs, no early stop): validation CRPS at epoch 59 was 1.23 / 1.03 / 0.89 for lr 1e-3 / 3e-3 / 1e-2 (test 1.38 / 1.04 / 0.97). All runs use lr 1e-2, up to 120 epochs, patience 40; the clock multiplier is 3 (clock lr 3e-2). The lr 1e-3 runs are superseded.
- 2026-12-04: done; see report.md.
- 2026-12-06: **bug fixed** (`GridFilter._forecast_one_clock`, `log_evidence`): both conditioned on surviving to day 10^6 instead of "unspoiled at the last photo", adding log 1e-20 ≈ −46 to every per-fruit-speed node. The speed posterior in forecasts was pushed to the slowest node, and the photo evidence for temperature was swamped (every fruit got the same inferred temperature). Models with per-fruit speed (`gf_full`, one-photo `_full`) and every temperature inference were rerun; models without it have one node and were unaffected.
