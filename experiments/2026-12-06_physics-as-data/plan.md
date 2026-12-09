# Physics as data (2026-12-06)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-06_physics-as-data/` · **Run:** `bash run_umiacs.sh exp physics-as-data main`

## Question
Does a black-box transformer trained on Arrhenius-warped sequences extrapolate to cold storage as well as the physics
model?

## Why
At held-out 10 °C the transformer scores 7.36 CRPS and the grid filter with the Bayesian clock 2.05. That gap could come
from the physics being *in the model* or only from the physics *knowing what cold looks like*. Under an Arrhenius clock a
fruit moved from T to T' looks the same at the same ripeness and gets there after `kappa(T)/kappa(T')` times as long
(`ripen.data.schema.arrhenius_warp`). Feeding those warped sequences to the transformer separates the two explanations.

## Arms (4 splits × 5 seeds; transformer d_model 32, 1 layer, as tuned)
| Run | What |
|---|---|
| `tf_temp` | transformer, temperature as input, no storage-group embedding (control) |
| `tf_aug` | same + 2 Arrhenius-warped copies of every training fruit at random temperatures 4–24 °C (Ea 50 kJ/mol, the clock's prior) |
| `transformer`, `gf_bayes`, `wiener` (linked) | the 2026-11-30 transformer (group embedding), the grid filter, the classical model |

Weighted conformal prediction, considered in planning, was dropped: its coverage guarantee needs the test temperature to
appear in the calibration data, which a held-out temperature never does.

## Success criteria (reported either way)
1. If `tf_aug` reaches T10 CRPS ≤ 2.5 with coverage ≥ 0.8: the physics law matters, in data or in model.
2. If not, and it stays far from `gf_bayes`: the law has to be in the model.
3. `tf_aug` is not significantly worse than `tf_temp` in-distribution (augmentation should not cost accuracy).

## Log
- 2026-12-06: planned.
- 2026-12-06: first run (jobs 8766866-8766875) superseded: training loss 800-1200 for `tf_aug`. Cause: a bug in `interval_log_prob_from_logits` (all discrete-survival models): a spoilage window ending past the 45-day horizon excluded the "after H" bin, so its probability was zero. Warped cold copies stretch times ~3.3x and often cross the horizon. Fixed (test: `test_interval_beyond_horizon_uses_the_after_bin`); both arms rerun. Earlier transformer results are barely affected (windows past 45 days are rare in the real data) and were not rerun.
- 2026-12-06: done; see report.md.
