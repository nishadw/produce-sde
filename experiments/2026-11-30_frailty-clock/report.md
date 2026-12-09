# Frailty clock: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md),
[`tables/verdict.json`](tables/verdict.json). Run outputs: `outputs/2026-11-30_frailty-clock/` (cluster). 7 variants × 4 splits
× 5 seeds, all 140 runs complete. Six latent-SDE jobs died on a faulty node (tron29) and were rerun elsewhere
(`submit.sh rerun`); the model code is the same for every run (538c217).

## Verdict against the success criteria

**Neither criterion is met by any variant.** Per the plan, the next study is exact grid-filter training of the
progression coordinate.

| Variant | 1. In-distribution: CRPS − transformer (recal.) | 2. T10: MAE ≤ 3.0 d and 80 % cov. ≥ 0.6 |
|---|---|---|
| `sde_frailty` | +0.187 [+0.114, +0.272], significantly worse | 4.9 d, 0.25: fails both |
| `sde_bayes` | +0.231 [+0.158, +0.325], significantly worse | 4.1 d, 0.92: coverage met, MAE not |
| `sde_full` | +0.214 [+0.149, +0.292], significantly worse | 4.0 d, 0.98: coverage met, MAE not |

## Results

CRPS, mean over 5 seeds (in-distribution recalibrated; held-out raw). No model reads stage labels at test time except
the Wiener process.

| Model | In-dist. | T10 (cold) | T20 | Ambient |
|---|---|---|---|---|
| transformer | **0.74** | 7.36 (cov. 0.16) | **0.54** | **0.71** |
| Wiener process (reads labels) | 1.24 | **2.20** (cov. 0.74) | 0.78 | 0.93 |
| latent SDE, select on loss | 0.95 | 4.86 (0.06) | 0.78 | 0.97 |
| + select on val CRPS | 0.91 | 4.19 (0.13) | **0.52** | 1.15 |
| + per-fruit clock | 0.93 | 3.74 (0.25) | 0.56 | 1.12 |
| + Bayesian clock | 0.97 | 2.61 (0.92) | 0.69 | 1.28 |
| + transformer encoder | 0.95 | 2.52 (0.98) | 0.73 | 1.30 |

Each step against the one before (paired fruit bootstrap, Δ CRPS, ✱ = significant):

| Step | In-dist. | T10 | T20 | Ambient |
|---|---|---|---|---|
| select on val CRPS | −0.04 ✱ | −0.67 ✱ | −0.26 ✱ | +0.18 ✱ |
| + per-fruit clock | +0.02 | −0.46 ✱ | +0.04 ✱ | −0.03 ✱ |
| + Bayesian clock | +0.04 | −1.13 ✱ | +0.13 ✱ | +0.15 ✱ |
| + transformer encoder | −0.02 | −0.09 ✱ | +0.03 ✱ | +0.03 ✱ |

## What the numbers say

1. **Per-fruit speed is not why the transformer wins in-distribution.** The per-fruit clock changes in-distribution
   CRPS by +0.02 (not significant), and the gap to the transformer stays at +0.19 to +0.23 in every variant. The
   transformer encoder does not close it either (−0.02, not significant). The gap lies in the dynamics or the
   training objective, not the encoder and not a missing speed variable.
2. **Without test-time labels the gap is larger than reported on 2026-11-05.** The base model scores +0.21 against
   the transformer here, versus +0.11 for the guided model that read stage labels. The earlier table flattered the
   latent SDE.
3. **Clock uncertainty is the large effect at cold storage.** T10 CRPS falls from 4.19 to 2.52 across the three
   additions, and 80 % coverage rises from 0.13 to 0.98. The Bayesian clock alone gives −1.13. The best latent SDE
   is now 0.32 CRPS and 1.0 day behind the Wiener process at T10, down from 2.7 and 2.5.
4. **The same uncertainty costs elsewhere.** The Bayesian clock widens raw in-distribution intervals to 11 days at
   0.99 coverage (raw CRPS 1.33) and hurts T20 and ambient (+0.13, +0.15). Recalibration repairs in-distribution
   (0.97), not transfer. A plausible cause, not yet checked: the variational posteriors of Ea and the group offsets
   do not shrink on seen data, so seen temperatures carry prior-sized uncertainty. Read `ea_log_sd_q` and
   `group_log_sd` from a saved model to test it.
5. **Selecting on validation CRPS is a clear default.** It helps in-distribution, T10 and T20; it hurts ambient, the
   group whose rate no Arrhenius law fits.
6. **No model is good everywhere.** The transformer fails cold storage (7.4); the Wiener process is weakest
   in-distribution (1.24) but reads labels; the latent SDE sits between them on every split. Its worst split
   (T10, 2.52) is worse than the Wiener process's worst (T10, 2.20), so a robustness claim over the classical
   model does not hold either.

## What this changes

- Make `train.select_on=crps` the default for the latent models.
- Next study, as planned: exact grid-filter training of the progression coordinate (forward Kolmogorov filter for its
  marginal likelihood). It targets point 1, the training objective.
- Before reusing the Bayesian clock, check point 4; if the posteriors do not shrink, weight the clock KL by the
  number of instances rather than items, or use the uncertainty only for groups outside the training set.
- Stop presenting rater-label results as the latent SDE's in-distribution standing.
