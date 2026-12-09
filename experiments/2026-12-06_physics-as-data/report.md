# Physics as data: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md).

## Verdict
**The temperature law has to be in the model.** Arrhenius-warped training data help the transformer at every held-out
temperature, but at 10 °C it stays ~5 days of CRPS behind the grid filter.

| CRPS | In-dist. (recal.) | T10 | T20 | Ambient |
|---|---|---|---|---|
| transformer + warped data | 0.95 | 7.02 | 0.60 | 0.61 |
| transformer, temperature input | 0.87 | 7.39 | 0.78 | 0.90 |
| transformer, group embedding (11-30) | **0.74** | 7.36 | **0.54** | 0.71 |
| grid filter, Bayesian clock | 0.83 | **2.05** | 3.76 | 5.39 |

Augmentation vs no augmentation: T10 −0.37 ✱, T20 −0.18 ✱, ambient −0.29 ✱; in-distribution +0.08 (not significant).

Found and fixed on the way: the discrete-survival likelihood gave zero probability to spoilage windows past the 45-day
horizon (warped cold copies cross it often); the first run was discarded.
