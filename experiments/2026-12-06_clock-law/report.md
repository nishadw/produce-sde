# Clock law: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md), [`tables/significance.md`](tables/significance.md).

## Verdict
**No arm meets all three criteria. The clock faces a trade-off between cold and warm held-out temperatures.**

| CRPS (coverage) | In-dist. (recal.) | T10 | T20 | Ambient | seeds |
|---|---|---|---|---|---|
| Arrhenius + group offsets (12-03) | 0.83 | **2.05** (0.98) | 3.76 (0.41) | 5.39 (0.18) | 5 |
| Arrhenius, no offsets | 0.99 | 6.23 (0.09) | 0.74 (0.96) | 1.09 (0.82) | 5 |
| Ratkowsky square-root law | 0.84 | 2.94 (0.35) | 0.78 (0.69) | **0.82** (0.87) | 4 / 5 / 4 / 2 |
| transformer | **0.74** | 7.36 (0.16) | **0.54** (0.95) | 0.71 (0.84) | 5 |
| Wiener (reads labels) | 1.24 | 2.20 (0.74) | 0.78 (0.94) | 0.93 (0.92) | 5 |

## What the numbers say
1. The excellent cold-storage coverage of 2026-12-03 came from the unseen group's offset prior (sd 0.3 on the log rate):
   that is the uncertainty that widened T10 forecasts. The same offsets let the curve drift at warm held-out groups.
   Removing them fixes the warm groups and loses the cold.
2. The Ratkowsky law sits between: as good as the offset clock in-distribution and the best latent model at ambient,
   but its T10 intervals are too narrow (0.35), and it is numerically unstable: some seeds hit non-finite losses
   repeatedly (E1 4/5, T20 4/5, ambient 2/5 finished; not reproduced with NaN debugging on, cause not found).
3. A clock that is honest about unseen *cold* without drifting at unseen *warm* temperatures is still open; a
   direction is an offset prior that grows with distance from the training temperatures.
