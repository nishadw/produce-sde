# Storage planning: results

Plan: [plan.md](plan.md). Tables: [`tables/cost0/`](tables/cost0/) (planner on P(ready) only, the criterion's
comparison), [`tables/E1/`](tables/E1/), [`tables/T10/`](tables/T10/) (planner with a cooling cost of 0.02 per degree-day
below 20 C), one JSON per seed with every fruit's plan. Models: the two-process `tp8__E1` and `tp8__T10` runs, seeds
1-3; 40 test fruit each after 3 photos; deliver in 7 days.

Design correction (2026-12-09): the first run optimised P(ready) minus a cooling cost but the criterion compares raw
P(ready) with the best constant temperature, which pays no cost; the comparison that matches the criterion is the
zero-cost run (`--cool-cost 0`, `tables/cost0/`). Both are reported.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Planner finds the optimum (plan ≥ best constant − 0.005 in P(ready)) | **Met.** Zero cost: plan − best constant = −0.0003 (E1), −0.0001 (T10) on average; worst fruit −0.027. |
| 2. A schedule matters (plan > best constant + 0.02) | **Not met, as derived before running.** Largest gain over the best constant: +0.002. Learned dEa 0.1-0.9 J/mol in all six runs. |

## Results (mean P(ready and unspoiled on delivery) over 120 fruit per split)

| Split | 20 C throughout | Best constant temperature | Planned schedule (no cost) | Planned schedule (cost 0.02) |
|---|---|---|---|---|
| E1 | 0.115 | 0.190 | 0.190 | 0.152 |
| T10 | 0.147 | 0.244 | 0.244 | 0.191 |

## What the numbers say

1. **The planner works.** Gradient descent through the two-process filter finds the best achievable P(ready), matching
   an exhaustive search over constant temperatures to 3 decimal places, and improves on storing at 20 C by 0.08-0.10.
2. **A schedule adds nothing here, for a reason the model makes explicit.** Each process accumulates physiological time
   `sum_d k(T_d)`; a schedule can only do better than a constant temperature if colour and softening respond differently
   to temperature. The trained models learned the same response (dEa ≈ 0), because three constant temperatures give
   them no reason to differ. A dataset with changing temperatures would be needed to learn dEa and to test any plan.
3. With a cooling cost the planner trades readiness for energy (0.15-0.19 vs 0.19-0.24) as it should.

## What this changes

- For the paper: storage planning by gradient through an exact first-passage filter works and states its own
  limits; the useful output on this data is the best constant temperature per fruit, not a schedule.
