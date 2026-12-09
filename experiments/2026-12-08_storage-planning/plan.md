# Storage planning (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_storage-planning/` · **Run:** `bash run_umiacs.sh exp 2026-12-08_storage-planning <stage>` (after 2026-12-08_two-process)

## Question
Given a fruit's photos, can gradient-based planning through the two-process filter find a storage-temperature schedule that beats the best constant temperature at making the fruit ready (and unspoiled) on delivery day?

## What the model can say (derived before running; `tests/test_control.py`)
Each ripening process only accumulates physiological time `sum_d k(T_d)`, so the order of days never matters, and
with one process (or `dEa = 0`) only the total matters: every schedule is equivalent to some constant temperature. A
schedule can beat the best constant temperature only through `dEa != 0` (colour and softening responding differently
to temperature). The avocado data have three constant temperatures, so no plan can be validated against outcomes;
this study measures what the trained model believes, not an intervention.

## Setup
- Trained `tp8__E1` and `tp8__T10` runs (two-process study), seeds 1-3; 40 test fruit each, after their first 3
  photos; deliver in 7 days; ready = colour above (median filtered colour + 1); cooling cost 0.02 per degree-day below
  20 C. `scripts/run/plan_storage.py`.
- Compare: 20 C throughout, best constant temperature (4-25 C grid), optimised schedule.
- Design correction (2026-12-09): criterion 1 compares raw P(ready), so a zero-cost run (`--cool-cost 0`, stage
  `cost0`, `tables/cost0/`) is the matching comparison; the 0.02-cost run (stage `main`) is also reported.

## Success criteria (fixed before running)
1. The planner finds the optimum: plan >= best constant - 0.005 in P(ready) on average.
2. A schedule matters: plan > best constant + 0.02 on average (requires learned |dEa| well away from 0).
Report the learned dEa in every case.

## Log
- 2026-12-08: planned. Code + tests: `ripen.control`, `tests/test_control.py`.
- 2026-12-09: design correction. The `main` run optimised P(ready) minus a cooling cost, but criterion 1 compares raw
  P(ready) with the best constant temperature; added `--cool-cost` to `plan_storage.py` and a `cost0` stage. Both runs
  are reported; criterion 1 is judged on `cost0`.
