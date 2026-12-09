# MMRT clock (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_mmrt-clock/` · **Run:** `bash run_umiacs.sh exp 2026-12-08_mmrt-clock <stage>`

## Question
Does a curved temperature law (macromolecular rate theory: Eyring plus an activation heat capacity) fix the Bayesian clock's cold/warm trade-off at held-out storage temperatures?

## Why
[Clock law](../2026-12-06_clock-law/report.md): a straight Arrhenius line with per-group offsets covers 10 C (CRPS 2.05)
but breaks the warm held-out groups (3.8, 5.4); without offsets warm is fine (0.74) but cold is lost (6.2). Enzyme
kinetics knows that Arrhenius plots curve: with an activation heat capacity `dCp` (MMRT, Hobbs et al. 2013),
`ln k = ln k_ref + ln(T/T0) - Ea/R (1/T - 1/T0) + dCp/R (ln(T/T0) + T0/T - 1)`. A posterior over one physically
meaningful curvature parameter may give cold storage its uncertainty without group offsets that drift. With two training
temperatures the data cannot pin `dCp` down, so its prior (`N(0, 4000^2)` J/mol/K) does most of the work; the test is
whether that is enough.

## Setup
- Data and splits: public avocado, E1 and held-out T10 / T20 / Tamb.
- Models: grid filter exactly as `gf_bayes` (12-03 settings, stage emission) with `model.clock=bayes_mmrt`:
  - `mmrt`: with group offsets (`group_sd` 0.3, as `gf_bayes`).
  - `mmrt_nooff`: offsets switched off (`group_sd` 1e-4, as `arr_nooff`).
- Baselines (linked): `gf_bayes`, transformer, Wiener (12-03); `arr_nooff`, `ratkowsky` (12-06 clock law).
- Seeds 1-3.

## Success criteria (fixed before running)
1. One clock good everywhere held out: T10 CRPS <= 2.5 with 80 % coverage >= 0.8 AND T20, Tamb CRPS <= 1.2.
2. In distribution not worse than `gf_bayes` + 0.05 (recalibrated CRPS <= 0.88).
Partial credit: `mmrt_nooff` beats `arr_nooff` at T10 without losing T20 / Tamb.

## Log
- 2026-12-09: the first seeds started on the filter before commit 6a28e0e; later seeds load the fixed filter (hidden
  visits divide by 1, collapse floor Z_MIN = 1e-15). The stage-emission likelihood is identical except for visible
  normalisers in (1e-20, 1e-15], so results across seeds are comparable.
- 2026-12-08: planned. Code + tests: `ripen.models.clock.BayesMMRTClock` (`tests/test_clock_bayes.py::test_mmrt_clock`).
