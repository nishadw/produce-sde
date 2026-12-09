# Frailty clock (2026-11-30)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-11-30_frailty-clock/` · **Run:** `bash run_umiacs.sh exp frailty-clock main`

## Question
Does a per-fruit random clock, a Bayesian Arrhenius clock and CRPS model selection close the latent SDE's gap to the
transformer in-distribution and to the Wiener process at cold storage?

## Why (diagnosis from the 2026-10-28 study and the code)
1. **No per-fruit speed.** After the last photo the forecast is `S(kappa(T) h | r_now)`: two fruit at the same latent
   ripeness and temperature get the same future however fast each has ripened so far. The two models that beat the
   latent SDE both carry a per-fruit rate: the Wiener process explicitly (random drift), the transformer implicitly.
2. **No clock uncertainty.** The activation energy is a point estimate; holding out T10 leaves two training
   temperatures 1.3 °C apart (T20, ambient 18.7 °C), so Ea is barely identified, yet the forecast at 10 °C is sharp
   (80 % coverage 0.07 with the guided posterior).
3. **Selection on the ELBO**, not on the score reported; the ELBO carries a ~2-nat variational gap.

## Changes under test (code: commit 538c217)
| Variant | What changes | Config |
|---|---|---|
| `sde_base` | latent SDE, photos only at test (no stage input, no guided posterior: both read labels), early stopping on val loss | `model.use_stages=false model.event_mean=log_mean` |
| `sde_crps` | + early stopping / model kept by validation CRPS | `train.select_on=crps` |
| `sde_frailty` | + per-fruit random clock `kappa_i = kappa(T) e^rho_i`, `q(rho | history)`, learned prior `N(0, s^2)` | `model.frailty=true` |
| `sde_bayes` | + Bayesian Arrhenius clock: `log Ea ~ N(log 50 kJ/mol, 0.35^2)`, per-group offset `delta_g ~ N(0, 0.3^2)`, variational, sampled in forecasts | `model.clock=bayes_arrhenius` |
| `sde_full` | + transformer posterior encoder (d_model 32, 1 layer, as the tuned transformer) | `model.encoder=transformer` |
| `transformer` | baseline, tuned config from 2026-11-05 (d_model 32, 1 layer), no stage input | `model.d_model=32 model.layers=1` |
| `wiener` | classical accelerated-degradation baseline; reads the stage history (its only input) | `model=wiener` |

Literature: random-effects threshold regression (Lee & Whitmore 2006; Pennell, Whitmore & Lee 2010), Wiener
degradation with an Arrhenius time-scale transform (Whitmore & Schenkelberg 1997), mixed-effects neural ODEs
(Nazarovs et al. 2022), food kinetics (Van Boekel 2008), proper-scoring model selection (Rindt et al. 2022).
Closest neural prior art: DeepFHT (arXiv 2510.00733), which has no longitudinal updating and no learned dynamics.

## Setup
- Data: public Mendeley avocados (478 fruit), ResNet-18 features, daily photos.
- Splits: `E1` = the fixed random split (`configs/splits/avocado_random_seed0.json`); `T10`, `T20`, `Tamb` = train on
  the other two storage groups, test on this one (`+experiment=logo`).
- Seeds 1–5 (initialisation and batch order; the split is fixed, so the spread is training variance only).
- Every unspoiled prefix of every test fruit is scored.
- 7 variants × 4 splits × 5 seeds = 140 runs. Latent SDE on GPU, transformer and Wiener on CPU.

## Success criteria (fixed before running)
1. **In-distribution:** for at least one frailty variant (`sde_frailty`, `sde_bayes`, `sde_full`), the recalibrated
   CRPS difference to the transformer is not significantly positive (paired fruit bootstrap, 95 % CI lower end ≤ 0).
2. **Cold storage (T10):** the same variant has raw MAE ≤ 3.0 days with 80 % coverage ≥ 0.6 (the Wiener process
   scored 3.0 d / 0.74 on 2026-11-05).
3. If neither holds, the next study is exact grid-filter training of the progression coordinate (recommendation #3).

Ablation readout (not criteria): each step's paired difference to the one before (`sde_crps − sde_base`, ...).

## Log
- 2026-11-30: planned; code at 538c217.
- 2026-11-30: smoke job 8664511 (every variant, E1 + T10, 2 steps) completed; main submitted at 0565e32 (jobs 8665201-8665242).
- 2026-12-02: jobs sde-9/11/12/13/14/16 died on tron29 (segfaults at JAX start-up); rerun with --exclude=tron29 (8695133-8695140). All 140 runs complete. Verdict: neither criterion met; see report.md.
