# Active sensing: results

Plan: [plan.md](plan.md). Tables: [`tables/gen8_frail/`](tables/gen8_frail/), [`tables/gen8/`](tables/gen8/) (one JSON per
seed). Run outputs: `outputs/2026-12-08_active-sensing/` (cluster). Models: the fixed-filter `gen8_frail__E1` and
`gen8__E1` runs of the generative-emission study, seeds 1-3. 50 test fruit photographed daily on days 0-8 and unspoiled
on day 8 (48 uncensored). Forecast on day 8 from photos on day 0, day 8 and two of days 1-7.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Model plan CRPS below every fixed plan | **Not met.** With per-fruit speed: model 1.293 vs even 1.289 (tied); better than early (1.439), late (1.336) and random (1.316). |
| 2. Non-trivial choice with per-fruit speed (not (6, 7) for ≥ 20 % of fruit) | **Met.** (6, 7) for 29 % of fruit, spread-out pairs for 71 %; without per-fruit speed (6, 7) for 59 %. |

Precondition: photos matter only modestly in these models (same-age C 0.54; generative-emission criterion 1 not met),
which limits what any photo plan can gain.

## Results (CRPS in days at day 8, mean ± sd over 3 seeds)

| Plan | Generative + per-fruit speed | Generative, no speed |
|---|---|---|
| even (3, 5) | **1.289** ± 0.049 | **1.201** ± 0.111 |
| early (1, 2) | 1.439 ± 0.092 | 1.320 ± 0.095 |
| late (6, 7) | 1.336 ± 0.069 | 1.204 ± 0.134 |
| random | 1.316 ± 0.059 | 1.215 ± 0.107 |
| model (lowest simulated forecast variance) | 1.293 ± 0.030 | 1.214 ± 0.142 |
| oracle (best pair after the fact) | 1.147 ± 0.058 | 1.042 ± 0.103 |

## What the numbers say

1. **The mechanism is there.** With an unknown per-fruit speed the model spreads photos out to measure it (71 % of
   fruit); without one it mostly takes the latest days (59 % (6, 7)). This is the predicted trade-off between
   measuring speed and measuring the current state.
2. **The gain is not.** The model's plan ties evenly spaced photos and beats early, late and random by 0.02-0.15 days.
   The oracle shows 0.14 days to be had per fruit, which the model's simulated photos do not find: its variance
   criterion is a proxy for CRPS, and its simulated photos come from a photo model that explains photos only
   moderately.
3. Spacing matters more than choice: early photos are worst in both models (1.44, 1.32).

## What this changes

- For the paper: a working method (pricing photo plans by photos the filter simulates), a confirmed mechanism, and an
  honest null on accuracy. An app would do as well with evenly spaced photos.
