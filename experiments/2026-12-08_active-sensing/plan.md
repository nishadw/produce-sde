# Active sensing (2026-12-08)

**Status:** planned · **Outputs:** `outputs/2026-12-08_active-sensing/` · **Run:** `bash run_umiacs.sh exp 2026-12-08_active-sensing <stage>` (after 2026-12-08_generative-emission)

## Question
Do photo days chosen by the model (lowest expected forecast variance over photos it simulates) give better day-8 forecasts than fixed schedules, and does the per-fruit speed make the choice non-trivial?

## Why
With a generative emission the filter can simulate the photos it has not seen and price a photo plan before taking
it (`ripen.sensing`). With one Markov state and no unknown speed a later photo always says more about the future, so
the best plan is "as late as possible"; an unknown per-fruit speed rewards spreading photos out. The question is
whether the model's choice beats simple schedules on real photos.

## Setup
- Trained `gen8_frail__E1` (and `gen8__E1`, no per-fruit speed, as the contrast) from the generative-emission study,
  seeds 1-3. Test fruit photographed daily on days 0-8 and unspoiled on day 8.
- Forecast on day 8 from 4 real photos: day 0, day 8 and two of days 1-7. Plans: even (3, 5), early (1, 2), late
  (6, 7), random, model (32 simulated photo sequences per candidate pair, from the day-0 belief), oracle (best pair
  after the fact). `scripts/run/active_sensing.py`.

## Success criteria (fixed before running)
1. Model plan CRPS < every fixed plan's (even, early, late, random), averaged over seeds.
2. Non-trivial: with per-fruit speed the model chooses something other than (6, 7) for >= 20 % of fruit.
Only meaningful if photos matter at all (generative-emission criterion 1); otherwise report and stop.

## Log
- 2026-12-08: planned. Code + tests: `ripen.sensing`, `tests/test_sensing.py`.
