# Rate features (2026-12-06)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-06_rate-features/` · **Run:** `bash run_umiacs.sh exp rate-features main`

## Question
Do photo features trained to see ripening rate (pair-trained encoder) or calibrated colour beat ResNet features,
especially at ranking same-age fruit and inferring temperature?

## Why
ResNet-18 features of the photo tell the model a fruit's ripeness stage, not how fast it moves. Three results follow from
that: two photos carried no temperature information (2026-12-03), same-age fruit cannot be ranked (mango and avocado:
same-age C-index 0.61–0.62 for the transformer, latent SDE and Wiener alike), and one-photo stage cuts collapsed.

## Features (all fed to the grid filter with the `gf_bayes` settings of 2026-12-03)
| Run | Photo features |
|---|---|
| `gf_bayes` (linked) | ResNet-18, full photo (512) |
| `gf_fruit` | ResNet-18, fruit only (background removed) |
| `gf_colour` | 12 calibrated colour statistics of the fruit pixels |
| `gf_pair` | 16-d embedding of a pair-trained encoder (`scripts/run/pair_encoder.py`): trained on pairs of photos of the same training fruit to predict the days between them, in physiological days (prior Arrhenius clock); no labels; one encoder per split, trained on that split's training fruit only |

Splits `E1` and held-out `T10`; seeds 1–3. Metrics: CRPS and coverage; same-age C-index
(`scripts/analysis/same_age_cindex.py`: concordance only among fruit with the same storage and days since first photo);
temperature inference (`scripts/run/infer_temperature.py`) on the `E1` models.

## Success criteria (fixed before running)
1. One feature set raises the same-age C-index significantly above ResNet's (seed spread does not overlap), in-distribution.
2. The same set reaches a cold-vs-warm call ≥ 75 % at a 4-day gap (ResNet: 60 %).
3. Its in-distribution CRPS is no worse than ResNet's (paired bootstrap).

## Log
- 2026-12-06: planned.
- 2026-12-06: **bug fixed** (`GridFilter._forecast_one_clock`, `log_evidence`): both conditioned on surviving to day 10^6 instead of "unspoiled at the last photo", adding log 1e-20 ≈ −46 to every per-fruit-speed node. The speed posterior in forecasts was pushed to the slowest node, and the photo evidence for temperature was swamped (every fruit got the same inferred temperature). Models with per-fruit speed (`gf_full`, one-photo `_full`) and every temperature inference were rerun; models without it have one node and were unaffected.
- 2026-12-06: done; see report.md.
