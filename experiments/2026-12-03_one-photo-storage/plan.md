# One photo + storage (2026-12-03)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-03_one-photo-storage/` · **Run:** `bash run_umiacs.sh exp one-photo-storage main`

Experiment 2 of 4: the app setting. A phone photo of one avocado plus the answer to "fridge or counter?".

## Question
From one photo plus the storage temperature, does a physics-clock model forecast days left as well as the transformer,
and better at a temperature never seen in training?

## Why
The 2026-11-22 one-photo study gave every model a photo and nothing else: the transformer won (log score 1.80–1.88 vs
the latent SDE's 2.20–2.27), but no model knew the storage. A fridge (~4 °C) is colder than any training
temperature; at an unseen cold temperature the transformer was 7.9 days off (2026-11-30) while the clock models held.

## Setup
- Data: Mendeley avocados; every unspoiled photo is its own example (`one_photo(..., keep_storage=True)`): one photo at
  t = 0, its fruit's storage temperature, no date, no stage label at test. Fruit-only ResNet-18 features.
- Splits: `E1` (fixed random split by fruit) and held-out `T10`, `T20`, `Tamb` (by storage group; T10 stands in for a
  fridge). Seeds 1–3.
- Models (`scripts/run/one_photo.py --keep-storage --skip-lab`):

| Run | Model |
|---|---|
| `transformer_fruit__<split>` | transformer, temperature as input (no group embedding) |
| `transformer_fruit_blind__<split>` | transformer without storage (the 2026-11-22 setting) |
| `grid_filter_fruit__<split>` | grid filter: photo → ripeness, Arrhenius clock, survival table |
| `grid_filter_fruit_full__<split>` | + Bayesian clock + per-fruit speed (quadrature) |

## Success criteria (fixed before running)
1. In-distribution (`E1`): the best grid filter is within 0.10 log score of the storage-aware transformer.
2. Held-out `T10`: the best grid filter has lower CRPS than the storage-aware transformer (paired bootstrap), with
   80 % coverage ≥ 0.7.
3. Storage helps: the storage-aware transformer beats the blind one on `E1` (if not, the app question is moot for
   in-range temperatures).

## Log
- 2026-12-03: planned.
- 2026-12-04: grid filters moved to CPU (RIPEN_OP_CPU=1). Five CPU jobs died with "LLVM compilation error: Cannot allocate memory": `predict_all` jitted a fresh lambda per call and CRPS selection calls it every epoch (bug 11 of 2026-10 again). Fixed with one module-level jitted function (test: `test_predict_all_compiles_once`); the failed combinations reran.
- 2026-12-04: the one-photo grid filters ignored the photo (C-index 0.50–0.66). `inspect_one_photo_gf.py`: the four stage thresholds collapsed onto one point (3.24–3.31) with the link scale at its floor, so the photo only said "stage 1 or not" and the ripeness posterior was the same for every photo (sd 0.0002 across photos). One photo per fruit does not identify the stage spacing. Rerun with thresholds fixed in stage units (`_fixed` runs); the free-threshold runs stay in the tables.
- 2026-12-04: done; see report.md.
- 2026-12-06: **bug fixed** (`GridFilter._forecast_one_clock`, `log_evidence`): both conditioned on surviving to day 10^6 instead of "unspoiled at the last photo", adding log 1e-20 ≈ −46 to every per-fruit-speed node. The speed posterior in forecasts was pushed to the slowest node, and the photo evidence for temperature was swamped (every fruit got the same inferred temperature). Models with per-fruit speed (`gf_full`, one-photo `_full`) and every temperature inference were rerun; models without it have one node and were unaffected.
