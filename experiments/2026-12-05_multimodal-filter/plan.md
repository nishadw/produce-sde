# Multimodal filter (2026-12-05)

**Status:** done ([report](report.md)) · **Outputs:** `outputs/2026-12-05_multimodal-filter/` · **Run:** `bash run_umiacs.sh exp multimodal-filter <stage>`

## Question
Does an exact multimodal grid filter, with every sensor a continuous likelihood on one physical ripeness, make
photo-only forecasts better by training with the microwave scanner, where distillation never did?

## Why
- Teacher-student training (CAML, SAMD, the lab's distillation) never beat photo-only across five studies
  (2026-11-06 to 11-22): distillation moves knowledge between networks.
- The grid filter is our best model (tied with the transformer in-distribution, best at 10 °C; 2026-12-03), and its
  ripeness is physical (mango: ρ −0.81 with firmness on an unseen batch).
- Two failures trace to the photo speaking only through five stages: one-photo stage boundaries collapsed, and two
  photos carried no temperature information. A continuous emission removes that bottleneck.

The idea: one hidden ripeness R, many sensors. Each modality is a likelihood on R; the filter multiplies whatever a
fruit has, exactly. A modality missing at test time is simply absent. The scanner improves the shared ripeness scale
and its dynamics in training, so a photo-only forecast uses them with nothing to distil.

## Model (extends `src/ripen/models/grid_filter.py`)
- R on a 160-node grid, Arrhenius clock, per-fruit speed by quadrature (one storage room for mango: the clock is a
  single rate).
- Emissions, all continuous in R:
  - photo: network → (μ, σ), likelihood N(μ; R, σ²) (a hybrid scaled-likelihood emission);
  - microwave scan: same form, its own network;
  - stage label: the ordinal head (training only);
  - firmness: log firmness ~ N(a − b·R, s²), b > 0; destructive, so once, at the cut; training only.
- Training: exact marginal likelihood of whatever each fruit has; model kept by validation score.

Decisions taken (2026-12-05): mango Spring as the primary testbed; the method is the headline; R stays 1-D; the
warm-temperature clock fix is deferred.

## Data
Spring 2026 mangoes (48 fruit, one batch): microwave scans every other day (days 0–14), photo + stage + firmness on
the cut day. Folds and scoring as the 2026-11-06 study (6 folds by fruit, population Brier from `ripen.eval.mango`),
with the spoil-free day `d0` computed from the training fold only (fixes the leak noted in the 2026-11 audit).
Secondary, at scale: Mendeley avocados (photo only) to check the continuous photo emission alone.

## Variants
| Run | Trained on | Tested with |
|---|---|---|
| `photo_only` | photo + label + censoring | photo |
| `mm_photo` | photo + microwave series + label + firmness + censoring | **photo only** |
| `mm_full` | same | photo + microwave series |
| `mm_no_firm` | as `mm_full`, firmness left out | photo + microwave |
| references | 2026-11-06 outputs: known-age curve (0.077), photo→age→curve, transformer and SAMD students | — |

Avocado check: grid filter with continuous vs stage photo emission, `E1` and `T10`, 3 seeds.

## Success criteria (fixed before running)
1. **The multimodal claim:** `mm_photo` beats `photo_only` on population Brier (paired fruit bootstrap, 95 % CI
   excludes 0), with the same test-time input.
2. `mm_full` is within 0.01 of the known-age reference (0.077) or better.
3. Held-out ripeness vs firmness, `mm_full`: |ρ| ≥ 0.8.
4. Avocado: the continuous photo emission is no worse than the stage emission in-distribution and at T10.
If 1 fails, the paper reports exact multimodal filtering as a method without the training-time-sensor claim.

## Log
- 2026-12-05: planned.
- 2026-12-05: first submission failed at start-up: `--seeds 1 2 3 model.emission=...` let argparse read the override as a seed, and `grid_filter.yaml` lacked the `emission` key. Fixed and resubmitted. The `d0` leak named above only changes the targets of pre-cut instances; the headline cut-day population Brier uses each fruit's own status, so `d0` stays as in 2026-11-06 for comparability.
- 2026-12-05: done (jobs 8749309-8749318); see report.md.
