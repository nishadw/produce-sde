# Multimodal filter: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md). Run outputs:
`outputs/2026-12-05_multimodal-filter/` (cluster). Spring mangoes, 6 folds by fruit, seeds 1–3, scored as 2026-11-06
(cut-day population Brier, lower is better). Every grid-filter run sees the scan history at its study days, so it
knows the fruit's age, like the known-age reference.

## Verdict against the success criteria

| Criterion | Result |
|---|---|
| 1. Trained multimodal, tested photo-only, beats trained photo-only | **Met, small.** 0.076 vs 0.083, Δ −0.007 [−0.014, −0.001] ✱. The first training-time-sensor gain in any study (distillation never got one). |
| 2. Full model within 0.01 of the known-age reference (0.077) | **Met.** 0.076, Δ −0.001 [−0.008, +0.006]: tied with the age oracle. |
| 3. Firmness rank |ρ| ≥ 0.8 | **Met but uninformative.** +0.93 for every grid filter, exactly the age reference's +0.93; within one cut day ≈ 0. |
| 4. Avocado: continuous photo emission no worse than the stage emission | **Half.** In-distribution raw CRPS 0.84–0.85 vs 0.86 (no worse); at 10 °C 3.5–3.8 (coverage 0.54–0.64) vs 2.05 (0.98): clearly worse. |

## Results (mango)

| Model | Population Brier | Firmness ρ | Within-day ρ |
|---|---|---|---|
| known age + batch curve (reference) | 0.077 | +0.93 | −0.22 |
| grid filter, photo only (train and test) | 0.083 ± 0.008 | +0.93 | −0.05 |
| grid filter, trained photo + microwave + firmness, **tested photo only** | **0.076** ± 0.005 | +0.93 | −0.04 |
| grid filter, photo + microwave + firmness (microwave at test too) | 0.076 ± 0.005 | +0.93 | −0.03 |
| grid filter, photo + microwave, no firmness in training | 0.090 ± 0.011 | +0.92 | −0.12 |
| transformer, photo + microwave (2026-11-06, no age) | 0.155 | +0.67 | −0.03 |
| transformer, SAMD photo student (2026-11-06, no age) | 0.203 | +0.07 | −0.14 |

## What the numbers say

1. **The gain comes from firmness in training, not from the microwave.** Without firmness the multimodal model is
   *worse* than photo only (0.090 vs 0.083); with it, better (0.076; firmness vs none −0.014 ✱). At test time the
   microwave adds nothing (0.076 with or without it). A variant trained on photo + firmness alone was not run, so the
   microwave's own training contribution is not isolated.
2. **It reaches the age oracle, not past it.** With known study days, the best any model does here is match the
   known-age curve; all grid filters rank fruit by firmness exactly as age does (+0.93), and none ranks same-day fruit.
3. **The 2026-11-06 transformers are not a fair comparison.** They saw single snapshots without age; the grid filters
   see the study day. The fair bar is the age reference, which the multimodal filter ties.
4. **Avocado: continuous photo emission helps in-distribution, hurts at 10 °C.** It reads ripeness more finely from a
   photo but extrapolates worse to a colder temperature; the stage emission stays the choice for cold storage.

## What this changes

- The paper can claim a training-time sensor gain where distillation found none, but it must name the sensor
  correctly: a destructive physical measurement (firmness) used only in training, through the shared ripeness.
- Next runs, if pursued: photo + firmness training without the microwave (isolates the microwave), and the same design
  on a batch where age is unknown at test (the setting where photos must carry the information).
