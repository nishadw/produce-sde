# Mango: learned ripeness vs measured firmness: results

Plan: [plan.md](plan.md). Tables: [`tables/summary.md`](tables/summary.md) (final design),
[`tables/ridge.md`](tables/ridge.md) (model-free check), [`tables/summary_raw512.md`](tables/summary_raw512.md) and
[`tables/summary_train_fall_pca.md`](tables/summary_train_fall_pca.md) (the two abandoned designs),
[`tables/heldout_seed1.csv`](tables/heldout_seed1.csv) (per-fruit values). Run outputs: `outputs/2026-12-03_mango-firmness/`.

## Verdict against the success criteria

1. **Met.** Trained on Spring mangoes only, the grid filter's ripeness tracks the flesh firmness of the 24 Fall
   mangoes it never saw: Spearman ρ = **−0.81 ± 0.04** from the two photos (day 0 and cut day), −0.75 ± 0.03 from the
   cut-day photo alone (5 seeds). The criterion was |ρ| ≥ 0.7, negative.
2. **Age is still better, and same-day fruit cannot be ranked.** Days since the first photo gives ρ = −0.93. Among
   the 12 fruit cut on the same day, ρ = +0.33 ± 0.10 (series) and +0.10 ± 0.13 (photo): no signal. A ridge on the
   raw photo features cannot rank them either (−0.02 to −0.08).
3. Spring held-out fruit: ρ = −0.29 ± 0.13 (not counted; Spring's classes come from firmness, and each fold trains on
   40 fruit).

## Results (final design: train on Spring, score every Fall fruit)

| Fall fruit, held out | Spearman ρ (5 seeds) |
|---|---|
| firmness ~ ripeness, photo series (day 0 + cut day) | −0.81 ± 0.04 |
| firmness ~ ripeness, cut-day photo | −0.75 ± 0.03 |
| firmness ~ age (days since first photo) | −0.93 ± 0.00 |
| same cut day (12 fruit): firmness ~ ripeness (series) | +0.33 ± 0.10 |
| flesh a\* (redness) ~ ripeness | +0.69 ± 0.03 |
| Brix ~ ripeness | −0.51 ± 0.02 |

Ridge on the cut-day photo's ResNet features (no model, no dynamics): Fall leave-one-out ρ +0.75 to +0.84; Spring → Fall
+0.53 to +0.77; same-day −0.02 to −0.08. The photos carry a firmness signal that transfers across batches, and it is
the across-days signal, not a fruit-to-fruit one.

## How the design changed, and why

| Run | Design | Fall ρ (series) |
|---|---|---|
| 1 | Spring + Fall-as-unlabelled-series, raw 512-d photo features | +0.34 ± 0.16 |
| 2 | same, features reduced to 8 principal components | +0.56 ± 0.18 |
| 3 (final) | Spring only, 8 principal components, every Fall fruit scored | −0.81 ± 0.04 |

Runs 1 and 2 had the wrong sign. The cause is the training signal, not chance: an unlabelled Fall series is only
known to be unspoiled at its cut, and the likelihood rewards placing late photos at low ripeness, far from the
spoilage boundary. With no labels to anchor them, the Fall photos were mapped backwards. Unlabelled series with only
right-censoring are not safe training data for this model.

## What this changes

- The paper can say the hidden ripeness is physical: on a batch never seen in training it ranks fruit by flesh
  firmness (ρ −0.81) and redness (+0.69).
- It cannot say photos beat age for mangoes, or that they separate fruit of the same age; both match the 2026-11-06
  mango study.
- Fall 2026 has photos on day 0 and the cut day only (the Drive folders hold no others) and no spoiled fruit, so
  days-until-spoilage could not be tested on it.
