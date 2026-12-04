# Mango: learned ripeness vs measured flesh

Spearman correlation on held-out fruit (6 folds by fruit), mean ± sd over seeds. Ripeness rises as the fruit ripens and firmness falls, so a model that tracks firmness has a strongly negative correlation. Firmness, Brix and colour were never used in training; Spring's classes are derived from firmness, Fall had no labels.

| Comparison | Spearman ρ | seeds |
|---|---|---|
| fall: firmness ~ ripeness (photo series) | -0.81 ± 0.04 | 5 |
| fall: firmness ~ ripeness (cut-day photo) | -0.75 ± 0.03 | 5 |
| fall: firmness ~ age (days since first photo) | -0.93 ± 0.00 | 5 |
| fall, same day: firmness ~ ripeness (series) | +0.33 ± 0.10 | 5 |
| fall, same day: firmness ~ ripeness (photo) | +0.10 ± 0.13 | 5 |
| fall: Brix ~ ripeness (series) | -0.51 ± 0.02 | 5 |
| fall: flesh a* ~ ripeness (series) | +0.69 ± 0.03 | 5 |
| spring: firmness ~ ripeness (photo) | -0.29 ± 0.13 | 5 |
| spring: firmness ~ age (cut day) | -0.94 ± 0.00 | 5 |
