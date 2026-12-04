# Mango: learned ripeness vs measured flesh

Spearman correlation on held-out fruit (6 folds by fruit), mean ± sd over seeds. Ripeness rises as the fruit ripens and firmness falls, so a model that tracks firmness has a strongly negative correlation. Firmness, Brix and colour were never used in training; Spring's classes are derived from firmness, Fall had no labels.

| Comparison | Spearman ρ | seeds |
|---|---|---|
| fall: firmness ~ ripeness (photo series) | +0.34 ± 0.16 | 5 |
| fall: firmness ~ ripeness (cut-day photo) | +0.12 ± 0.02 | 5 |
| fall: firmness ~ age (days since first photo) | -0.93 ± 0.00 | 5 |
| fall, same day: firmness ~ ripeness (series) | +0.22 ± 0.27 | 5 |
| fall, same day: firmness ~ ripeness (photo) | +0.23 ± 0.13 | 5 |
| fall: Brix ~ ripeness (series) | +0.15 ± 0.11 | 5 |
| fall: flesh a* ~ ripeness (series) | -0.22 ± 0.15 | 5 |
| spring: firmness ~ ripeness (photo) | -0.45 ± 0.09 | 5 |
| spring: firmness ~ age (cut day) | -0.94 ± 0.00 | 5 |
