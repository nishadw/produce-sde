# Multimodal filter: mango results

Cut-day scores, mean ± sd over seeds (6 folds by fruit). Population Brier: lower is better. Firmness ρ: Spearman of the forecast's expected days left with measured firmness (positive = firmer fruit forecast to last longer). Within-day ρ: the same among fruit cut on the same day.

| Model | seeds | population Brier | firmness ρ | within-day ρ |
|---|---|---|---|---|
| known age + batch curve (reference; knows age) | 3 | 0.077 ± 0.000 | +0.93 ± +0.00 | -0.22 ± +0.00 |
| photo → age → batch curve (reference; age hidden) | 3 | 0.182 ± 0.000 | +0.84 ± +0.00 | -0.10 ± +0.00 |
| with age: photo only | 3 | 0.083 ± 0.008 | +0.93 ± +0.00 | -0.05 ± +0.10 |
| with age: trained photo + firmness, tested photo | 3 | 0.070 ± 0.007 | +0.93 ± +0.00 | -0.04 ± +0.15 |
| with age: trained photo + microwave + firmness, tested photo | 3 | 0.076 ± 0.005 | +0.93 ± +0.00 | -0.04 ± +0.20 |
| age hidden: photo only | 3 | 0.202 ± 0.003 | +0.16 ± +0.04 | -0.27 ± +0.03 |
| age hidden: trained photo + firmness, tested photo | 3 | 0.201 ± 0.002 | +0.20 ± +0.05 | -0.22 ± +0.14 |
| age hidden: trained photo + microwave + firmness, tested photo | 3 | 0.201 ± 0.003 | +0.20 ± +0.05 | -0.27 ± +0.13 |
| age hidden: transformer, photo only (2026-11-06) | 3 | 0.199 ± 0.011 | +0.22 ± +0.15 | +0.08 ± +0.06 |
| age hidden: transformer, SAMD student (2026-11-06) | 3 | 0.203 ± 0.011 | +0.07 ± +0.09 | -0.14 ± +0.18 |

## Paired fruit bootstrap (population Brier, A − B)

| A | B | Δ [95 % CI] |
|---|---|---|
| grid_filter_both_photo_firm_hist_trmw0_firm | grid_filter_both_photo_only_hist_trmw0 | -0.012 [-0.019, -0.007] * |
| grid_filter_both_mm_photo_hist_temw0_firm | grid_filter_both_photo_firm_hist_trmw0_firm | +0.005 [+0.003, +0.008] * |
| grid_filter_both_photo_firm_trmw0_firm | grid_filter_both_photo_only_trmw0 | -0.001 [-0.005, +0.004] |
| grid_filter_both_mm_photo_temw0_firm | grid_filter_both_photo_only_trmw0 | -0.001 [-0.005, +0.004] |
| grid_filter_both_mm_photo_temw0_firm | rgb_clock | +0.019 [-0.016, +0.064] |
| grid_filter_both_mm_photo_temw0_firm | transformer_samd | -0.002 [-0.022, +0.022] |
