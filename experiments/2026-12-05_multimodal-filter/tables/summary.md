# Multimodal filter: mango results

Cut-day scores, mean ± sd over seeds (6 folds by fruit). Population Brier: lower is better. Firmness ρ: Spearman of the forecast's expected days left with measured firmness (positive = firmer fruit forecast to last longer). Within-day ρ: the same among fruit cut on the same day.

| Model | seeds | population Brier | firmness ρ | within-day ρ |
|---|---|---|---|---|
| known age + batch curve (reference) | 3 | 0.077 ± 0.000 | +0.93 ± +0.00 | -0.22 ± +0.00 |
| photo → age → batch curve | 3 | 0.182 ± 0.000 | +0.84 ± +0.00 | -0.10 ± +0.00 |
| photo + microwave → age → batch curve | 3 | 0.118 ± 0.000 | +0.82 ± +0.00 | -0.29 ± +0.00 |
| grid filter, photo only (train and test) | 3 | 0.083 ± 0.008 | +0.93 ± +0.00 | -0.05 ± +0.10 |
| grid filter, trained multimodal, tested photo only | 3 | 0.076 ± 0.005 | +0.93 ± +0.00 | -0.04 ± +0.20 |
| grid filter, multimodal (photo + microwave series) | 3 | 0.076 ± 0.005 | +0.93 ± +0.00 | -0.03 ± +0.20 |
| grid filter, multimodal, no firmness in training | 3 | 0.090 ± 0.011 | +0.92 ± +0.00 | -0.12 ± +0.10 |
| transformer, photo only (2026-11-06) | 3 | 0.199 ± 0.011 | +0.22 ± +0.15 | +0.08 ± +0.06 |
| transformer, SAMD-distilled photo student (2026-11-06) | 3 | 0.203 ± 0.011 | +0.07 ± +0.09 | -0.14 ± +0.18 |
| transformer, photo + microwave (2026-11-06) | 3 | 0.155 ± 0.011 | +0.67 ± +0.11 | -0.03 ± +0.15 |

## Paired fruit bootstrap (population Brier, A − B)

| A | B | Δ [95 % CI] |
|---|---|---|
| grid_filter_both_mm_photo_hist_temw0_firm | grid_filter_both_photo_only_hist_trmw0 | -0.007 [-0.014, -0.001] * |
| grid_filter_both_mm_full_hist_firm | age_clock | -0.001 [-0.008, +0.006] |
| grid_filter_both_mm_full_hist_firm | grid_filter_both_mm_no_firm_hist | -0.014 [-0.019, -0.010] * |
| grid_filter_both_mm_photo_hist_temw0_firm | transformer_samd | -0.127 [-0.158, -0.101] * |
| grid_filter_both_mm_full_hist_firm | transformer_both | -0.079 [-0.113, -0.049] * |
