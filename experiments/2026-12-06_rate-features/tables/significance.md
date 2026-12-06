# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | gf_pair | gf_bayes | +0.000 [-0.021, +0.021] | -0.026 [-0.164, +0.109] | 65 |
| E1 | gf_colour | gf_bayes | +0.003 [-0.018, +0.024] | -0.000 [-0.085, +0.086] | 65 |
| E1 | gf_fruit | gf_bayes | -0.004 [-0.022, +0.014] | -0.003 [-0.089, +0.083] | 65 |
| E1 | gf_pair | gf_colour | -0.002 [-0.016, +0.010] | -0.026 [-0.107, +0.055] | 65 |
| T10 | gf_pair | gf_bayes | +1.055 [+0.853, +1.253] ✱ | +1.961 [+1.663, +2.237] ✱ | 155 |
| T10 | gf_colour | gf_bayes | +1.408 [+1.190, +1.620] ✱ | +2.344 [+2.028, +2.639] ✱ | 155 |
| T10 | gf_fruit | gf_bayes | +0.073 [+0.043, +0.105] ✱ | -0.005 [-0.082, +0.079] | 155 |
| T10 | gf_pair | gf_colour | -0.353 [-0.415, -0.292] ✱ | -0.382 [-0.447, -0.318] ✱ | 155 |
