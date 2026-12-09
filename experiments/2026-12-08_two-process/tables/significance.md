# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | tp8 | gen8_frail | -0.126 [-0.207, -0.042] ✱ | -0.192 [-0.311, -0.064] ✱ | 65 |
| E1 | tp8 | gf_bayes | +0.440 [+0.180, +0.645] ✱ | +0.666 [+0.342, +0.941] ✱ | 65 |
| E1 | tp8 | transformer | +0.529 [+0.400, +0.656] ✱ | +0.739 [+0.532, +0.941] ✱ | 65 |
| T10 | tp8 | gen8_frail | -0.135 [-0.195, -0.076] ✱ | -0.122 [-0.192, -0.055] ✱ | 155 |
| T10 | tp8 | gf_bayes | +0.425 [+0.265, +0.578] ✱ | +1.062 [+0.814, +1.294] ✱ | 155 |
| T10 | tp8 | transformer | -4.904 [-5.037, -4.760] ✱ | -4.262 [-4.405, -4.112] ✱ | 155 |
| T20 | tp8 | gen8_frail | +0.019 [-0.014, +0.049] | +0.047 [-0.016, +0.109] | 127 |
| T20 | tp8 | gf_bayes | -3.616 [-3.750, -3.487] ✱ | -5.202 [-5.384, -5.033] ✱ | 127 |
| T20 | tp8 | transformer | +0.347 [+0.300, +0.396] ✱ | +0.486 [+0.411, +0.567] ✱ | 127 |
| Tamb | tp8 | gen8_frail | -0.113 [-0.153, -0.070] ✱ | -0.162 [-0.237, -0.085] ✱ | 128 |
| Tamb | tp8 | gf_bayes | -5.164 [-5.347, -4.984] ✱ | -6.840 [-7.043, -6.641] ✱ | 128 |
| Tamb | tp8 | transformer | +0.357 [+0.290, +0.423] ✱ | +0.514 [+0.416, +0.614] ✱ | 128 |
