# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | anchored | gf_bayes | -0.046 [-0.100, +0.006] | -0.124 [-0.242, -0.006] ✱ | 65 |
| E1 | anchored | transformer | +0.043 [-0.095, +0.229] | -0.051 [-0.225, +0.150] | 65 |
| T10 | anchored | gf_bayes | +2.013 [+1.776, +2.244] ✱ | +3.157 [+2.831, +3.454] ✱ | 155 |
| T10 | anchored | transformer | -3.316 [-3.408, -3.222] ✱ | -2.167 [-2.274, -2.058] ✱ | 155 |
