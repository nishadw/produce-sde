# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | pin_bayes | gf_bayes | +0.089 [+0.030, +0.141] ✱ | +0.149 [+0.078, +0.225] ✱ | 65 |
| E1 | pin_ratkowsky | gf_bayes | — | — | — |
| E1 | pin_bayes | transformer | +0.177 [+0.030, +0.364] ✱ | +0.222 [+0.031, +0.451] ✱ | 65 |
| E1 | pin_ratkowsky | transformer | — | — | — |
| E1 | pin_bayes | wiener | -0.326 [-0.525, -0.079] ✱ | -0.426 [-0.722, -0.083] ✱ | 65 |
| T10 | pin_bayes | gf_bayes | +1.431 [+1.209, +1.646] ✱ | +2.356 [+2.046, +2.641] ✱ | 155 |
| T10 | pin_ratkowsky | gf_bayes | +0.342 [+0.163, +0.523] ✱ | +0.574 [+0.336, +0.812] ✱ | 155 |
| T10 | pin_bayes | transformer | -3.898 [-3.985, -3.805] ✱ | -2.968 [-3.072, -2.863] ✱ | 155 |
| T10 | pin_ratkowsky | transformer | -4.987 [-5.096, -4.859] ✱ | -4.750 [-4.861, -4.615] ✱ | 155 |
| T10 | pin_bayes | wiener | +1.240 [+1.122, +1.355] ✱ | +1.829 [+1.691, +1.966] ✱ | 155 |
| T20 | pin_bayes | gf_bayes | -2.600 [-2.665, -2.540] ✱ | -3.549 [-3.608, -3.492] ✱ | 127 |
| T20 | pin_ratkowsky | gf_bayes | -4.118 [-4.264, -3.972] ✱ | -5.552 [-5.756, -5.352] ✱ | 127 |
| T20 | pin_bayes | transformer | +1.363 [+1.260, +1.468] ✱ | +2.140 [+1.973, +2.308] ✱ | 127 |
| T20 | pin_ratkowsky | transformer | -0.154 [-0.181, -0.127] ✱ | +0.137 [+0.093, +0.180] ✱ | 127 |
| T20 | pin_bayes | wiener | +1.136 [+1.020, +1.252] ✱ | +1.730 [+1.544, +1.918] ✱ | 127 |
| Tamb | pin_bayes | gf_bayes | -2.257 [-2.295, -2.218] ✱ | -2.740 [-2.780, -2.697] ✱ | 128 |
| Tamb | pin_ratkowsky | gf_bayes | -5.577 [-5.737, -5.417] ✱ | -7.331 [-7.504, -7.159] ✱ | 128 |
| Tamb | pin_bayes | transformer | +3.263 [+3.133, +3.395] ✱ | +4.615 [+4.455, +4.779] ✱ | 128 |
| Tamb | pin_ratkowsky | transformer | -0.056 [-0.084, -0.030] ✱ | +0.023 [-0.035, +0.078] | 128 |
| Tamb | pin_bayes | wiener | +2.923 [+2.750, +3.097] ✱ | +4.053 [+3.834, +4.271] ✱ | 128 |
