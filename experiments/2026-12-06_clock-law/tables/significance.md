# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | arr_nooff | gf_bayes | +0.169 [+0.091, +0.239] ✱ | +0.276 [+0.116, +0.435] ✱ | 65 |
| E1 | ratkowsky | gf_bayes | +0.014 [-0.014, +0.042] | +0.072 [-0.060, +0.207] | 65 |
| E1 | arr_nooff | transformer | +0.255 [+0.121, +0.439] ✱ | +0.341 [+0.129, +0.573] ✱ | 65 |
| E1 | ratkowsky | transformer | +0.100 [-0.055, +0.321] | +0.137 [-0.064, +0.389] | 65 |
| E1 | ratkowsky | wiener | -0.400 [-0.624, -0.119] ✱ | -0.512 [-0.832, -0.140] ✱ | 65 |
| E1 | ratkowsky | arr_nooff | -0.155 [-0.213, -0.089] ✱ | -0.204 [-0.436, +0.034] | 65 |
| T10 | arr_nooff | gf_bayes | +4.188 [+3.905, +4.462] ✱ | +4.295 [+3.952, +4.607] ✱ | 155 |
| T10 | ratkowsky | gf_bayes | +0.890 [+0.645, +1.128] ✱ | +1.361 [+1.044, +1.666] ✱ | 155 |
| T10 | arr_nooff | transformer | -1.128 [-1.181, -1.074] ✱ | -1.122 [-1.165, -1.078] ✱ | 155 |
| T10 | ratkowsky | transformer | -4.425 [-4.519, -4.312] ✱ | -4.056 [-4.159, -3.934] ✱ | 155 |
| T10 | ratkowsky | wiener | +0.736 [+0.601, +0.876] ✱ | +0.783 [+0.641, +0.921] ✱ | 155 |
| T10 | ratkowsky | arr_nooff | -3.297 [-3.388, -3.189] ✱ | -2.934 [-3.024, -2.825] ✱ | 155 |
| T20 | arr_nooff | gf_bayes | -3.015 [-3.147, -2.881] ✱ | -4.023 [-4.192, -3.856] ✱ | 127 |
| T20 | ratkowsky | gf_bayes | -2.977 [-3.114, -2.839] ✱ | -3.970 [-4.145, -3.797] ✱ | 127 |
| T20 | arr_nooff | transformer | +0.201 [+0.169, +0.232] ✱ | +0.509 [+0.458, +0.557] ✱ | 127 |
| T20 | ratkowsky | transformer | +0.239 [+0.203, +0.274] ✱ | +0.562 [+0.507, +0.613] ✱ | 127 |
| T20 | ratkowsky | wiener | +0.002 [-0.047, +0.053] | +0.186 [+0.096, +0.272] ✱ | 127 |
| T20 | ratkowsky | arr_nooff | +0.038 [+0.031, +0.044] ✱ | +0.053 [+0.043, +0.061] ✱ | 127 |
| Tamb | arr_nooff | gf_bayes | -4.295 [-4.385, -4.210] ✱ | -5.543 [-5.638, -5.452] ✱ | 128 |
| Tamb | ratkowsky | gf_bayes | -4.566 [-4.659, -4.478] ✱ | -6.036 [-6.130, -5.946] ✱ | 128 |
| Tamb | arr_nooff | transformer | +0.380 [+0.333, +0.426] ✱ | +0.873 [+0.807, +0.934] ✱ | 128 |
| Tamb | ratkowsky | transformer | +0.109 [+0.065, +0.152] ✱ | +0.380 [+0.315, +0.441] ✱ | 128 |
| Tamb | ratkowsky | wiener | -0.113 [-0.212, -0.011] ✱ | -0.050 [-0.197, +0.099] | 128 |
| Tamb | ratkowsky | arr_nooff | -0.271 [-0.276, -0.266] ✱ | -0.493 [-0.497, -0.489] ✱ | 128 |
