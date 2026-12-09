# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | mmrt | gf_bayes | -0.004 [-0.027, +0.020] | +0.004 [-0.102, +0.113] | 65 |
| E1 | mmrt_nooff | arr_nooff | -0.007 [-0.018, +0.005] | -0.024 [-0.074, +0.031] | 65 |
| E1 | mmrt_nooff | gf_bayes | +0.157 [+0.072, +0.236] ✱ | +0.250 [+0.053, +0.444] ✱ | 65 |
| E1 | mmrt | transformer | +0.085 [-0.079, +0.300] | +0.077 [-0.123, +0.303] | 65 |
| E1 | mmrt_nooff | transformer | +0.246 [+0.104, +0.428] ✱ | +0.322 [+0.115, +0.543] ✱ | 65 |
| T10 | mmrt | gf_bayes | +0.687 [+0.607, +0.768] ✱ | +0.687 [+0.496, +0.879] ✱ | 155 |
| T10 | mmrt_nooff | arr_nooff | -0.696 [-0.765, -0.631] ✱ | -0.127 [-0.179, -0.076] ✱ | 155 |
| T10 | mmrt_nooff | gf_bayes | +3.525 [+3.251, +3.785] ✱ | +4.103 [+3.774, +4.402] ✱ | 155 |
| T10 | mmrt | transformer | -4.642 [-4.892, -4.370] ✱ | -4.637 [-4.963, -4.281] ✱ | 155 |
| T10 | mmrt_nooff | transformer | -1.804 [-1.890, -1.720] ✱ | -1.221 [-1.290, -1.154] ✱ | 155 |
| T20 | mmrt | gf_bayes | -1.018 [-1.052, -0.984] ✱ | -1.447 [-1.493, -1.402] ✱ | 127 |
| T20 | mmrt_nooff | arr_nooff | +0.079 [+0.074, +0.082] ✱ | +0.228 [+0.211, +0.241] ✱ | 127 |
| T20 | mmrt_nooff | gf_bayes | -3.686 [-3.856, -3.519] ✱ | -4.996 [-5.209, -4.786] ✱ | 127 |
| T20 | mmrt | transformer | +2.946 [+2.817, +3.077] ✱ | +4.241 [+4.059, +4.427] ✱ | 127 |
| T20 | mmrt_nooff | transformer | +0.278 [+0.239, +0.314] ✱ | +0.693 [+0.628, +0.752] ✱ | 127 |
| Tamb | mmrt | gf_bayes | -2.640 [-2.679, -2.598] ✱ | -3.180 [-3.217, -3.141] ✱ | 128 |
| Tamb | mmrt_nooff | arr_nooff | -0.098 [-0.103, -0.094] ✱ | -0.191 [-0.206, -0.176] ✱ | 128 |
| Tamb | mmrt_nooff | gf_bayes | -5.065 [-5.209, -4.917] ✱ | -6.537 [-6.713, -6.364] ✱ | 128 |
| Tamb | mmrt | transformer | +2.881 [+2.754, +3.008] ✱ | +4.175 [+4.017, +4.338] ✱ | 128 |
| Tamb | mmrt_nooff | transformer | +0.456 [+0.415, +0.497] ✱ | +0.817 [+0.756, +0.876] ✱ | 128 |
