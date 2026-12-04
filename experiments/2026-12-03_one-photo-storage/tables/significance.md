# Paired fruit bootstrap (A − B; negative favours A; ✱ = 95 % interval excludes 0)

Per instance CRPS and |median − truth| averaged over seeds; fruit resampled 5,000 times. Splits in ['E1'] use recalibrated forecasts.

| Split | A | B | Δ CRPS [95 % CI] | Δ MAE (d) [95 % CI] | fruit |
|---|---|---|---|---|---|
| E1 | grid_filter_fruit_fixed | transformer_fruit | +0.041 [-0.003, +0.083] | +0.086 [+0.014, +0.157] ✱ | 859 |
| E1 | grid_filter_fruit_full_fixed | transformer_fruit | +1.696 [+1.587, +1.805] ✱ | +2.613 [+2.418, +2.807] ✱ | 859 |
| E1 | grid_filter_fruit_full_fixed | grid_filter_fruit_fixed | +1.655 [+1.552, +1.756] ✱ | +2.527 [+2.342, +2.706] ✱ | 859 |
| E1 | transformer_fruit | transformer_fruit_blind | -0.781 [-0.871, -0.689] ✱ | -1.223 [-1.389, -1.060] ✱ | 859 |
| E1 | grid_filter_fruit_full | grid_filter_fruit | +0.023 [+0.014, +0.033] ✱ | +0.014 [-0.009, +0.038] | 859 |
| T10 | grid_filter_fruit_fixed | transformer_fruit | -0.422 [-0.439, -0.405] ✱ | -0.226 [-0.246, -0.205] ✱ | 3203 |
| T10 | grid_filter_fruit_full_fixed | transformer_fruit | -0.444 [-0.490, -0.396] ✱ | +0.465 [+0.407, +0.525] ✱ | 3203 |
| T10 | grid_filter_fruit_full_fixed | grid_filter_fruit_fixed | -0.022 [-0.068, +0.025] | +0.691 [+0.631, +0.753] ✱ | 3203 |
| T10 | transformer_fruit | transformer_fruit_blind | +0.046 [+0.044, +0.047] ✱ | +0.046 [+0.040, +0.052] ✱ | 3203 |
| T10 | grid_filter_fruit_full | grid_filter_fruit | -1.459 [-1.576, -1.345] ✱ | -1.004 [-1.145, -0.865] ✱ | 3203 |
| T20 | grid_filter_fruit_fixed | transformer_fruit | +0.247 [+0.214, +0.277] ✱ | +0.283 [+0.238, +0.327] ✱ | 1122 |
| T20 | grid_filter_fruit_full_fixed | transformer_fruit | +1.688 [+1.613, +1.764] ✱ | +2.119 [+1.990, +2.253] ✱ | 1122 |
| T20 | grid_filter_fruit_full_fixed | grid_filter_fruit_fixed | +1.441 [+1.353, +1.534] ✱ | +1.836 [+1.690, +1.985] ✱ | 1122 |
| T20 | transformer_fruit | transformer_fruit_blind | -2.140 [-2.275, -2.004] ✱ | -3.697 [-3.935, -3.453] ✱ | 1122 |
| T20 | grid_filter_fruit_full | grid_filter_fruit | +0.197 [+0.135, +0.259] ✱ | +0.166 [+0.053, +0.278] ✱ | 1122 |
| Tamb | grid_filter_fruit_fixed | transformer_fruit | +0.093 [+0.070, +0.117] ✱ | +0.134 [+0.095, +0.174] ✱ | 1049 |
| Tamb | grid_filter_fruit_full_fixed | transformer_fruit | +1.172 [+1.106, +1.242] ✱ | +1.645 [+1.524, +1.766] ✱ | 1049 |
| Tamb | grid_filter_fruit_full_fixed | grid_filter_fruit_fixed | +1.079 [+1.001, +1.160] ✱ | +1.510 [+1.372, +1.653] ✱ | 1049 |
| Tamb | transformer_fruit | transformer_fruit_blind | -2.583 [-2.731, -2.431] ✱ | -4.339 [-4.604, -4.065] ✱ | 1049 |
| Tamb | grid_filter_fruit_full | grid_filter_fruit | +0.942 [+0.900, +0.982] ✱ | +1.304 [+1.196, +1.409] ✱ | 1049 |
