# Temperature from two photos

Mean over seeds. T error = |E[T] − true T| in °C; cold call = P(T < 15 °C) > 0.5 matches the truth. CRPS of days left after the second photo, forecast with the true T, the inferred T (posterior mixture) and a fixed 20 °C.

| Run | start | gap (d) | n | T error | cold call | true-T CRPS | inferred-T CRPS | 20 °C CRPS | inferred-T cov. | T̂ by true T |
|---|---|---|---|---|---|---|---|---|---|---|
| gen8_frail__E1 | 0 | 2 | 71 | 4.3 | 0.57 | 1.90 | 3.30 | 4.11 | 0.85 | 10→12.6, 18.7→14.5, 20→14.4 |
| gen8_frail__E1 | 0 | 4 | 70 | 2.8 | 0.86 | 1.42 | 1.77 | 3.34 | 0.91 | 10→9.2, 18.7→18.8, 20→17.5 |
| gen8_frail__E1 | 0 | 8 | 50 | 4.2 | 0.68 | 1.68 | 2.18 | 3.55 | 0.73 | 10→7.7, 18.7→13.1, 20→13.8 |
| gen8_frail__E1 | 2 | 2 | 70 | 3.0 | 0.97 | 1.37 | 1.70 | 3.28 | 0.94 | 10→12.4, 18.7→21.8, 20→21.7 |
| gen8_frail__E1 | 2 | 4 | 68 | 2.5 | 0.91 | 1.36 | 1.54 | 2.98 | 0.93 | 10→10.1, 18.7→19.2, 20→20.1 |
| gen8_frail__E1 | 2 | 8 | 25 | 2.2 | 1.00 | 2.15 | 2.11 | 5.26 | 0.93 | 10→8.9 |
