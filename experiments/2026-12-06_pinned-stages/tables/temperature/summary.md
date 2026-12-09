# Temperature from two photos

Mean over seeds. T error = |E[T] − true T| in °C; cold call = P(T < 15 °C) > 0.5 matches the truth. CRPS of days left after the second photo, forecast with the true T, the inferred T (posterior mixture) and a fixed 20 °C.

| Run | start | gap (d) | n | T error | cold call | true-T CRPS | inferred-T CRPS | 20 °C CRPS | inferred-T cov. | T̂ by true T |
|---|---|---|---|---|---|---|---|---|---|---|
| pin_bayes__E1 | 0 | 2 | 71 | 4.4 | 0.61 | 2.08 | 3.44 | 4.59 | 0.88 | 10→16.0, 18.7→16.0, 20→16.0 |
| pin_bayes__E1 | 0 | 4 | 70 | 4.4 | 0.60 | 2.08 | 3.44 | 4.59 | 0.88 | 10→16.0, 18.7→16.0, 20→16.0 |
| pin_bayes__E1 | 0 | 8 | 50 | 4.7 | 0.52 | 2.52 | 3.78 | 5.72 | 0.50 | 10→12.1, 18.7→12.1, 20→12.1 |
| pin_bayes__E1 | 2 | 2 | 70 | 4.4 | 0.60 | 2.38 | 3.97 | 4.70 | 0.37 | 10→16.0, 18.7→16.0, 20→16.0 |
| pin_bayes__E1 | 2 | 4 | 68 | 4.4 | 0.60 | 2.38 | 3.97 | 4.71 | 0.37 | 10→16.0, 18.7→16.0, 20→16.0 |
| pin_bayes__E1 | 2 | 8 | 25 | 2.1 | 1.00 | 2.62 | 2.75 | 8.79 | 1.00 | 10→12.1 |
