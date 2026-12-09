# Temperature from two photos

Mean over seeds. T error = |E[T] − true T| in °C; cold call = P(T < 15 °C) > 0.5 matches the truth. CRPS of days left after the second photo, forecast with the true T, the inferred T (posterior mixture) and a fixed 20 °C.

| Run | start | gap (d) | n | T error | cold call | true-T CRPS | inferred-T CRPS | 20 °C CRPS | inferred-T cov. | T̂ by true T |
|---|---|---|---|---|---|---|---|---|---|---|
| anchored__E1 | 0 | 2 | 71 | 4.0 | 0.70 | 2.56 | 3.33 | 4.95 | 0.82 | 10→15.0, 18.7→15.9, 20→16.0 |
| anchored__E1 | 0 | 4 | 70 | 2.2 | 0.90 | 2.53 | 2.38 | 4.89 | 0.89 | 10→11.5, 18.7→17.7, 20→16.6 |
| anchored__E1 | 0 | 8 | 50 | 4.3 | 0.55 | 2.88 | 2.43 | 5.85 | 0.94 | 10→8.4, 18.7→12.8, 20→12.4 |
| anchored__E1 | 2 | 2 | 70 | 3.0 | 0.72 | 2.35 | 2.57 | 4.54 | 0.93 | 10→15.3, 18.7→20.0, 20→19.2 |
| anchored__E1 | 2 | 4 | 68 | 2.2 | 0.96 | 2.32 | 1.97 | 4.48 | 0.97 | 10→13.0, 18.7→20.7, 20→20.7 |
| anchored__E1 | 2 | 8 | 25 | 1.0 | 1.00 | 3.96 | 2.43 | 9.71 | 0.97 | 10→9.2 |
