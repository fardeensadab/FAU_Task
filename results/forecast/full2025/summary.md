# Predictive twin: forecasts

## The intersection's state, 10 to 60 s ahead
Error is the mean absolute error; skill is 1 - error / error of persistence ("same as now"), so 0.30 means 30% less error than assuming nothing changes. The twin forecast = the signal-cycle profile scaled by how busy the last 5 minutes were, blended with the current value.

Main split (train 0-20 min, test 20-30 min):

| what | horizon | persistence | cycle profile | twin forecast | gradient boosting | twin skill |
|---|---|---|---|---|---|---|
| arrivals | 10 s | 0.77 | 0.43 | 0.44 | 0.48 | 0.42 |
| arrivals | 30 s | 1.81 | 0.86 | 0.92 | 1.00 | 0.49 |
| arrivals | 60 s | 2.59 | 1.39 | 1.56 | 1.93 | 0.40 |
| crossings | 10 s | 2.67 | 1.96 | 2.05 | 2.45 | 0.23 |
| crossings | 30 s | 5.72 | 4.09 | 4.15 | 6.21 | 0.27 |
| crossings | 60 s | 9.48 | 6.81 | 6.19 | 9.49 | 0.35 |
| queue | 10 s | 0.23 | 0.58 | 0.23 | 0.31 | 0.00 |
| queue | 30 s | 0.61 | 0.58 | 0.45 | 0.44 | 0.26 |
| queue | 60 s | 0.68 | 0.58 | 0.46 | 0.44 | 0.32 |
| waiting | 10 s | 0.68 | 0.79 | 0.71 | 0.77 | -0.03 |
| waiting | 30 s | 0.95 | 0.79 | 0.78 | 0.84 | 0.18 |
| waiting | 60 s | 1.01 | 0.78 | 0.78 | 0.80 | 0.23 |

Average skill over the three lighting periods (each one predicted by a model trained on the other two):

| what | horizon | cycle profile | twin forecast | gradient boosting |
|---|---|---|---|---|
| arrivals | 10 s | 0.43 | 0.40 | 0.33 |
| arrivals | 30 s | 0.49 | 0.45 | 0.39 |
| arrivals | 60 s | 0.43 | 0.35 | 0.27 |
| crossings | 10 s | 0.10 | 0.21 | 0.09 |
| crossings | 30 s | -0.06 | 0.16 | -0.12 |
| crossings | 60 s | -0.16 | 0.17 | -0.07 |
| queue | 10 s | -1.21 | 0.00 | -0.33 |
| queue | 30 s | 0.13 | 0.27 | 0.27 |
| queue | 60 s | 0.23 | 0.32 | 0.32 |
| waiting | 10 s | -0.11 | -0.00 | -0.14 |
| waiting | 30 s | 0.19 | 0.19 | 0.08 |
| waiting | 60 s | 0.23 | 0.22 | 0.09 |

## Ghost futures: every road user's position 1 to 5 s ahead (test minutes only)
Signal-aware settings fitted on minutes 0-20: reaction 3.5 s, start-up acceleration 0.5 m/s^2 (effective: many queued vehicles turn and wait for people crossing), 1.6 s per car in the queue, a vehicle still standing 5.0 s into its green is treated as blocked.

| who | horizon | constant velocity (m) | signal-aware (m) |
|---|---|---|---|
| all moving vehicles | 1 s | 0.50 | 0.49 |
| all moving vehicles | 2 s | 1.07 | 1.03 |
| all moving vehicles | 3 s | 1.74 | 1.66 |
| all moving vehicles | 4 s | 2.34 | 2.22 |
| all moving vehicles | 5 s | 2.85 | 2.66 |
| cyclists | 1 s | 0.66 |  |
| cyclists | 2 s | 1.43 |  |
| cyclists | 3 s | 2.37 |  |
| cyclists | 4 s | 3.50 |  |
| cyclists | 5 s | 4.65 |  |
| pedestrians | 1 s | 0.29 |  |
| pedestrians | 2 s | 0.55 |  |
| pedestrians | 3 s | 0.86 |  |
| pedestrians | 4 s | 1.20 |  |
| pedestrians | 5 s | 1.58 |  |
| vehicles approaching a stop line | 1 s | 0.21 | 0.18 |
| vehicles approaching a stop line | 2 s | 0.48 | 0.42 |
| vehicles approaching a stop line | 3 s | 0.85 | 0.75 |
| vehicles approaching a stop line | 4 s | 1.30 | 1.15 |
| vehicles approaching a stop line | 5 s | 1.77 | 1.54 |