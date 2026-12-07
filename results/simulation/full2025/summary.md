# Simulation twin (SUMO)

## Calibration (video minutes 0-15)
Fitted driver and pedestrian settings: crossing_gap_m 4.0, impatience 0.5, tau 1.2, speed_factor 0.75, accel 2.6, decel 3.0, turn_accel 1.5, against_factor 1.5, ped_speed_scale 1.15

## Validation (minutes 15-30, not used for fitting; simulation = mean of 5 runs ± s.d.)

| measure | video | simulation |
|---|---|---|
| passes_N | 62.00 | 58.00 ± 7.78 |
| passes_S | 120.00 | 122.60 ± 11.59 |
| passes_W | 29.00 | 31.60 ± 2.97 |
| passes_E | 13.00 | 13.20 ± 2.59 |
| crossings | 365.00 | 347.40 ± 4.67 |
| against_pct | 13.97 | 8.70 ± 1.25 |
| speed_through_kmh | 23.30 | 19.92 ± 1.70 |
| speed_left_kmh | 12.60 | 10.08 ± 0.47 |
| speed_right_kmh | 10.60 | 10.96 ± 0.43 |
| crossing_speed_mps | 1.32 | 1.33 ± 0.01 |
| hard_braking_mps2 | -1.84 | -2.91 ± 0.03 |
| corner_waiting_mean | 3.26 | 4.52 ± 0.42 |
| nm_pedestrian-vehicle | 9.00 | 13.20 ± 4.92 |
| nm_cyclist-vehicle | 5.00 | 4.20 ± 2.59 |
| nm_vehicle-vehicle | 0.00 | 2.40 ± 0.55 |
| overlaps | 0.00 | 6.20 ± 2.28 |
| queue profile error (vehicles, RMSE) | 0 | 0.40 |

Video vehicle-vehicle near-misses after dark are not trusted (see Step 2), so the video's 0 in that row covers daylight only. Overlaps: simulated road users whose footprints overlap (a collision in reality; in SUMO pedestrians and vehicles do not block each other physically), counted apart from near-misses.

## What-if scenarios (30 min, mean of 10 runs; change against the baseline with its 95% interval, from run-by-run differences on the same random arrivals)

| scenario | ped+cyclist near-misses | vehicle delay (s) | pedestrian delay (s) |
|---|---|---|---|
| baseline | 31.1 ± 2.7 | 30.3 | 13.7 |
| no_head_start | 36.3 ± 2.8 (+17% ± 12) | 27.5 (-9% ± 4) | 13.3 (-2% ± 1) |
| longer_head_start | 32.7 ± 4.2 (+5% ± 15) | 34.8 (+15% ± 5) | 13.7 (+0% ± 2) |
| pedestrian_scramble | 25.9 ± 3.3 (-17% ± 6) | 30.4 (+0% ± 3) | 28.0 (+104% ± 5) |
| demand_plus_30 | 54.2 ± 3.3 (+74% ± 10) | 62.5 (+106% ± 20) | 14.0 (+2% ± 6) |