# Yielding at crosswalks

One pass = one moving vehicle driving into one crosswalk. Only passes with at least 5 m of approach in view are used. 'Pedestrian in path' = a pedestrian on that crosswalk within 6 m of the point where the vehicle enters it, while the vehicle was in its last 10 m. Stopped = lowest speed in the last 10 m < 0.5 m/s; slowed = < 1.5 m/s (5.4 km/h). p values: Mann-Whitney (lowest speed) and Fisher exact (slowed), pedestrian in path vs not, same year and movement.

Movements: turning = leaving the intersection after a turn (crosses pedestrians who usually have a green light: the real yielding case); entering = driving into the intersection (a stop is mostly a red light); straight = leaving straight ahead.

## Per year

|   year | scope      | movement   | group                 |   passes |   median_entry_kmh |   median_min_kmh |   slowed_pct |   stopped_pct |   queued_pct |   p_min_speed |   p_slowed |
|-------:|:-----------|:-----------|:----------------------|---------:|-------------------:|-----------------:|-------------:|--------------:|-------------:|--------------:|-----------:|
|   2019 | all passes | entering   | no pedestrian in path |       26 |               18   |              4.9 |         57.7 |          15.4 |         23.1 |         0.004 |      0.262 |
|   2019 | all passes | entering   | pedestrian in path    |       11 |               12.2 |              0   |         81.8 |          63.6 |          9.1 |         0.004 |      0.262 |
|   2019 | all passes | straight   | no pedestrian in path |       74 |               29.1 |             26.6 |          0   |           0   |          8.1 |         0.382 |      1     |
|   2019 | all passes | straight   | pedestrian in path    |       13 |               27.1 |             25.3 |          0   |           0   |          0   |         0.382 |      1     |
|   2019 | all passes | turning    | no pedestrian in path |       11 |               11.3 |              4.5 |         54.5 |           0   |         27.3 |         0.871 |      1     |
|   2019 | all passes | turning    | pedestrian in path    |       33 |               14.1 |              5.4 |         51.5 |          24.2 |          3   |         0.871 |      1     |
|   2019 | not queued | entering   | no pedestrian in path |       20 |               21.7 |              5.4 |         50   |          10   |          0   |         0.007 |      0.235 |
|   2019 | not queued | entering   | pedestrian in path    |       10 |               11.7 |              0   |         80   |          60   |          0   |         0.007 |      0.235 |
|   2019 | not queued | straight   | no pedestrian in path |       68 |               29.1 |             26.6 |          0   |           0   |          0   |         0.25  |      1     |
|   2019 | not queued | straight   | pedestrian in path    |       13 |               27.1 |             25.3 |          0   |           0   |          0   |         0.25  |      1     |
|   2019 | not queued | turning    | no pedestrian in path |        8 |               10.9 |              6   |         50   |           0   |          0   |         0.906 |      1     |
|   2019 | not queued | turning    | pedestrian in path    |       32 |               14.4 |              5.4 |         50   |          21.9 |          0   |         0.906 |      1     |
|   2025 | all passes | entering   | no pedestrian in path |       13 |               17.6 |              5.8 |         46.2 |          15.4 |         23.1 |         0.047 |      0.374 |
|   2025 | all passes | entering   | pedestrian in path    |        7 |               13.8 |              0   |         71.4 |          71.4 |          0   |         0.047 |      0.374 |
|   2025 | all passes | straight   | no pedestrian in path |       56 |               29.7 |             27.1 |          1.8 |           1.8 |          8.9 |         0.935 |      1     |
|   2025 | all passes | straight   | pedestrian in path    |        3 |               26.4 |             22.6 |          0   |           0   |          0   |         0.935 |      1     |
|   2025 | all passes | turning    | no pedestrian in path |       11 |               17.6 |             11.7 |          9.1 |           0   |         18.2 |         0.004 |      0.003 |
|   2025 | all passes | turning    | pedestrian in path    |       23 |               12.5 |              4.3 |         65.2 |          34.8 |          8.7 |         0.004 |      0.003 |
|   2025 | not queued | entering   | no pedestrian in path |       10 |               18.8 |              7.8 |         30   |           0   |          0   |         0.045 |      0.153 |
|   2025 | not queued | entering   | pedestrian in path    |        7 |               13.8 |              0   |         71.4 |          71.4 |          0   |         0.045 |      0.153 |
|   2025 | not queued | straight   | no pedestrian in path |       51 |               29.8 |             27.5 |          0   |           0   |          0   |         0.776 |      1     |
|   2025 | not queued | straight   | pedestrian in path    |        3 |               26.4 |             22.6 |          0   |           0   |          0   |         0.776 |      1     |
|   2025 | not queued | turning    | no pedestrian in path |        9 |               16.8 |             11.7 |         11.1 |           0   |          0   |         0.01  |      0.017 |
|   2025 | not queued | turning    | pedestrian in path    |       21 |               12.5 |              4.3 |         61.9 |          33.3 |          0   |         0.01  |      0.017 |

## 2019 vs 2025

| movement   | group                 |   passes_2019 |   passes_2025 |   stopped_pct_2019 |   stopped_pct_2025 |   p_stopped |   slowed_pct_2019 |   slowed_pct_2025 |   p_slowed |   median_min_kmh_2019 |   median_min_kmh_2025 |   p_min_speed |
|:-----------|:----------------------|--------------:|--------------:|-------------------:|-------------------:|------------:|------------------:|------------------:|-----------:|----------------------:|----------------------:|--------------:|
| turning    | pedestrian in path    |            33 |            23 |               24.2 |               34.8 |       0.549 |              51.5 |              65.2 |      0.412 |                   5.4 |                   4.3 |         0.434 |
| turning    | no pedestrian in path |            11 |            11 |                0   |                0   |       1     |              54.5 |               9.1 |      0.063 |                   4.5 |                  11.7 |         0.01  |
| entering   | pedestrian in path    |            11 |             7 |               63.6 |               71.4 |       1     |              81.8 |              71.4 |      1     |                   0   |                   0   |         0.461 |
| entering   | no pedestrian in path |            26 |            13 |               15.4 |               15.4 |       1     |              57.7 |              46.2 |      0.52  |                   4.9 |                   5.8 |         0.522 |
| straight   | pedestrian in path    |            13 |             3 |                0   |                0   |       1     |               0   |               0   |      1     |                  25.3 |                  22.6 |         1     |
| straight   | no pedestrian in path |            74 |            56 |                0   |                1.8 |       0.431 |               0   |               1.8 |      0.431 |                  26.6 |                  27.1 |         0.879 |
