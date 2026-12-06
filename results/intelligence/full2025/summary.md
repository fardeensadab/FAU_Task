# Traffic intelligence: full2025 (30.0 min)

## Signal (reconstructed from vehicle movements)
- Cycle: **90.1 s**, north-south green about **47.0 s**, east-west green about **35.0 s**, 4.0 s change interval between them (assumed).
- 98.8% of vehicles entered on their green, 0.2% during the change interval, 0.9% outside both.
- Fixed-time check: re-fitting the start of green every 3 cycles moves it by a median of 0.0 s (largest 0.5 s).

## Pedestrian signal
- The walk signal appears to come on about **5.5 s before** the vehicles move (a leading pedestrian interval): people who step off the curb near the green start a median of -0.1 s relative to the first vehicles (50.4% before them, n = 236).
- Crossings are classified against this pedestrian signal: walk from that head start until the vehicle green ends, then the change interval.

## Turning movements (vehicles)
| approach   |   U-turn |   left |   right |   through |   total |
|:-----------|---------:|-------:|--------:|----------:|--------:|
| N          |        0 |     14 |      32 |        64 |     110 |
| S          |        1 |     45 |       8 |       172 |     226 |
| W          |        0 |     18 |      18 |        24 |      60 |
| E          |        2 |      3 |       2 |        22 |      29 |

## By lighting period
| period | min | vehicles/min | crossings/min | with signal % | against % | near-misses | set aside | brightness |
|---|---|---|---|---|---|---|---|---|
| day | 10.0 | 14.4 | 15.2 | 88.2 | 10.5 | 3 | 0 | 136.9 |
| dusk | 10.0 | 13.6 | 23.2 | 85.8 | 12.5 | 6 | 9 | 114.1 |
| evening | 10.0 | 15.0 | 23.4 | 79.9 | 18.8 | 11 | 5 | 99.2 |

Pedestrian numbers after dark depend on how well the detector sees people in low light: check them against the hand counts per period before reading them as real changes.
Near-misses set aside: vehicle-vehicle events outside the periods where they were checked as reliable (see the clip config); they stay in near_misses.csv with trusted = False.