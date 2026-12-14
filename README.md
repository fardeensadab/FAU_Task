# 2019 and 2025 Traffic Behavior at a Manhattan Intersection

Florida Atlantic University task report by **Fardeen Sadab Anonta**, Department of Computer Science and Engineering,
Islamic University of Technology (IUT).

**Live website:** https://fautask-website.vercel.app/ (computer vision task) and
https://fautask-website.vercel.app/digital-twin (digital twin task) &nbsp;|&nbsp;
**Report (PDF):** https://fautask-website.vercel.app/assets/report.pdf

Reference paper: M. K. Turkcan et al., "Constellation dataset: Benchmarking high-altitude object detection for an urban
intersection," *arXiv:2404.16944*, 2024 ([paper](https://arxiv.org/abs/2404.16944),
[dataset code](https://github.com/zk2172-columbia/constellation-dataset),
[LinkedIn post](https://www.linkedin.com/feed/update/urn:li:activity:7529910614345834498/)).

## Summary

This repository holds a complete, reproducible computer-vision pipeline that turns two 7-minute daylight recordings of
the same Manhattan intersection, from 2019 and 2025, into measured pedestrian and vehicle behavior. It also detects
near-misses in the 2019 recording and tests whether they can be predicted a few seconds in advance. The work builds on
the Constellation dataset: its high-altitude camera, its released YOLOv8x detector and its two sample videos.

The 2019 recording is clearly busier, while behavior per person changed much less:

| Measure | Unit | 2019 | 2025 |
|---|---|---:|---:|
| Pedestrians per minute | per min | 40.1 | 21.7 |
| Moving vehicles per minute | per min | 19.7 | 14.4 |
| Pedestrian density, sidewalks | per 100 m² | 1.21 | 0.92 |
| Median walking speed | m/s | 1.20 | 1.26 |
| Median vehicle speed | km/h | 16.8 | 16.8 |
| Crossing pedestrians who used the road outside the crosswalks | % | 20.6 | 16.5 |
| Median curb wait before crossing | s | 15.1 | 16.3 |
| Turning drivers who stopped for a pedestrian in their path | % | 24 | 35 |

In 2019 the full recording (13.8 min) contains **32 near-misses**, 17 of them serious. Using only the last second of
movement, a constant-velocity or Kalman predictor warns about 5 of the 17 near-misses in the busiest 5 minutes about
1.2 s ahead (about 7 false alarms per minute); a learned model warns about 9 of 17 (about 26 false alarms per minute).

## What is measured

| Analysis | How |
|---|---|
| Counts | unique track IDs lasting at least 1 s, per minute; parked vehicles and fast movers (likely cyclists) separated |
| Density | objects per 100 m² on sidewalks, crosswalks and road; occupancy heatmaps |
| Speed and trajectories | smoothed tracks converted to m/s with one shared scale; trajectory maps; vehicle origin-destination table |
| Crossing outside crosswalks | pedestrians spending at least 1 s on the road outside the crosswalks; crosswalk usage in 0.5 m cells |
| Waiting | stops (below 0.4 m/s for at least 2 s) at the curb next to a crosswalk, followed by a crossing within 5 s |
| Yielding | vehicle speed over the last 15 m before each crosswalk, with and without a pedestrian in the path |
| Privacy | strong Gaussian blur over every pedestrian box, on every video frame |
| Near-misses (2019) | time-to-collision (TTC) and post-encroachment time (PET) with oriented footprints; three predictors that warn up to 3 s ahead |

## Method

```
video (832 x 832, 30 fps) -> detection (YOLOv8x) -> tracking (ByteTrack) -> cleaning and calibration -> measurements
```

| Step | Setting |
|---|---|
| Detection | Constellation YOLOv8x weights (no further training), image size 832 px, confidence ≥ 0.10, every 2nd frame, FP16 |
| Tracking | ByteTrack: high and low thresholds 0.25 and 0.10, new track 0.30, 3 s buffer |
| Scale | 20.65 px per meter, shared by both clips (median car length 95 px ÷ 4.6 m) |
| Track joining | gaps up to 2 s; radius 1.2 m (pedestrians) or 3 m (vehicles) plus 0.75 m per second of gap |
| Hardware | Google Colab Pro, NVIDIA L4 GPU |

**Cleaning.** A fixed-object filter removes "pedestrians" that sit in the same 8 px cell in at least 20% of frames
(trash cans, poles, a vendor stand); each track keeps its most frequent class; broken tracks are joined; positions are
averaged over 1 s before speeds are computed; tracks are labeled pedestrian, fast mover (above 3 m/s), moving vehicle or
parked vehicle (moves less than 3 m).

**Validation.** Twenty frames per clip were counted by hand (`validation/manual_counts.csv`):

| Clip and class | Hand | Model | Model ÷ hand |
|---|---:|---:|---:|
| 2019 pedestrians | 237 | 244 | 1.03 |
| 2019 vehicles | 115 | 124 | 1.08 |
| 2025 pedestrians, raw detector | 142 | 307 | 2.16 |
| 2025 pedestrians, after the fixed-object filter | 142 | 163 | 1.15 |
| 2025 vehicles | 128 | 142 | 1.11 |

**Near-misses and anticipation (2019).** The footage contains no crashes, so near-misses stand in for them. A
near-miss is a TTC or PET of at most 1.5 s (serious at most 1.0 s), computed on oriented footprints (a car about
4.6 × 1.85 m, a pedestrian 0.5 m). The busiest 5 minutes (160 to 460 s) form the test window. Each predictor sees only
the last second and looks 3 s ahead: constant velocity, a Kalman filter, and gradient boosting on 18 pair features.

## Limitations

- Each year is seven minutes recorded under different weather and season, so differences describe these recordings
  rather than long-term trends.
- Speeds and distances rely on an assumed 4.6 m car length; a different value would shift both years equally.
- The footage contains no real accidents, so near-misses serve as a stand-in.

## Future work

- **Walking speed and crowding:** do people walk more slowly on crowded sidewalks? These clips are rarely crowded
  (usually four or five people on the sidewalks), so recordings from busier hours are needed.
- **Braking before crosswalks:** where do drivers start to brake on each approach? Vehicles are visible for only about
  9 m before a crosswalk here, so a wider view or a second camera is needed.

## Digital twin, step 2: traffic intelligence

Runs on the full 30-minute 2025 sample video, one continuous recording from daylight into the evening
(`configs/full2025.yaml`), and turns the tracks into the intersection's state over time:

- **Traffic signal**, reconstructed from when each approach's vehicles enter the junction: cycle length, green time
  per direction, and a check that the timing stays fixed. The pedestrian walk signal is estimated from when people
  step off the curb (it starts a few seconds before the vehicles: a leading pedestrian interval).
- **Turning movements**, flows and vehicles waiting at each stop line
- **Pedestrian crossings**, each checked against the pedestrian signal (with it, during the change, against it)
- **Near-misses** (same definitions as above), placed in the signal cycle
- **State per second** (`state_per_second.csv`): signal, flows, queues, people waiting and crossing, near-misses;
  the input for the forecasting step and the twin

Run `notebooks/step2_traffic_intelligence.ipynb` in Colab (GPU), or step by step:

```
python scripts/download_data.py --data-root <folder> --clips full2025
python scripts/run_tracking.py --data-root <folder> --clips full2025          # GPU
python scripts/run_intelligence.py --data-root <folder> --clip full2025
python scripts/render_signal_check.py --data-root <folder> --clip full2025    # signal drawn on the video
python scripts/count_frames_by_period.py export --data-root <folder> --clip full2025   # then fill in the sheet
python scripts/count_frames_by_period.py compare --data-root <folder> --clip full2025
```

Outputs go to `<folder>/results/intelligence/full2025/`. Pedestrian results after dark depend on detection in low
light, so they are reported per lighting period next to the hand counts for that period.

## Digital twin, step 3: predictive twin

`scripts/run_forecast.py` (CPU, a few minutes; needs the step 2 results) forecasts what happens next:

- **The intersection's state 10 to 60 s ahead:** vehicles waiting at each stop line, vehicles arriving, people
  waiting at each corner, crossings starting. Four forecasters are compared on the last 10 minutes after training on
  the first 20, and on each lighting period after training on the other two: persistence ("same as now"), the
  signal-cycle profile, gradient boosting, and the twin forecast (the cycle profile scaled by how busy the last
  5 minutes were, blended with the current value). The twin forecast is the only one never worse than persistence;
  30 to 60 s ahead it cuts the error by about 16 to 45% depending on the quantity.
- **Ghost futures:** every road user's position 1 to 5 s ahead. Constant velocity against a signal-aware version for
  vehicles (stop at a red, move off after the green; settings fitted on the first 20 minutes only), which is about
  12 to 13% more accurate for vehicles approaching a stop line.

```
python scripts/run_forecast.py --data-root <folder> --clip full2025
python scripts/make_twin_data.py --data-root <folder> --datasets 2025full --no-video   # twin data with the forecasts
python scripts/make_depth.py --datasets 2025full
```

Outputs go to `<folder>/results/forecast/full2025/` (`state_forecasts.csv`, the per-second forecasts, is left out
of this repository because of its size; it is recreated by the script).

The replay twin (2D and 3D) is built with `scripts/make_twin_data.py` (tracks, empty-street images, video copies) and
`scripts/make_depth.py` (height map from Depth Anything V2); vehicle types for its 3D models are in
`configs/twin_vehicle_types.yaml`.

## Digital twin, step 4: simulation twin

`scripts/run_simulation.py` (CPU, about 50 minutes on Colab; needs the step 2 results and the tracks) builds a SUMO
model of the intersection, checks it against the video, and uses it for what-if questions:

- **Model.** Lanes, parking lanes and crosswalks placed where they are in the camera view; the signal reconstructed
  in step 2 (cycle, greens, offset, pedestrian head start); vehicles, cyclists and pedestrians per approach, movement
  and period as measured, including people crossing against the signal. Settings: `configs/sim_full2025.yaml`.
- **Measured like the video.** Simulated trajectories are converted to camera coordinates and go through the same
  code as the real tracks: stop-line passes and speeds, queues over the signal cycle, crossings, near-misses
  (TTC / PET).
- **Calibrated on minutes 0-15** (driver headway, acceleration, braking, turning speed, the gap drivers leave to
  pedestrians, walking speed, share of red-light walkers), **validated on minutes 15-30**: vehicles per approach
  within 10%, pedestrian crossings within 5%, queues over the cycle within 0.4 vehicles; see
  `results/simulation/full2025/summary.md` for every measure, including the ones that match less well.
- **What-ifs:** no pedestrian head start, a 7 s head start, a pedestrian scramble phase, 30% more traffic and people;
  10 runs each with different random arrivals, compared run by run with the baseline. A scramble phase cuts
  pedestrian and cyclist near-misses by about 17% but doubles pedestrian delay; removing the head start adds about
  17% near-misses for 9% less vehicle delay; a 7 s head start adds 15% vehicle delay with no clear safety change;
  30% more demand doubles vehicle delay and adds about 74% near-misses.
- **Limits:** the simulation counts about 1.5 times as many near-misses as the video, brakes harder than real
  drivers, and has fewer people crossing against the signal after dark, so its near-miss numbers are best read as
  changes between scenarios, not as forecasts of real counts.

```
pip install eclipse-sumo sumolib                     # SUMO itself, from PyPI
python scripts/run_simulation.py --data-root <folder> --clip full2025
python scripts/make_twin_data.py --data-root <folder> --datasets sim sim_no_head_start sim_longer_head_start sim_scramble sim_demand_plus_30 --no-video
```

Outputs go to `<folder>/results/simulation/full2025/` (the kept runs in `runs/` are left out of this repository).
To watch the simulation in SUMO's own viewer on your computer (only the repository is needed, no video or Drive):

```
python scripts/view_simulation.py                                  # today's signal
python scripts/view_simulation.py --scenario pedestrian_scramble   # or no_head_start, longer_head_start, demand_plus_30
```

It opens sumo-gui with the empty street from the video under the simulated vehicles and people; press play.

## Repository layout

```
configs/      zone polygons (clip2019.yaml, clip2025.yaml, full2019.yaml, full2025.yaml), thresholds (params.yaml),
              near-miss settings (accident.yaml), tracker settings (bytetrack_constellation.yaml), simulation
              (sim_full2025.yaml)
src/traffic/  tracking, cleaning and calibration, analysis, exports, rendering, validation, plotting,
              yielding (yielding.py), near-misses (conflicts.py, conflict_render.py), traffic intelligence
              (intelligence.py), forecasts (forecast.py), simulation (simulation.py)
scripts/      run_all.py (the whole behavior pipeline) and its single steps; run_accident.py (near-misses);
              make_web_media.py and check_site.py (website)
notebooks/    colab_pipeline.ipynb (behavior analysis), colab_accident_anticipation.ipynb (near-misses),
              step2_traffic_intelligence.ipynb (digital twin step 2), step3_predictive_twin.ipynb (step 3),
              step4_simulation_twin.ipynb (step 4)
validation/   manual_counts.csv (hand counts)
results/      small results from a run: metrics, summary table, figures, yielding tables
website/      the project website (static HTML on Vercel); media in website/assets/
```

## Running it

1. Open `notebooks/colab_pipeline.ipynb` in Google Colab (File, Open notebook, GitHub, this repository).
2. Choose an **L4 GPU** with High-RAM and run all cells (about 30 to 45 minutes). The notebook downloads the videos and
   weights, tracks both clips and writes every output to `MyDrive/FAU_Task_data/`.
3. Open `notebooks/colab_accident_anticipation.ipynb` the same way for the near-miss analysis (about 20 to 25 minutes),
   which writes to `MyDrive/FAU_Task_data/accident/`.

Outside the notebook: `python scripts/run_all.py --data-root <folder>` (`--skip-tracking` reuses existing tracks,
`--skip-videos` skips rendering). Running locally works the same way after `pip install -r requirements.txt`, but
YOLOv8x tracking is slow without a GPU. All thresholds are in `configs/`, and reruns reproduce the same tracks.

```
FAU_Task_data/
  raw/          original videos and 7-minute clips
  weights/      constellation_yolov8x.pt, constellation_yolov8n.pt
  tracks/       raw tracker output per clip
  exports/      per-object files: tracks_by_frame.csv, tracks_summary.csv, mot_<clip>.txt, README_columns.txt
  videos_out/   boxes, blurred, boxes with blur, live speed, live speed with blur
  results/      metrics, figures, summary table, validation, yielding
  accident/     near-misses, anticipation results, figures and prediction videos
```

## Outputs

- `results/summary.md`: the comparison table for both years
- `results/figures/`: zones and removed fixed objects (fig00, fig00b), counts (fig01), density (fig02), speeds (fig03),
  trajectories and flows (fig04 to fig04c), heatmaps (fig05, fig06), crossing outside crosswalks (fig07), crosswalk
  usage (fig08), waiting (fig09), vehicle movements (fig10), yielding (fig11, fig12)
- `results/yielding/`: passes per clip, speed profiles and summary tables
- Videos (on Drive): boxes with IDs and trails, the anonymized versions, and live-speed versions
- Per-object data (on Drive): `tracks_by_frame.csv` (one row per object per frame) and `tracks_summary.csv`
  (one row per object); columns are described in `README_columns.txt`

## Website

`website/` is a static site deployed on Vercel from this repository: every push to `main` goes live, and
`.github/workflows/website.yml` checks each change first. It has two tabs: **Computer Vision Task** (`index.html`)
and **Digital Twin Task** (`digital-twin.html`, the replay, predicted and simulated twin with the results of steps 2
to 4). `scripts/make_web_media.py` builds the 30-second clips and the figures, and `scripts/make_twin_data.py` the
twin's data in `website/assets/twin/`, from the Drive data folder. See `website/README.md`.

## Data, weights and citation

Videos: Hugging Face `mehmetkeremturkcan/constellation_urban_intersection_dataset` (CC BY-NC-SA 3.0). Weights: the
model zoo of https://github.com/zk2172-columbia/constellation-dataset. Neither is stored in this repository.

```bibtex
@article{turkcan2024constellation,
  title   = {Constellation Dataset: Benchmarking High-Altitude Object Detection for an Urban Intersection},
  author  = {Turkcan, Mehmet Kerem and Narasimhan, Sanjeev and Zang, Chengbo and Je, Gyung Hyun and Yu, Bo and
             Ghasemi, Mahshid and Ghaderi, Javad and Zussman, Gil and Kostic, Zoran},
  journal = {arXiv preprint arXiv:2404.16944},
  year    = {2024}
}
```
