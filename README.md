# 2019 vs 2025 Traffic Behaviour at a Manhattan Intersection

A behaviour comparison of pedestrians and vehicles in two sample recordings (2019 and 2025) from the
high-altitude camera of the **Constellation** dataset (Turkcan et al., 2024, arXiv:2404.16944).
Detection uses the authors' released YOLOv8x weights; tracking uses ByteTrack.

Both clips are **7 minutes of daylight** (0:00–7:00 of each sample video), 832×832 top-down view, ~30 FPS.

| # | Measure | How |
|---|---|---|
| 1 | Pedestrian & vehicle count | unique track IDs (≥1 s), per minute; parked vehicles and fast "pedestrians" (likely cyclists) reported separately |
| 2 | Density | objects per 100 m² on sidewalks, crosswalks and road, per frame; occupancy heatmaps |
| 3 | Speed & trajectories | smoothed tracks → m/s using one shared pixel scale; trajectory maps; vehicle entry→exit (origin–destination) table |
| 4 | Crossing outside the zebra crossing | pedestrians spending ≥1 s on the road outside crosswalks (1 m curb tolerance); heatmap; crosswalk-usage grid (0.5 m cells) and lateral-use profile |
| 5 | Wait time | stops (<0.4 m/s, ≥2 s) in curb zones next to crosswalks that are followed by crossing; heatmap of where people stand |
| 6 | Privacy | strong Gaussian blur over every pedestrian box (tracked + interpolated on every frame) |
| + | Bounding boxes | videos with boxes, IDs and short trails |
| + | Live speed | videos with each object's ID and current speed (m/s pedestrians, km/h vehicles) and 3 s trails |
| + | Per-ID text files | per-frame and per-ID tables + MOTChallenge file for further analysis |
| + | Yielding at crosswalks | do vehicles slow down or stop when a pedestrian is in their path? speed profiles before each crosswalk, 2019 vs 2025 (see below) |

## Extra analysis — yielding at crosswalks

`scripts/run_yielding.py` (also step 4b of `run_all.py`; needs only the existing tracks, no GPU, about 10 s).

- **Pass** = one moving vehicle driving into one crosswalk (the first time its centre enters the crosswalk).
  Only passes with at least 5 m of approach in view are used (vehicles entering from the frame edge are often seen
  for only a few metres).
- **Pedestrian in path** = a pedestrian on that crosswalk within 6 m of the point where the vehicle enters it, while
  the vehicle was in its last 10 m.
- **Movement**: *turning* = leaving the intersection after a turn (crosses pedestrians who usually have a green light:
  the real yielding case); *entering* = driving into the intersection (the intersection is signalised, so a stop here is
  mostly a red light); *straight* = leaving straight ahead.
- **Measures**: speed profile over the last 15 m (1 m bins, 95% bootstrap interval), lowest speed in the last 10 m,
  *stopped* (< 0.5 m/s), *slowed to walking pace* (< 1.5 m/s = 5.4 km/h). Vehicles queued behind another vehicle
  are flagged and reported separately. Tests: Mann–Whitney (lowest speed) and Fisher exact (shares).
- Outputs: `results/yielding/` (passes_<clip>.csv, speed_profiles.csv, yielding_summary.csv, year_comparison.csv,
  summary.md) and `results/figures/fig11_yielding_speed_profiles.png`, `fig12_yielding_summary.png`.
- Limits: distances are measured from the vehicle centre (the front bumper is about 2.3 m ahead); signal phases are not
  known; groups are small (about 10–35 passes each), so differences of a few percentage points are not meaningful.

## Item 7 — near-misses and accident anticipation

Separate notebook: `notebooks/colab_accident_anticipation.ipynb` (writes to `MyDrive/FAU_Task_data/accident/`).
Runs on the whole 2019 video (13.8 min, all daylight) and the daylight part of 2025 (0:00–7:00).

There are no crashes in the footage, so the standard traffic-safety stand-in is used: **near-misses (traffic conflicts)**.

1. **Near-misses (the answer key)**, from the full smoothed tracks, for pedestrian/cyclist–vehicle and vehicle–vehicle pairs:
   - *TTC* (time-to-collision): if both kept speed and direction, how soon would they touch? Conflict ≤ 1.5 s, serious ≤ 1.0 s.
   - *PET* (post-encroachment time): gap between one leaving a spot and the other reaching it. Conflict ≤ 1.5 s, serious ≤ 1.0 s.
   - Road users are oriented footprints (car 1.85 m wide, bus/truck 2.5 m, pedestrian 0.5 m, length from the boxes),
     because axis-aligned boxes of turning vehicles are too big. Boxes cut by the frame edge are ignored. A vehicle must
     be moving (≥ 1.5 m/s); a pedestrian must be on the road or a crosswalk. Vehicle–vehicle PET only for crossing paths.
   - The event time is the moment of closest approach.
2. **Most conflict-prone 5 minutes**: sliding 5-minute window, pedestrian/cyclist–vehicle near-misses count double.
3. **Anticipation**, using only the last 1 s of motion (causal): predict 3 s ahead with a constant-velocity line fit or a
   Kalman filter and warn when a collision course (predicted TTC ≤ 2 s) or a close crossing (predicted PET ≤ 1 s) appears;
   a learned model (gradient boosting on pair features: distance, speeds, closing speed, angle, predicted TTC/PET…)
   predicts "near-miss within 3 s". Evaluated against the answer key: **recall** (near-misses warned ≥ 0.5 s ahead),
   **precision** (warnings followed by a near-miss), **lead time**, **false alarms per minute**, precision–recall curves.
   The learned model is tested on the selected 5 minutes (trained on the rest) and with 5-fold time-blocked
   cross-validation on all footage.
4. **Videos**: `prediction_<clip>_<start>-<end>s.mp4` shows, for every warning, the predicted paths (dots), where both
   would be at the predicted contact/crossing (shaded footprints), the predicted contact point (✕) and a TTC/PET
   countdown, plus a magenta ring when a real near-miss happens. `near_miss_review.mp4` shows each near-miss for manual
   checking with `review_sheet.csv`.

Outputs in `accident/`: `events.csv`, `events_summary.csv`, `summary.md`, `segment.json`, `anticipation_results.csv`,
`pr_curves.csv`, `figures/acc01–acc05`, `videos/`.

Limitations: near-misses, not crashes; positions are box centres on a ground-plane view (tall vehicles lean); a few
minutes of footage gives tens of events, so the learned model is a proof of concept; the review sheet measures how many
detected near-misses are real.

## Repository layout

```
configs/      clip2019.yaml, clip2025.yaml, full2019.yaml (zone polygons), params.yaml (all thresholds),
              accident.yaml (item 7 thresholds), bytetrack_constellation.yaml
website/     the project website (Vercel); media in website/assets/
src/traffic/  tracking, preprocessing/calibration, analysis, export, rendering, validation, plotting,
              yielding.py (yielding at crosswalks), conflicts.py + conflict_render.py (item 7)
scripts/      run_all.py (runs everything) + the single steps: download_data.py, preview_zones.py,
              run_tracking.py, run_analysis.py, run_yielding.py, validation.py, render_videos.py;
              run_accident.py (item 7)
notebooks/    colab_pipeline.ipynb (items 1–6), colab_accident_anticipation.ipynb (item 7)
validation/   manual_counts.csv  (the hand counts used for validation)
results/      small outputs copied from a run: metrics, summary table, figures (large files live in Google Drive)
```

## Website

`website/` holds the project website (static HTML, deployed on Vercel from this repository).
See `website/README.md` for updating it; `scripts/make_web_media.py` builds its 30 s clips and figures
from the Drive data folder, and `.github/workflows/website.yml` checks every change before Vercel publishes it.

## Running on Google Colab

1. Open `notebooks/colab_pipeline.ipynb` in Colab (File → Open notebook → GitHub → this repo).
2. Runtime → Change runtime type → **L4 GPU**, High-RAM.
3. Run the cells top to bottom. One cell runs the whole pipeline (`scripts/run_all.py`, about 30–45 min on an L4,
   mostly video rendering). Everything goes to one folder, `MyDrive/FAU_Task_data/`:

```
FAU_Task_data/
  raw/          original videos + 7-min clips
  weights/      constellation_yolov8x.pt, constellation_yolov8n.pt
  tracks/       <clip>_tracks.csv (+ .json run info)     raw tracker output
  exports/      <clip>/tracks_by_frame.csv, tracks_summary.csv, mot_<clip>.txt, README_columns.txt
  videos_out/   <clip>_boxes.mp4, _blur, _both, _speed, _speed_blur
  validation/   frames for manual counting + manual_counts.csv
  results/      metrics, figures, summary.csv / summary.md, validation results
  results_for_repo.zip   the results/ folder zipped, to copy into this repository
```

A new run overwrites the outputs in these folders. `python scripts/run_all.py --data-root <folder>` does the same
outside the notebook; `--skip-tracking` re-uses existing tracks, `--skip-videos` skips rendering.

Running locally works the same way (`pip install -r requirements.txt`, then the scripts with `--data-root data`), but
tracking with YOLOv8x is slow without a GPU.

## Outputs

- `results/summary.md` — the 2019 vs 2025 comparison table
- `results/figures/`
  - fig00 zones, fig00b fixed objects removed
  - fig01 counts, fig02 density, fig03 speed distributions
  - fig04 all trajectories, fig04a pedestrian paths coloured by direction, fig04b vehicle paths coloured by speed,
    fig04c main flows (median path per origin→destination, line width = number of people/vehicles)
  - fig05–06 pedestrian / vehicle heatmaps, fig07 crossing outside crosswalks, fig08 crosswalk usage,
    fig09 waiting, fig10 vehicle movements (origin–destination)
  - fig11 yielding: vehicle speed approaching crosswalks with / without a pedestrian in the path,
    fig12 yielding summary (stopped, slowed, lowest speed; 2019 vs 2025)
- `results/yielding/` — passes per clip, speed profiles, summary and 2019 vs 2025 tables
- `videos_out/` (Drive) — `<clip>_boxes` (boxes + IDs + trails), `_blur` (privacy), `_both` (blur + boxes),
  `_speed` (ID + live speed + 3 s trails), `_speed_blur` (same, pedestrians blurred)
- `results/<clip>/` — metrics.json, counts_per_minute.csv, density_timeseries.csv, od_vehicles.csv, wait_episodes.csv, tracks_summary.csv
- `exports/<clip>/` (Drive) — per-ID files; columns described in `README_columns.txt`

## Validation (manual counts)

`python scripts/validation.py export` saves 20 evenly spaced frames per clip (plain + with a numbered 100 px grid).
The filled-in counts are kept in this repository (`validation/manual_counts.csv`) and copied into the data folder
automatically, so a new run reproduces the validation. To count again, use the same columns. For each frame:
- **pedestrians**: every person on foot anywhere in the frame (sidewalk, crosswalk, road)
- **vehicles**: every car, taxi, bus, truck, van, including parked ones
- **cyclists**: people on bikes/scooters (kept separate)

Ignore the blacked-out corner in 2025. Go one grid square at a time to avoid double counting. Then
`python scripts/validation.py compare` reports model ÷ manual counts and per-frame error for each clip.

## Joining broken tracks

The tracker loses people for a moment under trees, poles and signal heads, or in crowds, and then gives them a new ID.
A track that ends is joined to one of the same class that starts within 2 s close to where the first was heading
(1.2 m for pedestrians, 3 m for vehicles, +0.75 m per second of gap; each start/end used once, closest first).
This joined 75 pedestrian and 11 vehicle tracks in 2019 and 54 / 33 in 2025, so unique pedestrian counts drop by
12–19% and typical pedestrian track length rises from 11–14 s to 15–18 s. A visual check of 16 random joins found
15 clearly correct and 1 ambiguous (crowded corner). Per-frame counts and validation are unaffected.

## Fixed-object filter (found through validation)

Manual counts on 20 frames per clip showed the detector reporting **2.2× too many pedestrians in 2025** (about 8 extra
per frame) but not in 2019. Inspecting the boxes showed fixed street furniture at the 2025 corners (trash cans, signal
poles and heads, a parked scooter, plants, a vendor stand) labelled as pedestrians: the scene drift the Constellation
paper itself reports. Real pedestrians do not stay in one 8 px cell for minutes, so pedestrian detections in cells
occupied for ≥20% of all frames (≈84 s) are removed (`static_filter` in `configs/params.yaml`). 20% is the strictest value
that removes nothing in 2019. See `results/figures/fig00b_static_objects_removed.png`.

| clip | class | model ÷ manual, raw | after filter |
|---|---|---|---|
| 2019 | pedestrian | 1.03 | 1.03 |
| 2019 | vehicle | 1.08 | 1.08 |
| 2025 | pedestrian | 2.16 | 1.15 |
| 2025 | pedestrian + cyclist | 2.01 | 1.07 |
| 2025 | vehicle | 1.11 | 1.11 |

The remaining 2025 surplus is mostly cyclists labelled as pedestrians. The threshold was chosen with the validation
frames in view, so these validation numbers are slightly optimistic.

## Method notes and limitations

- The two recordings differ in **season, weather and light** (sunny summer with hard shadows vs. overcast autumn),
  not only in year. Results describe two snapshots, not a trend.
- Pixel → metre scale: one shared scale for both clips (same camera and top-down transform), from the median length of
  vehicle boxes assumed to be 4.6 m. Speeds and densities are approximate; walking speeds of ~1.1–1.4 m/s are a sanity check.
- The detector has two classes. Cyclists and scooter riders may be labelled "pedestrian"; tracks faster than 3 m/s are
  separated as `fast_mover`.
- No traffic-signal data: wait time is behavioural (time standing still at the curb before crossing).
- Track fragmentation (occlusion by trees, poles, crowds) can split one person into several IDs, which inflates counts and
  shortens waits. Most broken tracks are joined; a few wrong joins in crowds are possible.
- Wait times rest on ~22 waits per clip; the 2019-vs-2025 difference in median wait changes sign depending on
  whether broken tracks are joined, so it should be treated as no clear difference.
- Faces are not visible at this altitude; the blur is applied to the whole pedestrian box.

## Data, weights and citation

Videos: Hugging Face `mehmetkeremturkcan/constellation_urban_intersection_dataset` (CC BY-NC-SA 3.0).
Weights: model zoo of `github.com/zk2172-columbia/constellation-dataset`. Neither is stored in this repository.

```
@article{turkcan2024constellation,
  title   = {Constellation Dataset: Benchmarking High-Altitude Object Detection for an Urban Intersection},
  author  = {Turkcan, Mehmet Kerem and Zang, Chengbo and Narasimhan, Sanjeev and Je, Gyung Hyun and Yu, Bo and
             Ghasemi, Mahshid and Ghaderi, Javad and Zussman, Gil and Kostic, Zoran},
  journal = {arXiv preprint arXiv:2404.16944},
  year    = {2024}
}
```
