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
| + | Per-ID text files | per-frame and per-ID tables + MOTChallenge file for further analysis |

## Repository layout

```
configs/      clip2019.yaml, clip2025.yaml (zone polygons), params.yaml (all thresholds), bytetrack_constellation.yaml
src/traffic/  tracking, preprocessing/calibration, analysis, export, rendering, validation, plotting
scripts/      download_data.py, preview_zones.py, run_tracking.py, run_analysis.py, render_videos.py, validation.py
notebooks/    colab_pipeline.ipynb  (runs everything on Google Colab)
results/      small outputs: metrics, summary table, figures (large files live in Google Drive)
```

## Running on Google Colab

1. Open `notebooks/colab_pipeline.ipynb` in Colab (File → Open notebook → GitHub → this repo).
2. Runtime → Change runtime type → **L4 GPU**, High-RAM.
3. Run the cells top to bottom. Data goes to `MyDrive/FAU_Task_data/`:

```
FAU_Task_data/
  raw/          original videos + 7-min clips
  weights/      constellation_yolov8x.pt, constellation_yolov8n.pt
  tracks/       <clip>_tracks.csv (+ .json run info)     raw tracker output
  exports/      <clip>/tracks_by_frame.csv, tracks_summary.csv, mot_<clip>.txt, README_columns.txt
  videos_out/   <clip>_boxes.mp4, <clip>_blur.mp4, <clip>_both.mp4
  validation/   frames for manual counting + manual_counts.csv
  results/      metrics, figures, summary.csv / summary.md
```

Running locally works the same way (`pip install -r requirements.txt`, then the scripts with `--data-root data`), but
tracking with YOLOv8x is slow without a GPU.

## Outputs

- `results/summary.md` — the 2019 vs 2025 comparison table
- `results/figures/` — fig00 zones, fig01 counts, fig02 density, fig03 speeds, fig04 trajectories, fig05–06 heatmaps,
  fig07 crossing outside crosswalks, fig08 crosswalk usage, fig09 waiting, fig10 vehicle movements
- `results/<clip>/` — metrics.json, counts_per_minute.csv, density_timeseries.csv, od_vehicles.csv, wait_episodes.csv, tracks_summary.csv
- `exports/<clip>/` (Drive) — per-ID files; columns described in `README_columns.txt`

## Validation (manual counts)

`python scripts/validation.py export` saves 20 evenly spaced frames per clip (plain + with a numbered 100 px grid) and
a blank sheet `validation/manual_counts.csv`. For each frame, count by hand:
- **pedestrians**: every person on foot anywhere in the frame (sidewalk, crosswalk, road)
- **vehicles**: every car, taxi, bus, truck, van, including parked ones
- **cyclists**: people on bikes/scooters (kept separate)

Ignore the blacked-out corner in 2025. Go one grid square at a time to avoid double counting. Then
`python scripts/validation.py compare` reports model ÷ manual counts and per-frame error for each clip.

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
  shortens waits. The ≥1 s filter and the manual validation quantify this.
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
