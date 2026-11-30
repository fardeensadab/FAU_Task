"""Per-ID text exports for further analysis.

Files written to <out_dir>:
  tracks_by_frame.csv   one row per (frame, ID): box, smoothed centre, speed, zone flags, category
  tracks_summary.csv    one row per ID: class, category, timing, distance, speeds, behaviour flags
  mot_<clip>.txt        MOTChallenge format (frame,id,x,y,w,h,conf,-1,-1,-1), frames 1-based,
                        usable with TrackEval / other tracking tools
  README_columns.txt    description of every column
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .config import Zones

COLUMNS_DOC = """tracks_by_frame.csv  (one row per object per processed frame)
  frame            frame index in the trimmed clip (0-based, original frame rate)
  time_s           seconds from the start of the clip
  track_id         object ID (unique within this clip; broken tracks already joined)
  track_id_raw     the tracker's original ID before joining (several raw IDs can share one track_id)
  cls              detector class: pedestrian | vehicle (majority vote over the track)
  category         pedestrian | fast_mover (ped-class faster than threshold, likely cyclist) |
                   vehicle_moving | vehicle_stationary (parked/stopped all clip)
  conf             detector confidence
  x1,y1,x2,y2      bounding box in pixels (832x832 top-down frame)
  cx,cy            raw box centre (px)
  sx,sy            smoothed centre (px)
  x_m,y_m          smoothed centre in metres from the top-left corner
  vx_mps,vy_mps    velocity (m/s, +x = right/east, +y = down/south)
  speed_mps        speed (m/s)
  zone             crosswalk_<name> | road | sidewalk | other
tracks_summary.csv  (one row per object)
  track_id, cls, category, start_s, end_s, duration_s, n_rows
  max_disp_m       largest distance from its first position
  path_len_m       total distance travelled
  median_speed_mps, p85_speed_mps, p90_speed_mps, median_moving_speed_mps (only while moving >0.5 m/s)
  mean_box_w, mean_box_h (px)
  first_x_m, first_y_m, last_x_m, last_y_m
  crosswalks_used  crosswalk names the object entered, '|'-separated
  t_on_road_s, t_outside_crosswalk_s, crossed_outside_crosswalk (pedestrians only)
  n_waits, total_wait_s, max_wait_s (pedestrians only; curb waits before crossing)
mot_<clip>.txt  MOTChallenge: frame(1-based), id, bb_left, bb_top, bb_width, bb_height, conf, -1, -1, -1
"""


def zone_labels(df: pd.DataFrame, zones: Zones, sidewalk_px: float) -> np.ndarray:
    x, y = df["sx"].to_numpy(), df["sy"].to_numpy()
    lab = np.full(len(df), "other", dtype=object)
    lab[shapely.contains_xy(zones.sidewalk_band(sidewalk_px), x, y)] = "sidewalk"
    lab[shapely.contains_xy(zones.road, x, y)] = "road"
    for name, poly in zones.crosswalks.items():
        lab[shapely.contains_xy(poly, x, y)] = f"crosswalk_{name}"
    return lab


def export_all(clip_name: str, df: pd.DataFrame, summ: pd.DataFrame, zones: Zones, info: dict, params: dict,
               cross_per_track: pd.DataFrame | None, wait_episodes: pd.DataFrame | None, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ppm = info["px_per_m"]
    d = df.sort_values(["frame", "track_id"]).copy()
    d["x_m"], d["y_m"] = d["sx"] / ppm, d["sy"] / ppm
    d["zone"] = zone_labels(d, zones, params["zones"]["sidewalk_band_m"] * ppm)
    d = d.rename(columns={"vx": "vx_mps", "vy": "vy_mps"})
    if "track_id_raw" not in d:
        d["track_id_raw"] = d["track_id"]
    cols = ["frame", "time_s", "track_id", "track_id_raw", "cls", "category", "conf", "x1", "y1", "x2", "y2", "cx", "cy",
            "sx", "sy", "x_m", "y_m", "vx_mps", "vy_mps", "speed_mps", "zone"]
    d[cols].round(3).to_csv(out / "tracks_by_frame.csv", index=False)

    s = summ.copy()
    g = d.sort_values("frame").groupby("track_id")
    s = s.merge(pd.DataFrame({"first_x_m": g["x_m"].first(), "first_y_m": g["y_m"].first(),
                              "last_x_m": g["x_m"].last(), "last_y_m": g["y_m"].last(),
                              "crosswalks_used": g["zone"].agg(lambda z: "|".join(sorted({v[10:] for v in z if v.startswith("crosswalk_")})))}),
                on="track_id", how="left")
    if cross_per_track is not None and len(cross_per_track):
        c = cross_per_track.rename(columns={"t_road": "t_on_road_s", "t_out": "t_outside_crosswalk_s"})
        c["crossed_outside_crosswalk"] = (c["t_on_road_s"] >= params["behaviour"]["crossing_min_s"]) & \
                                         (c["t_outside_crosswalk_s"] >= params["behaviour"]["outside_min_s"])
        s = s.merge(c, left_on="track_id", right_index=True, how="left")
    if wait_episodes is not None and len(wait_episodes):
        w = wait_episodes[wait_episodes["then_crossed"]].groupby("track_id")["wait_s"].agg(
            n_waits="size", total_wait_s="sum", max_wait_s="max")
        s = s.merge(w, left_on="track_id", right_index=True, how="left")
    s.round(3).to_csv(out / "tracks_summary.csv", index=False)

    m = d.assign(f=d["frame"] + 1, w=d["x2"] - d["x1"], h=d["y2"] - d["y1"])
    with open(out / f"mot_{clip_name}.txt", "w") as f:
        for r in m[["f", "track_id", "x1", "y1", "w", "h", "conf"]].itertuples(index=False):
            f.write(f"{r.f},{r.track_id},{r.x1:.1f},{r.y1:.1f},{r.w:.1f},{r.h:.1f},{r.conf:.3f},-1,-1,-1\n")
    (out / "README_columns.txt").write_text(COLUMNS_DOC)
    return out
