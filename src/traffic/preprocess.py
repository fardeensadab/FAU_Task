"""Clean tracks, calibrate pixel scale, smooth trajectories and compute speeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from .config import FRAME_W, FRAME_H, Zones


def load_tracks(csv_path: str | Path) -> tuple[pd.DataFrame, dict]:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    meta = json.loads(csv_path.with_suffix(".json").read_text())
    return df, meta


def drop_ignored(df: pd.DataFrame, zones: Zones) -> pd.DataFrame:
    if zones.ignore is None or df.empty:
        return df
    inside = shapely.contains_xy(zones.ignore, df["cx"].to_numpy(), df["cy"].to_numpy())
    return df.loc[~inside].copy()


def majority_class(df: pd.DataFrame) -> pd.DataFrame:
    """ByteTrack can flip a track's class between frames; use the majority label per track."""
    maj = df.groupby("track_id")["cls"].agg(lambda s: s.value_counts().index[0])
    df = df.copy()
    df["cls"] = df["track_id"].map(maj)
    return df


def vehicle_lengths_px(df: pd.DataFrame, min_rows: int = 10, border_px: int = 8) -> pd.Series:
    """Median long side (px) of each vehicle track, excluding boxes cut by the frame edge."""
    v = df[df["cls"] == "vehicle"].copy()
    v["long"] = np.maximum(v["x2"] - v["x1"], v["y2"] - v["y1"])
    inside = (v["x1"] > border_px) & (v["y1"] > border_px) & (v["x2"] < FRAME_W - border_px) & (v["y2"] < FRAME_H - border_px)
    per_track = v[inside].groupby("track_id")["long"].agg(["median", "size"])
    return per_track.loc[per_track["size"] >= min_rows, "median"]


def shared_scale(raw_dfs: list[pd.DataFrame], zones_list: list, car_length_m: float) -> dict:
    """One px/m for all clips (same camera + same top-down transform), pooled over all vehicle tracks."""
    lens = pd.concat([vehicle_lengths_px(majority_class(drop_ignored(d, z))) for d, z in zip(raw_dfs, zones_list)])
    if lens.empty:
        raise ValueError("No usable vehicle tracks to estimate scale; set scale_px_per_m in the clip configs.")
    med = float(lens.median())
    return {"px_per_m": med / car_length_m, "median_vehicle_len_px": med, "n_vehicle_tracks": int(len(lens)),
            "car_length_m": car_length_m, "source": "shared: median car length over all clips"}


def estimate_scale(df: pd.DataFrame, car_length_m: float, min_rows: int = 10, border_px: int = 8) -> dict:
    """Pixels per metre from the median long side of vehicle boxes (boxes cut by the frame edge excluded)."""
    v = df[df["cls"] == "vehicle"].copy()
    v["long"] = np.maximum(v["x2"] - v["x1"], v["y2"] - v["y1"])
    inside = (v["x1"] > border_px) & (v["y1"] > border_px) & (v["x2"] < FRAME_W - border_px) & (v["y2"] < FRAME_H - border_px)
    v = v[inside]
    per_track = v.groupby("track_id")["long"].agg(["median", "size"])
    per_track = per_track[per_track["size"] >= min_rows]
    if per_track.empty:
        raise ValueError("No usable vehicle tracks to estimate scale; set scale_px_per_m in the clip config.")
    med_px = float(per_track["median"].median())
    return {"px_per_m": med_px / car_length_m, "median_vehicle_len_px": med_px,
            "n_vehicle_tracks": int(len(per_track)), "car_length_m": car_length_m}


def _odd(n: int) -> int:
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def smooth_and_speed(df: pd.DataFrame, fps_eff: float, px_per_m: float, smooth_window_s: float) -> pd.DataFrame:
    """Add smoothed position (sx, sy, px) and speed (m/s) per row."""
    win = _odd(smooth_window_s * fps_eff)
    out = []
    for _, g in df.sort_values(["track_id", "frame"]).groupby("track_id", sort=False):
        g = g.copy()
        g["sx"] = g["cx"].rolling(win, center=True, min_periods=1).mean()
        g["sy"] = g["cy"].rolling(win, center=True, min_periods=1).mean()
        if len(g) >= 3:
            t = g["time_s"].to_numpy()
            vx = np.gradient(g["sx"].to_numpy(), t)
            vy = np.gradient(g["sy"].to_numpy(), t)
            g["speed_mps"] = np.hypot(vx, vy) / px_per_m
            g["vx"], g["vy"] = vx / px_per_m, vy / px_per_m
        else:
            g["speed_mps"] = 0.0
            g["vx"] = g["vy"] = 0.0
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else df.assign(sx=[], sy=[], speed_mps=[], vx=[], vy=[])


def summarize_tracks(df: pd.DataFrame, px_per_m: float, filters: dict) -> pd.DataFrame:
    rows = []
    for tid, g in df.groupby("track_id"):
        x0, y0 = g["sx"].iloc[0], g["sy"].iloc[0]
        disp = np.hypot(g["sx"] - x0, g["sy"] - y0).max() / px_per_m
        path = np.hypot(np.diff(g["sx"]), np.diff(g["sy"])).sum() / px_per_m
        sp = g["speed_mps"]
        moving = sp[sp > 0.5]
        rows.append({
            "track_id": tid, "cls": g["cls"].iloc[0], "start_s": g["time_s"].min(), "end_s": g["time_s"].max(),
            "duration_s": g["time_s"].max() - g["time_s"].min(), "n_rows": len(g),
            "max_disp_m": disp, "path_len_m": path,
            "median_speed_mps": float(sp.median()), "p85_speed_mps": float(sp.quantile(0.85)),
            "p90_speed_mps": float(sp.quantile(0.90)),
            "median_moving_speed_mps": float(moving.median()) if len(moving) else np.nan,
            "mean_box_w": float((g["x2"] - g["x1"]).mean()), "mean_box_h": float((g["y2"] - g["y1"]).mean()),
        })
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    s = s[s["duration_s"] >= filters["min_track_s"]].copy()

    def category(r):
        if r["cls"] == "vehicle":
            return "vehicle_stationary" if r["max_disp_m"] < filters["stationary_vehicle_disp_m"] else "vehicle_moving"
        return "fast_mover" if r["p85_speed_mps"] > filters["fast_pedestrian_p85_mps"] else "pedestrian"

    s["category"] = s.apply(category, axis=1)
    return s


def prepare(df: pd.DataFrame, meta: dict, zones: Zones, params: dict, scale_px_per_m: float | None = None):
    """Full cleaning pipeline. Returns (rows, track_summary, info)."""
    fps_eff = meta["fps"] / meta["vid_stride"]
    df = drop_ignored(df, zones)
    df = majority_class(df)
    if scale_px_per_m:
        scale = {"px_per_m": float(scale_px_per_m), "source": "provided (clip config or shared estimate)"}
    else:
        scale = {**estimate_scale(df, params["calibration"]["car_length_m"]), "source": "median car length"}
    px_per_m = scale["px_per_m"]
    df = smooth_and_speed(df, fps_eff, px_per_m, params["filters"]["smooth_window_s"])
    summ = summarize_tracks(df, px_per_m, params["filters"])
    df = df[df["track_id"].isin(summ["track_id"])].merge(summ[["track_id", "category"]], on="track_id")
    n_proc = int(np.ceil(meta["n_frames"] / meta["vid_stride"]))
    info = {"fps": meta["fps"], "fps_eff": fps_eff, "vid_stride": meta["vid_stride"], "n_frames": meta["n_frames"],
            "n_processed_frames": n_proc, "duration_s": meta["n_frames"] / meta["fps"], "scale": scale,
            "px_per_m": px_per_m}
    return df, summ, info
