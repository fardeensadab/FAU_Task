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


def static_hotspots(df: pd.DataFrame, n_proc_frames: int, cell_px: int = 8, min_frac: float = 0.2,
                    dilate: int = 1, cls: str = "pedestrian") -> np.ndarray:
    """Boolean grid (832/cell x 832/cell) of cells where `cls` detections are present in >= min_frac of all
    processed frames. Real pedestrians don't stay in one 8 px cell for minutes; trash cans, poles, signal
    heads, parked scooters and vendor stands do (the detector confuses them with pedestrians in 2025)."""
    import cv2
    n = FRAME_W // cell_px
    p = df[df["cls"] == cls]
    ix = (p["cx"] // cell_px).astype(int).clip(0, n - 1).to_numpy()
    iy = (p["cy"] // cell_px).astype(int).clip(0, n - 1).to_numpy()
    pres = pd.DataFrame({"f": p["frame"].to_numpy(), "c": iy * n + ix}).drop_duplicates().groupby("c").size()
    m = np.zeros(n * n, np.uint8)
    m[pres.index[(pres / max(1, n_proc_frames) >= min_frac).to_numpy()]] = 1
    m = m.reshape(n, n)
    if dilate:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return m.astype(bool)


def drop_static_hotspots(df: pd.DataFrame, mask: np.ndarray, cell_px: int = 8, cls: str = "pedestrian") -> pd.DataFrame:
    n = mask.shape[0]
    iy = (df["cy"] // cell_px).astype(int).clip(0, n - 1).to_numpy()
    ix = (df["cx"] // cell_px).astype(int).clip(0, n - 1).to_numpy()
    hit = mask[iy, ix] & (df["cls"] == cls).to_numpy()
    return df.loc[~hit].copy()


def junction_box(zones: Zones):
    """The road between the four crosswalks (None if the crosswalks are not named north/south/west/east)."""
    cw = zones.crosswalks
    if not all(k in cw for k in ("north", "south", "west", "east")):
        return None
    from shapely.geometry import box
    return box(cw["west"].bounds[2], cw["north"].bounds[3], cw["east"].bounds[0], cw["south"].bounds[1])


def drop_junction_hotspots(df: pd.DataFrame, zones: Zones, window_s: float, min_frac: float, cell_px: int = 8,
                           dilate: int = 1, cls: str = "pedestrian"):
    """Fixed objects that only appear for part of a long video, inside the junction.

    Nobody stands still in the middle of the junction, but a lit signal head after dark can look like a person
    there. Within each window of window_s seconds, a cell inside the junction holding a `cls` detection in at least
    min_frac of that window's frames is treated as a fixed object for that window."""
    import cv2
    jb = junction_box(zones)
    if jb is None or df.empty:
        return df, None
    n = FRAME_W // cell_px
    win = (df["time_s"] // window_s).astype(int)
    in_box = shapely.contains_xy(jb, df["cx"].to_numpy(), df["cy"].to_numpy()) & (df["cls"] == cls).to_numpy()
    cell = ((df["cy"] // cell_px).astype(int).clip(0, n - 1) * n + (df["cx"] // cell_px).astype(int).clip(0, n - 1)).to_numpy()
    drop = np.zeros(len(df), bool)
    union = np.zeros((n, n), bool)
    for w in np.unique(win):
        in_w = (win == w).to_numpy()
        n_frames = df.loc[in_w, "frame"].nunique()
        sel = in_w & in_box
        if not sel.any():
            continue
        pres = pd.DataFrame({"f": df["frame"].to_numpy()[sel], "c": cell[sel]}).drop_duplicates().groupby("c").size()
        m = np.zeros(n * n, np.uint8)
        m[pres.index[(pres / max(1, n_frames) >= min_frac).to_numpy()]] = 1
        m = m.reshape(n, n)
        if dilate:
            m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
        hit = m.astype(bool).ravel()[cell] & in_w & in_box
        drop |= hit
        union |= m.astype(bool)
    return df.loc[~drop].copy(), union


def clean_detections(df: pd.DataFrame, zones: Zones, params: dict, n_proc_frames: int):
    """Ignore-mask + static-object filter, applied to raw tracker rows. Returns (df, hotspot_mask or None)."""
    df = drop_ignored(df, zones)
    sf = params.get("static_filter", {})
    if not sf.get("enabled", True):
        return df, None
    mask = static_hotspots(df, n_proc_frames, sf.get("cell_px", 8), sf.get("min_frac", 0.2), sf.get("dilate", 1))
    df = drop_static_hotspots(df, mask, sf.get("cell_px", 8))
    if sf.get("junction_window_s"):          # off by default; set per clip for long videos (see full2025.yaml)
        df, jmask = drop_junction_hotspots(df, zones, sf["junction_window_s"], sf.get("junction_min_frac", 0.05),
                                           sf.get("cell_px", 8), sf.get("dilate", 1))
        if jmask is not None:
            mask = mask | jmask
    return df, mask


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
    lens = pd.concat([vehicle_lengths_px(majority_class(drop_ignored(d, z))) for d, z in zip(raw_dfs, zones_list)])  # vehicles only: static filter not needed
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


def stitch_tracks(df: pd.DataFrame, fps_eff: float, px_per_m: float, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Join broken tracks: when track A ends and track B (same class) starts within max_gap_s, close to where A
    was heading, B is relabelled as A. Fixes IDs lost under trees, poles, signal heads and in crowds.
    Conservative: a match must lie within radius (+ growth per second of gap) of A's predicted position,
    B must start after A ends (no overlap), and each end/start is used once (greedy by distance)."""
    if not cfg.get("enabled", True) or df.empty:
        return df, {"merges": 0}
    stride_f = 1 / fps_eff
    max_gap = cfg.get("max_gap_s", 2.0)
    rows = []
    g = df.sort_values("frame").groupby("track_id")
    for tid, t in g:
        n = len(t)
        k = min(n, max(3, int(round(fps_eff))))  # last/first ~1 s
        tail, head = t.iloc[-k:], t.iloc[:k]
        if n >= 5:
            dt = (tail["time_s"].iloc[-1] - tail["time_s"].iloc[0]) or stride_f
            vx = (tail["cx"].iloc[-1] - tail["cx"].iloc[0]) / dt
            vy = (tail["cy"].iloc[-1] - tail["cy"].iloc[0]) / dt
        else:
            vx = vy = 0.0
        rows.append({"tid": tid, "cls": t["cls"].iloc[0], "t_end": t["time_s"].iloc[-1], "t_start": t["time_s"].iloc[0],
                     "ex": tail["cx"].iloc[-3:].median(), "ey": tail["cy"].iloc[-3:].median(),
                     "sx": head["cx"].iloc[:3].median(), "sy": head["cy"].iloc[:3].median(), "vx": vx, "vy": vy})
    T = pd.DataFrame(rows)
    cands = []
    for cls, sub in T.groupby("cls"):
        r0 = (cfg.get("radius_ped_m", 1.2) if cls == "pedestrian" else cfg.get("radius_veh_m", 3.0)) * px_per_m
        grow = cfg.get("radius_growth_m_per_s", 0.75) * px_per_m
        ends = sub[["tid", "t_end", "ex", "ey", "vx", "vy"]].to_numpy()
        starts = sub[["tid", "t_start", "sx", "sy"]].to_numpy()
        for tid_a, te, ex, ey, vx, vy in ends:
            gap = starts[:, 1] - te
            ok = (gap > 0) & (gap <= max_gap) & (starts[:, 0] != tid_a)
            if not ok.any():
                continue
            s_ok, gap_ok = starts[ok], gap[ok]
            px, py = ex + vx * gap_ok, ey + vy * gap_ok
            d = np.hypot(s_ok[:, 2] - px, s_ok[:, 3] - py)
            within = d <= r0 + grow * gap_ok
            for (tid_b, *_), dist, gp in zip(s_ok[within], d[within], gap_ok[within]):
                cands.append((dist / px_per_m + 0.5 * gp, tid_a, tid_b))
    cands.sort()
    used_end, used_start, parent = set(), set(), {}
    for _, a, b in cands:
        if a in used_end or b in used_start:
            continue
        used_end.add(a); used_start.add(b); parent[b] = a

    def root(x):
        while x in parent:
            x = parent[x]
        return x

    out = df.copy()
    out["track_id_raw"] = out["track_id"]
    out["track_id"] = out["track_id"].map(lambda x: root(x))
    by_cls = T.set_index("tid").loc[list(parent.keys()), "cls"].value_counts().to_dict() if parent else {}
    return out, {"merges": len(parent), "merges_by_class": {k: int(v) for k, v in by_cls.items()},
                 "tracks_before": int(df["track_id"].nunique()), "tracks_after": int(out["track_id"].nunique())}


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
    n_proc = int(np.ceil(meta["n_frames"] / meta["vid_stride"]))
    n_raw_ped = int((df["cls"] == "pedestrian").sum())
    df, hotspots = clean_detections(df, zones, params, n_proc)
    n_removed = n_raw_ped - int((df["cls"] == "pedestrian").sum())
    df = majority_class(df)
    if scale_px_per_m:
        scale = {"px_per_m": float(scale_px_per_m), "source": "provided (clip config or shared estimate)"}
    else:
        scale = {**estimate_scale(df, params["calibration"]["car_length_m"]), "source": "median car length"}
    px_per_m = scale["px_per_m"]
    df, stitch = stitch_tracks(df, fps_eff, px_per_m, params.get("stitching", {}))
    df = majority_class(df)  # merged tracks: re-vote the class
    df = smooth_and_speed(df, fps_eff, px_per_m, params["filters"]["smooth_window_s"])
    summ = summarize_tracks(df, px_per_m, params["filters"])
    df = df[df["track_id"].isin(summ["track_id"])].merge(summ[["track_id", "category"]], on="track_id")
    info = {"fps": meta["fps"], "fps_eff": fps_eff, "vid_stride": meta["vid_stride"], "n_frames": meta["n_frames"],
            "n_processed_frames": n_proc, "duration_s": meta["n_frames"] / meta["fps"], "scale": scale,
            "px_per_m": px_per_m,
            "stitching": stitch,
            "static_filter": {"cells_flagged": int(hotspots.sum()) if hotspots is not None else 0,
                              "ped_rows_removed": n_removed,
                              "ped_rows_removed_pct": round(100 * n_removed / max(1, n_raw_ped), 1)},
            "_hotspot_mask": hotspots}
    return df, summ, info
