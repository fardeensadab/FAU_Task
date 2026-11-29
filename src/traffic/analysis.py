"""Behaviour metrics: counts, density, speed, trajectories/OD, crosswalk use, waiting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from .config import Zones

PED = "pedestrian"
VEH = "vehicle_moving"


def _in(geom, df):
    return shapely.contains_xy(geom, df["sx"].to_numpy(), df["sy"].to_numpy())


# ---------------------------------------------------------------- 1. counts
def counts(summ: pd.DataFrame, info: dict) -> dict:
    minutes = info["duration_s"] / 60
    cat = summ["category"].value_counts().to_dict()
    out = {"duration_min": round(minutes, 2)}
    for c in ["pedestrian", "fast_mover", "vehicle_moving", "vehicle_stationary"]:
        n = int(cat.get(c, 0))
        out[f"n_{c}"] = n
        out[f"{c}_per_min"] = round(n / minutes, 2)
    return out


def counts_per_minute(summ: pd.DataFrame) -> pd.DataFrame:
    s = summ.copy()
    s["minute"] = (s["start_s"] // 60).astype(int)
    return s.pivot_table(index="minute", columns="category", values="track_id", aggfunc="count", fill_value=0)


# ---------------------------------------------------------------- 2. density
def density(df: pd.DataFrame, zones: Zones, info: dict, params: dict) -> tuple[dict, pd.DataFrame]:
    ppm = info["px_per_m"]
    band = zones.sidewalk_band(params["zones"]["sidewalk_band_m"] * ppm)
    cw = zones.crosswalk_union.intersection(zones.valid)
    road_only = zones.road.intersection(zones.valid).difference(zones.crosswalk_union)
    areas_m2 = {"sidewalk_band": band.area / ppm**2, "crosswalks": cw.area / ppm**2,
                "road_excl_crosswalks": road_only.area / ppm**2, "road_total": zones.road.intersection(zones.valid).area / ppm**2}

    peds = df[df["category"] == PED]
    veh = df[df["category"].isin(["vehicle_moving", "vehicle_stationary"])]
    frames = pd.Index(np.arange(info["n_processed_frames"]) * info["vid_stride"], name="frame")

    def per_frame(sub, geom):
        if sub.empty:
            return pd.Series(0, index=frames)
        return sub[_in(geom, sub)].groupby("frame").size().reindex(frames, fill_value=0)

    ts = pd.DataFrame({
        "ped_sidewalk": per_frame(peds, band),
        "ped_crosswalk": per_frame(peds, cw),
        "ped_total": peds.groupby("frame").size().reindex(frames, fill_value=0),
        "veh_road": per_frame(veh, zones.road),
        "veh_moving_road": per_frame(df[df["category"] == VEH], zones.road),
    })
    ts["time_s"] = ts.index / info["fps"]
    out = {"areas_m2": {k: round(v, 1) for k, v in areas_m2.items()}}
    for col, area in [("ped_sidewalk", areas_m2["sidewalk_band"]), ("ped_crosswalk", areas_m2["crosswalks"]),
                      ("veh_road", areas_m2["road_total"]), ("veh_moving_road", areas_m2["road_total"])]:
        out[col] = {"mean_count": round(ts[col].mean(), 2), "p95_count": float(ts[col].quantile(0.95)),
                    "max_count": int(ts[col].max()),
                    "density_per_100m2": round(100 * ts[col].mean() / area, 3)}
    out["ped_total_mean"] = round(ts["ped_total"].mean(), 2)
    return out, ts


# ---------------------------------------------------------------- 3. speed & trajectories
def speeds(summ: pd.DataFrame) -> dict:
    p = summ[summ["category"] == PED]["median_moving_speed_mps"].dropna()
    v = summ[summ["category"] == VEH]
    out = {}
    for name, s in [("ped_walking_speed_mps", p), ("veh_median_speed_mps", v["median_moving_speed_mps"].dropna()),
                    ("veh_p90_speed_mps", v["p90_speed_mps"].dropna())]:
        out[name] = {"n": int(len(s)), "median": round(float(s.median()), 2) if len(s) else None,
                     "mean": round(float(s.mean()), 2) if len(s) else None,
                     "p25": round(float(s.quantile(.25)), 2) if len(s) else None,
                     "p75": round(float(s.quantile(.75)), 2) if len(s) else None}
    out["veh_median_speed_kmh"] = round(out["veh_median_speed_mps"]["median"] * 3.6, 1) if len(v) else None
    return out


def _arm(x, y, cx, cy):
    ang = np.degrees(np.arctan2(-(y - cy), x - cx)) % 360  # 0 = east, 90 = north (image y points down)
    return np.select([(ang >= 45) & (ang < 135), (ang >= 135) & (ang < 225), (ang >= 225) & (ang < 315)],
                     ["N", "W", "S"], "E")


def vehicle_od(df: pd.DataFrame, zones: Zones, min_radius_px: float = 200) -> pd.DataFrame:
    """Origin-destination of moving vehicles by the arm they enter from and leave by."""
    c = zones.center
    rows = []
    for tid, g in df[df["category"] == VEH].groupby("track_id"):
        g = g.sort_values("frame")
        x0, y0, x1, y1 = g["sx"].iloc[0], g["sy"].iloc[0], g["sx"].iloc[-1], g["sy"].iloc[-1]
        if np.hypot(x0 - c.x, y0 - c.y) < min_radius_px or np.hypot(x1 - c.x, y1 - c.y) < min_radius_px:
            continue  # only tracks that start and end near the frame edges (full traversals)
        o, d = _arm(np.array([x0]), np.array([y0]), c.x, c.y)[0], _arm(np.array([x1]), np.array([y1]), c.x, c.y)[0]
        if o != d:
            rows.append((o, d))
    od = pd.DataFrame(rows, columns=["from", "to"])
    if od.empty:
        return pd.DataFrame()
    return od.pivot_table(index="from", columns="to", aggfunc="size", fill_value=0)


# ---------------------------------------------------------------- 4. outside crosswalks + crosswalk usage
def crossing_behaviour(df: pd.DataFrame, zones: Zones, info: dict, params: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    ppm, dt = info["px_per_m"], 1 / info["fps_eff"]
    peds = df[df["category"] == PED].copy()
    outside_geom = zones.road_outside_crosswalks(params["zones"]["crosswalk_tolerance_m"] * ppm,
                                                params["zones"].get("curb_tolerance_m", 0) * ppm)
    on_road_geom = zones.road.union(zones.crosswalk_union).intersection(zones.valid)
    peds["on_road"] = _in(on_road_geom, peds)
    peds["outside"] = _in(outside_geom, peds)
    per = peds.groupby("track_id").agg(t_road=("on_road", "sum"), t_out=("outside", "sum"))
    per[["t_road", "t_out"]] *= dt
    crossers = per[per["t_road"] >= params["behaviour"]["crossing_min_s"]]
    outside = crossers[crossers["t_out"] >= params["behaviour"]["outside_min_s"]]
    out = {"n_ped_tracks": int(peds["track_id"].nunique()), "n_crossing_tracks": int(len(crossers)),
           "n_outside_crosswalk": int(len(outside)),
           "pct_outside_crosswalk": round(100 * len(outside) / len(crossers), 1) if len(crossers) else None}
    return out, peds[peds["outside"]], per


def crosswalk_usage(df: pd.DataFrame, zones: Zones, info: dict, params: dict, n_bins: int = 10) -> dict:
    """For each crosswalk: how pedestrians spread across its width, and the share of unused cells."""
    ppm = info["px_per_m"]
    cell = params["heatmap"]["crosswalk_cell_m"] * ppm
    peds = df[df["category"] == PED]
    res = {}
    for name, poly in zones.crosswalks.items():
        x0, y0, x1, y1 = poly.bounds
        sub = peds[_in(poly, peds)]
        horizontal = (x1 - x0) >= (y1 - y0)  # long axis = walking direction
        # lateral coordinate: across the crosswalk width, 0 = top/left edge, 1 = bottom/right edge
        lat = (sub["sy"] - y0) / (y1 - y0) if horizontal else (sub["sx"] - x0) / (x1 - x0)
        nx, ny = max(1, int((x1 - x0) / cell)), max(1, int((y1 - y0) / cell))
        ix = np.clip(((sub["sx"] - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((sub["sy"] - y0) / cell).astype(int), 0, ny - 1)
        visits = np.zeros((ny, nx), int)
        for (a, b) in set(zip(sub["track_id"], iy * nx + ix)):  # unique track visits per cell
            visits[b // nx, b % nx] += 1
        lat_hist = np.histogram(lat, bins=n_bins, range=(0, 1))[0]
        share = lat_hist / lat_hist.sum() if lat_hist.sum() else lat_hist.astype(float)
        res[name] = {
            "n_tracks": int(sub["track_id"].nunique()),
            "lateral_share": [round(float(s), 3) for s in share],
            "pct_cells_unused": round(100 * float((visits == 0).mean()), 1),
            "pct_cells_rare": round(100 * float((visits < max(1, 0.1 * visits.mean())).mean()), 1),
            "horizontal": bool(horizontal), "grid": visits.tolist(), "bounds": [x0, y0, x1, y1],
        }
    return res


# ---------------------------------------------------------------- 5. waiting
def waiting(df: pd.DataFrame, zones: Zones, info: dict, params: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    ppm, dt = info["px_per_m"], 1 / info["fps_eff"]
    b = params["behaviour"]
    wz = zones.waiting_zone(params["zones"]["waiting_zone_m"] * ppm, params["zones"]["sidewalk_band_m"] * ppm)
    peds = df[df["category"] == PED].copy()
    peds["in_wz"] = _in(wz, peds)
    peds["in_cw"] = _in(zones.crosswalk_union, peds)
    peds["still"] = peds["speed_mps"] < b["wait_speed_mps"]
    episodes = []
    for tid, g in peds.sort_values("frame").groupby("track_id"):
        w = (g["in_wz"] & g["still"]).to_numpy()
        t = g["time_s"].to_numpy()
        cw = g["in_cw"].to_numpy()
        i = 0
        while i < len(w):
            if not w[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(w) and (w[j + 1] or (j + 2 < len(w) and w[j + 2] and t[j + 2] - t[j] <= 0.6)):
                j += 1
            dur = t[j] - t[i] + dt
            if dur >= b["wait_min_s"]:
                after = (t > t[j]) & (t <= t[j] + b["wait_to_cross_s"]) & cw
                episodes.append({"track_id": tid, "start_s": t[i], "end_s": t[j], "wait_s": dur,
                                 "x": float(g["sx"].iloc[i:j + 1].mean()), "y": float(g["sy"].iloc[i:j + 1].mean()),
                                 "then_crossed": bool(after.any()),
                                 "censored": bool(i == 0)})  # wait already in progress when track started
            i = j + 1
    ep = pd.DataFrame(episodes, columns=["track_id", "start_s", "end_s", "wait_s", "x", "y", "then_crossed", "censored"])
    crossed = ep[ep["then_crossed"]] if not ep.empty else ep

    def stats(s):
        return {"n": int(len(s)), "median_s": round(float(s.median()), 1) if len(s) else None,
                "mean_s": round(float(s.mean()), 1) if len(s) else None,
                "p75_s": round(float(s.quantile(.75)), 1) if len(s) else None,
                "max_s": round(float(s.max()), 1) if len(s) else None}

    out = {"waits_then_crossed": stats(crossed["wait_s"]) if len(crossed) else stats(pd.Series(dtype=float)),
           "all_curb_waits": stats(ep["wait_s"]) if len(ep) else stats(pd.Series(dtype=float)),
           "waiting_zone_area_m2": round(wz.area / ppm**2, 1)}
    still_pts = peds[peds["still"] & _in(zones.sidewalk_band(params["zones"]["sidewalk_band_m"] * ppm), peds)]
    return out, ep, still_pts
