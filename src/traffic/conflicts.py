"""Near-miss (traffic conflict) detection and accident anticipation.

Ground truth ("answer key", uses the full smoothed tracks):
  * TTC  time-to-collision of two bounding boxes moving at constant velocity
  * PET  post-encroachment time: gap between one object leaving a spot and the other arriving
Anticipation (causal: only the last ~1 s of each track is used):
  * constant-velocity fit, Kalman filter, and a learned classifier on pair features
  * evaluated against the ground-truth near-misses: recall, precision, lead time, false alarms/min

Units: metres, seconds. Each road user is a footprint of 5 overlapping circles along its direction of travel
(length L, width W): a car is ~4.6 x 1.9 m, a pedestrian a single ~0.6 m circle. This avoids the inflated
axis-aligned boxes of turning vehicles, which would otherwise "touch" neighbouring cars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

PV, CV_, VV = "pedestrian-vehicle", "cyclist-vehicle", "vehicle-vehicle"


# --------------------------------------------------------------------------- geometry
N_CIRCLES = 5
_OFF = np.linspace(-1, 1, N_CIRCLES)


def footprint_gap(ax, ay, ahx, ahy, aL, aW, bx, by, bhx, bhy, bL, bW):
    """Edge-to-edge distance between two oriented footprints (negative = overlapping). Vectorised over pairs.
    (ahx, ahy) = unit heading of A, L/W = length/width in metres."""
    oa = _OFF[:, None] * ((aL - aW) / 2)[None, ...] if np.ndim(aL) else _OFF[:, None] * ((aL - aW) / 2)
    ob = _OFF[:, None] * ((bL - bW) / 2)[None, ...] if np.ndim(bL) else _OFF[:, None] * ((bL - bW) / 2)
    acx, acy = ax + oa * ahx, ay + oa * ahy            # (5, n)
    bcx, bcy = bx + ob * bhx, by + ob * bhy
    d = np.hypot(acx[:, None] - bcx[None, :], acy[:, None] - bcy[None, :])   # (5, 5, n)
    return d.min(axis=(0, 1)) - (aW + bW) / 2


def predict_gaps(ax, ay, avx, avy, ahx, ahy, aL, aW, bx, by, bvx, bvy, bhx, bhy, bL, bW, taus):
    """Gap at each future time tau if both keep their velocity and heading. Returns (len(taus), n)."""
    return np.stack([footprint_gap(ax + avx * t, ay + avy * t, ahx, ahy, aL, aW,
                                   bx + bvx * t, by + bvy * t, bhx, bhy, bL, bW) for t in taus])


def ttc_from_gaps(gaps, taus):
    """First time the gap closes (<= 0), only for pairs that are apart now; inf otherwise."""
    hit = gaps <= 0
    first = np.where(hit.any(axis=0), taus[np.argmax(hit, axis=0)], np.inf)
    return np.where(gaps[0] > 0, first, np.inf)


def box_ttc(rx, ry, ux, uy, sx, sy, horizon=np.inf):
    """Time until two axis-aligned boxes first overlap, if both keep their velocity.
    r = centre_b - centre_a, u = vel_b - vel_a, s = half-width sums. 0 if already overlapping, inf if never."""
    def interval(r, u, s):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-s - r) / u, (s - r) / u
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        still, inside = np.abs(u) < 1e-6, np.abs(r) <= s
        lo = np.where(still, np.where(inside, -np.inf, np.inf), lo)
        hi = np.where(still, np.where(inside, np.inf, -np.inf), hi)
        return lo, hi
    lox, hix = interval(rx, ux, sx)
    loy, hiy = interval(ry, uy, sy)
    lo, hi = np.maximum(lox, loy), np.minimum(hix, hiy)
    start = np.maximum(lo, 0)
    ttc = np.where((hi >= start) & (hi >= 0), start, np.inf)
    return np.where(ttc <= horizon, ttc, np.inf)


def box_gap(rx, ry, sx, sy):
    """Edge-to-edge distance between two axis-aligned boxes (0 if overlapping)."""
    return np.hypot(np.maximum(0, np.abs(rx) - sx), np.maximum(0, np.abs(ry) - sy))


def angle_deg(ax, ay, bx, by):
    na, nb = np.hypot(ax, ay), np.hypot(bx, by)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (ax * bx + ay * by) / (na * nb)
    return np.degrees(np.arccos(np.clip(np.nan_to_num(c, nan=1.0), -1, 1)))


# --------------------------------------------------------------------------- object table
def object_table(df: pd.DataFrame, zones, info: dict, cfg: dict) -> pd.DataFrame:
    """Rows of road users with metric positions/velocities, causal box sizes and role flags."""
    ppm = info["px_per_m"]
    vru_cats = cfg["objects"]["vru"]
    d = df[df["category"].isin(vru_cats + ["vehicle_moving"])].copy()
    # boxes cut by the frame edge give wrong centres, sizes and speeds (e.g. a bus entering the picture): drop them
    e = cfg["objects"].get("edge_margin_px", 6)
    d = d[(d["x1"] > e) & (d["y1"] > e) & (d["x2"] < 832 - e) & (d["y2"] < 832 - e)]
    d = d.sort_values(["track_id", "frame"])
    d["role"] = np.where(d["category"] == "vehicle_moving", "veh", "vru")
    d["x"], d["y"] = d["sx"] / ppm, d["sy"] / ppm
    d["rx_m"], d["ry_m"] = d["cx"] / ppm, d["cy"] / ppm               # raw (unsmoothed) centre, for causal models
    d["hw"] = (d["x2"] - d["x1"]) / 2 / ppm
    d["hh"] = (d["y2"] - d["y1"]) / 2 / ppm
    g = d.groupby("track_id")
    d["hw_c"] = g["hw"].transform(lambda s: s.rolling(15, min_periods=1).median())  # causal box size
    d["hh_c"] = g["hh"].transform(lambda s: s.rolling(15, min_periods=1).median())
    d["hw_m"] = g["hw"].transform("median")                                       # full-track size (ground truth)
    d["hh_m"] = g["hh"].transform("median")
    # heading: long axis of the box for clearly elongated vehicles, else direction of travel, else last known
    d = _heading(d, "vx", "vy", "hx", "hy")
    sp = np.hypot(d["vx"], d["vy"])
    # size: from frames where the box is axis-aligned with the motion (straight driving), else whole box
    long_, short_ = 2 * np.maximum(d["hw"], d["hh"]), 2 * np.minimum(d["hw"], d["hh"])
    straight = (sp > 2.0) & ((np.abs(d["hx"]) > 0.97) | (np.abs(d["hy"]) > 0.97))
    d["_L"], d["_W"] = long_.where(straight), short_.where(straight)
    g = d.groupby("track_id")
    Lc = g["_L"].transform(lambda v: v.expanding().median()).fillna(long_)   # causal
    Wc = g["_W"].transform(lambda v: v.expanding().median()).fillna(short_)
    Lm = g["_L"].transform("median").fillna(long_.groupby(d["track_id"]).transform("median"))
    Wm = g["_W"].transform("median").fillna(short_.groupby(d["track_id"]).transform("median"))
    veh = d["role"] == "veh"
    cyc = d["category"] == "fast_mover"
    sz = cfg["objects"].get("sizes", {})
    for out, L, W in [("c", Lc, Wc), ("m", Lm, Wm)]:
        # Boxes include shadows and the lean of tall vehicles, so use standard widths and a slightly shortened length.
        Lv = (L * sz.get("vehicle_length_factor", 0.92)).clip(3.5, 13.0)
        Wv = np.where(Lv >= 7.0, sz.get("large_vehicle_width_m", 2.5), sz.get("car_width_m", 1.85))
        ped = sz.get("pedestrian_diameter_m", 0.5)
        d[f"L_{out}"] = np.where(veh, Lv, np.where(cyc, sz.get("cyclist_length_m", 1.8), ped))
        d[f"W_{out}"] = np.where(veh, Wv, np.where(cyc, sz.get("cyclist_width_m", 0.6), ped))
    d = d.drop(columns=["_L", "_W"])
    road_buf = zones.road.union(zones.crosswalk_union).buffer(cfg["objects"]["vru_road_buffer_m"] * ppm)
    near_road = zones.road.union(zones.crosswalk_union).buffer(3.0 * ppm)
    xy = (d["sx"].to_numpy(), d["sy"].to_numpy())
    d["on_road"] = shapely.contains_xy(road_buf, *xy)
    d["near_road"] = shapely.contains_xy(near_road, *xy)
    d["on_crosswalk"] = shapely.contains_xy(zones.crosswalk_union, *xy)
    return d.reset_index(drop=True)


def _pair_type(cat_a):
    return np.where(cat_a == "fast_mover", CV_, PV)


# --------------------------------------------------------------------------- ground truth: TTC per frame
GT_COLS = ["frame", "time_s", "track_id", "category", "x", "y", "vx", "vy", "speed_mps", "hx", "hy", "L_m", "W_m",
           "on_road", "role"]


def _arr(f, cols):
    return {c: f[c].to_numpy() for c in cols}


def ttc_conflicts(obj: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per frame: pairs whose footprints would touch within ttc_conflict_s at constant velocity (and are apart now)."""
    gt = cfg["ground_truth"]
    vmin = cfg["objects"]["vehicle_min_speed_mps"]
    taus = np.arange(0, gt["ttc_conflict_s"] + 1e-9, 0.05)
    rows = []
    for frame, f in obj[GT_COLS].groupby("frame", sort=True):
        t = float(f["time_s"].iloc[0])
        vru = f[(f["role"] == "vru") & f["on_road"]]
        veh = f[f["role"] == "veh"]
        for kind in ("pv", "vv"):
            if kind == "pv":
                if not (len(vru) and len(veh)):
                    continue
                A, B = _arr(vru, GT_COLS), _arr(veh, GT_COLS)
                i, j = (m.ravel() for m in np.meshgrid(np.arange(len(vru)), np.arange(len(veh)), indexing="ij"))
            else:
                if len(veh) < 2:
                    continue
                A = B = _arr(veh, GT_COLS)
                i, j = np.triu_indices(len(veh), 1)
            a = {c: v[i] for c, v in A.items()}
            b = {c: v[j] for c, v in B.items()}
            rx, ry = b["x"] - a["x"], b["y"] - a["y"]
            near = np.hypot(rx, ry) <= 25
            if not near.any():
                continue
            a = {c: v[near] for c, v in a.items()}; b = {c: v[near] for c, v in b.items()}
            rx, ry = rx[near], ry[near]
            ux, uy = b["vx"] - a["vx"], b["vy"] - a["vy"]
            closing = -(rx * ux + ry * uy) / np.maximum(np.hypot(rx, ry), 1e-6)
            gaps = predict_gaps(a["x"], a["y"], a["vx"], a["vy"], a["hx"], a["hy"], a["L_m"], a["W_m"],
                                b["x"], b["y"], b["vx"], b["vy"], b["hx"], b["hy"], b["L_m"], b["W_m"], taus)
            ttc = ttc_from_gaps(gaps, taus)
            if kind == "pv":
                ok = np.isfinite(ttc) & (b["speed_mps"] >= vmin)
                ptype = _pair_type(a["category"])
            else:
                ok = np.isfinite(ttc) & (np.maximum(a["speed_mps"], b["speed_mps"]) >= vmin) & \
                     (closing >= gt["vv_min_rel_speed_mps"])
                ptype = np.full(len(ttc), VV, dtype=object)
            for k in np.nonzero(ok)[0]:
                rows.append((frame, t, a["track_id"][k], b["track_id"][k], ptype[k], ttc[k],
                             (a["x"][k] + b["x"][k]) / 2, (a["y"][k] + b["y"][k]) / 2, a["speed_mps"][k],
                             b["speed_mps"][k], angle_deg(a["vx"][k], a["vy"][k], b["vx"][k], b["vy"][k]),
                             gaps[0, k]))
    return pd.DataFrame(rows, columns=["frame", "time_s", "id_a", "id_b", "pair_type", "ttc_s", "x", "y",
                                       "speed_a", "speed_b", "angle_deg", "gap_now_m"])


# --------------------------------------------------------------------------- ground truth: PET
def pet_conflicts(obj: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Smallest time gap between two objects occupying the same ground (footprints overlap at their own times)."""
    gt = cfg["ground_truth"]
    vmin = cfg["objects"]["vehicle_min_speed_mps"]
    cell, tmax = gt["pet_cell_m"], gt["pet_max_s"]
    keep = ["track_id", "time_s", "frame", "x", "y", "hx", "hy", "L_m", "W_m", "vx", "vy", "speed_mps", "category"]
    A = obj[(obj["role"] == "vru") & obj["on_road"]][keep].copy()
    V = obj[(obj["role"] == "veh") & (obj["speed_mps"] >= vmin)][keep].copy()
    for t in (A, V):
        t["cx_"] = np.floor(t["x"] / cell).astype(int)
        t["cy_"] = np.floor(t["y"] / cell).astype(int)
        t["tb"] = np.floor(t["time_s"] / tmax).astype(int)

    def expand(t):
        parts = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for db in (-1, 0, 1):
                    p = t.copy()
                    p["cx_"] += dx; p["cy_"] += dy; p["tb"] += db
                    parts.append(p)
        return pd.concat(parts, ignore_index=True)

    out = []
    # pedestrian/cyclist - vehicle
    if len(A) and len(V):
        m = A.merge(expand(V), on=["cx_", "cy_", "tb"], suffixes=("_a", "_b"))
        out.append(_pet_from_merge(m, tmax, gt["pet_conflict_s"], vv=False, min_angle=0))
    # vehicle - vehicle (crossing / turning paths only; car-following is not a PET conflict)
    if len(V) > 1:
        m = V.merge(expand(V), on=["cx_", "cy_", "tb"], suffixes=("_a", "_b"))
        m = m[m["track_id_a"] < m["track_id_b"]]
        out.append(_pet_from_merge(m, tmax, gt["pet_conflict_s"], vv=True, min_angle=gt["vv_crossing_angle_deg"]))
    out = [o for o in out if len(o)]
    if not out:
        return pd.DataFrame(columns=["id_a", "id_b", "pair_type", "pet_s", "time_s", "frame", "x", "y", "first"])
    return pd.concat(out, ignore_index=True)


def _pet_from_merge(m, tmax, pet_thr, vv, min_angle):
    if m.empty:
        return m
    m = m[(m["track_id_a"] != m["track_id_b"])]
    dt = (m["time_s_b"] - m["time_s_a"]).abs()
    m = m[(dt <= tmax) & (dt > 0.1)].assign(dt=dt[(dt <= tmax) & (dt > 0.1)])   # simultaneous overlap = TTC case
    if m.empty:
        return m
    g = footprint_gap(*(m[c + "_a"].to_numpy() for c in ("x", "y", "hx", "hy", "L_m", "W_m")),
                      *(m[c + "_b"].to_numpy() for c in ("x", "y", "hx", "hy", "L_m", "W_m")))
    m = m[g <= 0]
    if vv and len(m):
        ang = angle_deg(m["vx_a"], m["vy_a"], m["vx_b"], m["vy_b"])
        m = m[ang >= min_angle]
    if m.empty:
        return m
    best = m.loc[m.groupby(["track_id_a", "track_id_b"])["dt"].idxmin()]
    best = best[best["dt"] <= pet_thr]
    later_a = best["time_s_a"] >= best["time_s_b"]
    res = pd.DataFrame({
        "id_a": best["track_id_a"].to_numpy(), "id_b": best["track_id_b"].to_numpy(),
        "pair_type": VV if vv else _pair_type(best["category_a"].to_numpy()),
        "pet_s": best["dt"].to_numpy(),
        "time_s": np.where(later_a, best["time_s_a"], best["time_s_b"]),
        "frame": np.where(later_a, best["frame_a"], best["frame_b"]),
        "x": ((best["x_a"] + best["x_b"]) / 2).to_numpy(), "y": ((best["y_a"] + best["y_b"]) / 2).to_numpy(),
        "first": np.where(later_a, "b", "a"),
    })
    return res


# --------------------------------------------------------------------------- events
def build_events(obj: pd.DataFrame, ttc_rows: pd.DataFrame, pet_rows: pd.DataFrame, cfg: dict, clip: str,
                 fps: float) -> pd.DataFrame:
    """Merge per-frame TTC detections and PET detections of the same pair into near-miss events."""
    gt = cfg["ground_truth"]
    gap = gt["merge_gap_s"]
    det = []
    if len(ttc_rows):
        for (a, b), g in ttc_rows.sort_values("time_s").groupby(["id_a", "id_b"]):
            run = (g["time_s"].diff() > 0.5).cumsum()
            for _, r in g.groupby(run):
                k = r["ttc_s"].idxmin()
                det.append({"id_a": a, "id_b": b, "pair_type": r.at[k, "pair_type"], "time_s": r.at[k, "time_s"],
                            "frame": r.at[k, "frame"], "t_start": r["time_s"].min(), "t_end": r["time_s"].max(),
                            "min_ttc_s": r.at[k, "ttc_s"], "pet_s": np.nan, "x": r.at[k, "x"], "y": r.at[k, "y"],
                            "speed_a": r.at[k, "speed_a"], "speed_b": r.at[k, "speed_b"], "angle_deg": r.at[k, "angle_deg"]})
    for r in pet_rows.itertuples():
        det.append({"id_a": r.id_a, "id_b": r.id_b, "pair_type": r.pair_type, "time_s": r.time_s, "frame": r.frame,
                    "t_start": r.time_s, "t_end": r.time_s, "min_ttc_s": np.nan, "pet_s": r.pet_s, "x": r.x, "y": r.y,
                    "speed_a": np.nan, "speed_b": np.nan, "angle_deg": np.nan})
    if not det:
        return pd.DataFrame()
    d = pd.DataFrame(det).sort_values(["id_a", "id_b", "time_s"])
    ev = []
    for (a, b), g in d.groupby(["id_a", "id_b"]):
        grp = (g["time_s"].diff() > gap).cumsum()
        for _, r in g.groupby(grp):
            has_ttc = r["min_ttc_s"].notna().any()
            k = r["min_ttc_s"].idxmin() if has_ttc else r["pet_s"].idxmin()
            e = r.loc[k].to_dict()
            e["min_ttc_s"] = r["min_ttc_s"].min()
            e["pet_s"] = r["pet_s"].min()
            e["t_start"], e["t_end"] = r["t_start"].min(), r["t_end"].max()
            e["measure_hint"] = "TTC" if has_ttc else "PET"
            ev.append(e)
    ev = pd.DataFrame(ev)
    # actual closest approach (its time becomes the event time), and speeds there, from the tracks
    ev["t_detected"] = ev["time_s"]
    mins, sa, sb, ang, tclose, fclose = [], [], [], [], [], []
    for e in ev.itertuples():
        lo, hi = e.t_start - 1.0, e.t_end + 3.0
        A = obj[(obj["track_id"] == e.id_a) & obj["time_s"].between(lo, hi)].set_index("frame")
        B = obj[(obj["track_id"] == e.id_b) & obj["time_s"].between(lo, hi)].set_index("frame")
        common = A.index.intersection(B.index)
        if len(common):
            A, B = A.loc[common], B.loc[common]
            gp = footprint_gap(*(A[c].to_numpy() for c in ("x", "y", "hx", "hy", "L_m", "W_m")),
                               *(B[c].to_numpy() for c in ("x", "y", "hx", "hy", "L_m", "W_m")))
            j = int(np.argmin(gp))
            if e.measure_hint == "PET":        # PET: the moment the second road user reaches the shared spot
                j = int(np.argmin(np.abs(A["time_s"].to_numpy() - e.time_s)))
            mins.append(float(max(gp.min(), 0)))
            tclose.append(float(A["time_s"].iloc[j])); fclose.append(int(common[j]))
            sa.append(float(A["speed_mps"].iloc[j])); sb.append(float(B["speed_mps"].iloc[j]))
            ang.append(float(angle_deg(A["vx"].iloc[j], A["vy"].iloc[j], B["vx"].iloc[j], B["vy"].iloc[j])))
        else:
            mins.append(np.nan); sa.append(e.speed_a); sb.append(e.speed_b); ang.append(e.angle_deg)
            tclose.append(e.time_s); fclose.append(int(e.frame))
    ev["min_gap_m"], ev["speed_a"], ev["speed_b"], ev["angle_deg"] = mins, sa, sb, ang
    ev["time_s"], ev["frame"] = tclose, fclose
    ev = ev.drop(columns=["measure_hint"])
    sev = np.fmin(ev["min_ttc_s"].fillna(np.inf), ev["pet_s"].fillna(np.inf))
    ev["severity_s"] = sev
    ev["severity"] = np.where((ev["min_ttc_s"] <= gt["ttc_serious_s"]) | (ev["pet_s"] <= gt["pet_serious_s"]),
                              "serious", "conflict")
    ev["subtype"] = np.where(ev["pair_type"] != VV, ev["pair_type"],
                             np.where(ev["angle_deg"] < gt["vv_crossing_angle_deg"], "vehicle-vehicle following",
                                      "vehicle-vehicle crossing/turning"))
    ev["measure"] = np.where(ev["min_ttc_s"].notna() & ev["pet_s"].notna(), "TTC+PET",
                             np.where(ev["min_ttc_s"].notna(), "TTC", "PET"))
    ev["touching"] = ev["min_gap_m"].fillna(1) <= 0.0   # footprints overlapped: check in the review (likely artefact)
    ev["clip"] = clip
    ev["frame"] = ev["frame"].astype(int)
    ev = ev.sort_values("time_s").reset_index(drop=True)
    ev.insert(0, "event_id", [f"{clip}_{i + 1:03d}" for i in range(len(ev))])
    return ev[["event_id", "clip", "time_s", "frame", "t_detected", "t_start", "t_end", "pair_type", "subtype", "id_a", "id_b",
               "min_ttc_s", "pet_s", "measure", "severity", "severity_s", "min_gap_m", "speed_a", "speed_b",
               "angle_deg", "touching", "x", "y"]]


# --------------------------------------------------------------------------- causal state estimates
def kalman_states(obj: pd.DataFrame, kcfg: dict) -> pd.DataFrame:
    """Constant-velocity Kalman filter per track, run forward in time (causal). Adds kx, ky, kvx, kvy."""
    out = np.zeros((len(obj), 4))
    for tid, idx in obj.groupby("track_id").indices.items():
        g = obj.iloc[idx]
        veh = g["role"].iloc[0] == "veh"
        q = kcfg["accel_std_veh"] if veh else kcfg["accel_std_ped"]
        r = kcfg["meas_std_veh"] if veh else kcfg["meas_std_ped"]
        zx, zy, t = g["rx_m"].to_numpy(), g["ry_m"].to_numpy(), g["time_s"].to_numpy()
        x = np.array([zx[0], zy[0], 0.0, 0.0])
        P = np.diag([r ** 2, r ** 2, 4.0, 4.0]) if not veh else np.diag([r ** 2, r ** 2, 100.0, 100.0])
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        R = np.eye(2) * r ** 2
        res = np.zeros((len(g), 4))
        res[0] = x
        for k in range(1, len(g)):
            dt = max(t[k] - t[k - 1], 1e-3)
            F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
            G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
            Q = G @ G.T * q ** 2
            x = F @ x
            P = F @ P @ F.T + Q
            y = np.array([zx[k], zy[k]]) - H @ x
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ y
            P = (np.eye(4) - K @ H) @ P
            res[k] = x
        out[idx] = res
    obj = obj.copy()
    obj["kx"], obj["ky"], obj["kvx"], obj["kvy"] = out.T
    obj = _causal_heading(obj, "kvx", "kvy", "khx", "khy")
    return obj


def _causal_heading(obj, vxc, vyc, hxc, hyc):
    return _heading(obj, vxc, vyc, hxc, hyc)


def _heading(obj, vxc, vyc, hxc, hyc, aspect_min=1.4):
    """Unit heading per row. Vehicles whose box is clearly elongated (aspect >= 1.4) point along the box's long axis
    (sign from the velocity); otherwise the velocity direction when moving (> 0.5 m/s), else the last known one,
    else the box orientation. Uses only the current row and earlier rows of the track (causal)."""
    sp = np.hypot(obj[vxc], obj[vyc])
    hx = np.where(sp > 0.5, obj[vxc] / np.maximum(sp, 1e-6), np.nan)
    hy = np.where(sp > 0.5, obj[vyc] / np.maximum(sp, 1e-6), np.nan)
    obj[hxc], obj[hyc] = hx, hy
    obj[[hxc, hyc]] = obj.groupby("track_id")[[hxc, hyc]].ffill()
    wide = (obj["hw"] >= obj["hh"]).to_numpy()
    obj[hxc] = obj[hxc].fillna(pd.Series(np.where(wide, 1.0, 0.0), index=obj.index))
    obj[hyc] = obj[hyc].fillna(pd.Series(np.where(wide, 0.0, 1.0), index=obj.index))
    if "role" in obj:
        aspect = np.maximum(obj["hw"], obj["hh"]) / np.maximum(np.minimum(obj["hw"], obj["hh"]), 1e-6)
        elong = ((obj["role"] == "veh") & (aspect >= aspect_min)).to_numpy()
        ax_x, ax_y = np.where(wide, 1.0, 0.0), np.where(wide, 0.0, 1.0)
        sign = np.sign(ax_x * obj[hxc].to_numpy() + ax_y * obj[hyc].to_numpy())
        sign = np.where(sign == 0, 1.0, sign)
        obj[hxc] = np.where(elong, ax_x * sign, obj[hxc])
        obj[hyc] = np.where(elong, ax_y * sign, obj[hyc])
    return obj


def cv_states(obj: pd.DataFrame, fps_eff: float, history_s: float, min_pts: int) -> pd.DataFrame:
    """Constant-velocity least-squares fit over the last history_s of raw positions (causal). Adds cx_, cy_, cvx, cvy."""
    n = max(min_pts, int(round(history_s * fps_eff)))
    obj = obj.copy()
    g = obj.groupby("track_id")
    t = obj["time_s"]

    def roll(s):
        return s.groupby(obj["track_id"]).transform(lambda v: v.rolling(n, min_periods=2).mean())

    mt, mt2 = roll(t), roll(t * t)
    var_t = (mt2 - mt ** 2).clip(lower=1e-6)
    mx, my = roll(obj["rx_m"]), roll(obj["ry_m"])
    mtx, mty = roll(t * obj["rx_m"]), roll(t * obj["ry_m"])
    vx, vy = (mtx - mt * mx) / var_t, (mty - mt * my) / var_t
    obj["cvx"], obj["cvy"] = vx.fillna(0), vy.fillna(0)
    obj["cx_"] = (mx + obj["cvx"] * (t - mt)).fillna(obj["rx_m"])
    obj["cy_"] = (my + obj["cvy"] * (t - mt)).fillna(obj["ry_m"])
    obj["n_hist"] = g.cumcount() + 1
    obj["n_hist"] = obj["n_hist"].clip(upper=n)
    obj = _causal_heading(obj, "cvx", "cvy", "chx", "chy")
    return obj


# --------------------------------------------------------------------------- anticipation samples
PET_SCALE = 1.5   # predicted PET is scored on 0..1.5 s


def physics_score(ttc, min_gap, horizon, pet=None):
    """1..2 when a collision course (TTC) or a close crossing (predicted PET <= 1.5 s) is predicted within the horizon
    (higher = more urgent); 0..1 otherwise (higher = closer). Default warning threshold 1.333 = TTC <= 2 s or PET <= 1 s."""
    s_ttc = np.where(np.isfinite(ttc), (horizon - np.minimum(ttc, horizon)) / horizon, 0.0)
    s_pet = np.zeros_like(s_ttc) if pet is None else np.where(pet <= PET_SCALE, (PET_SCALE - pet) / PET_SCALE, 0.0)
    risk = np.maximum(s_ttc, s_pet)
    return np.where(risk > 0, 1 + risk, 1 / (1 + np.maximum(min_gap, 0)))


FEATURES = ["gap_now", "center_dist", "rel_speed", "closing_speed", "speed_a", "speed_b", "angle_deg",
            "ttc_kf", "min_gap_kf", "tmin_kf", "ttc_cv", "min_gap_cv", "pet_kf", "pet_cv", "pair_code", "a_on_road",
            "a_on_crosswalk", "gate"]
ANT_COLS = ["track_id", "role", "category", "kx", "ky", "kvx", "kvy", "khx", "khy", "cx_", "cy_", "cvx", "cvy",
            "chx", "chy", "L_c", "W_c", "near_road", "on_road", "on_crosswalk"]


def predicted_pet(ax, ay, avx, avy, ahx, ahy, aL, aW, bx, by, bvx, bvy, bhx, bhy, bL, bW, H, step=0.2, mask=None,
                  return_times=False):
    """Predicted post-encroachment time: smallest |tau_a - tau_b| at which the two predicted footprints occupy the
    same ground within the horizon (0 = they would be there at the same time). inf if their paths don't cross."""
    n = len(ax)
    pet = np.full(n, np.inf)
    ta_out, tb_out = np.full(n, np.nan), np.full(n, np.nan)
    idx = np.arange(n) if mask is None else np.nonzero(mask)[0]
    if not len(idx):
        return (pet, ta_out, tb_out) if return_times else pet
    taus = np.arange(0, H + 1e-9, step)
    def circles(x, y, vx, vy, hx, hy, L, W):
        off = _OFF[:, None] * ((L - W) / 2)[None, :]                        # (5, n)
        cx = x[None, None, :] + vx[None, None, :] * taus[:, None, None] + off[None] * hx[None, None, :]
        cy = y[None, None, :] + vy[None, None, :] * taus[:, None, None] + off[None] * hy[None, None, :]
        return cx, cy                                                         # (T, 5, n)
    sel = lambda v: np.asarray(v, float)[idx]
    acx, acy = circles(*(sel(v) for v in (ax, ay, avx, avy, ahx, ahy, aL, aW)))
    bcx, bcy = circles(*(sel(v) for v in (bx, by, bvx, bvy, bhx, bhy, bL, bW)))
    rad = (sel(aW) + sel(bW)) / 2
    # distances for every (tau_a, tau_b) and circle pair: (T, T, n) after the min over circles
    d = np.hypot(acx[:, None, :, None, :] - bcx[None, :, None, :, :],
                 acy[:, None, :, None, :] - bcy[None, :, None, :, :]).min(axis=(2, 3))
    over = d <= rad[None, None, :]
    dt = np.abs(taus[:, None] - taus[None, :])[:, :, None] * np.ones((1, 1, len(idx)))
    dt = np.where(over, dt, np.inf)
    # earliest crossing among the smallest gaps: tie-break by the time the second one arrives
    T = len(taus)
    key = dt + 1e-3 * np.maximum(taus[:, None], taus[None, :])[:, :, None]
    flat = key.reshape(T * T, -1).argmin(axis=0)
    ia, ib = np.unravel_index(flat, (T, T))
    best = dt.reshape(T * T, -1)[flat, np.arange(len(idx))]
    pet[idx] = best
    ok = np.isfinite(best)
    ta_out[idx] = np.where(ok, taus[ia], np.nan)
    tb_out[idx] = np.where(ok, taus[ib], np.nan)
    return (pet, ta_out, tb_out) if return_times else pet


def _pair_predictions(a, b, H, step=0.1, pet=True):
    """Constant-velocity future of a pair under the Kalman and the line-fit state. Returns dict of arrays."""
    taus = np.arange(0, H + 1e-9, step)
    g_kf = predict_gaps(a["kx"], a["ky"], a["kvx"], a["kvy"], a["khx"], a["khy"], a["L_c"], a["W_c"],
                        b["kx"], b["ky"], b["kvx"], b["kvy"], b["khx"], b["khy"], b["L_c"], b["W_c"], taus)
    g_cv = predict_gaps(a["cx_"], a["cy_"], a["cvx"], a["cvy"], a["chx"], a["chy"], a["L_c"], a["W_c"],
                        b["cx_"], b["cy_"], b["cvx"], b["cvy"], b["chx"], b["chy"], b["L_c"], b["W_c"], taus)
    res = {"ttc_kf": ttc_from_gaps(g_kf, taus), "min_gap_kf": g_kf.min(axis=0), "tmin_kf": taus[g_kf.argmin(axis=0)],
           "gap_now": g_kf[0], "ttc_cv": ttc_from_gaps(g_cv, taus), "min_gap_cv": g_cv.min(axis=0)}
    if pet:
        # only pairs whose predicted paths come close at all (cheap pre-filter)
        cand = (g_kf.min(axis=0) < 6) | (g_cv.min(axis=0) < 6) | (np.hypot(b["kx"] - a["kx"], b["ky"] - a["ky"]) < 15)
        res["pet_kf"] = predicted_pet(a["kx"], a["ky"], a["kvx"], a["kvy"], a["khx"], a["khy"], a["L_c"], a["W_c"],
                                      b["kx"], b["ky"], b["kvx"], b["kvy"], b["khx"], b["khy"], b["L_c"], b["W_c"], H,
                                      mask=cand)
        res["pet_cv"] = predicted_pet(a["cx_"], a["cy_"], a["cvx"], a["cvy"], a["chx"], a["chy"], a["L_c"], a["W_c"],
                                      b["cx_"], b["cy_"], b["cvx"], b["cvy"], b["chx"], b["chy"], b["L_c"], b["W_c"], H,
                                      mask=cand)
    return res


def anticipation_samples(obj: pd.DataFrame, cfg: dict, info: dict, clip: str, frames=None) -> pd.DataFrame:
    """Pairs of road users at evaluation times, with causal features and physics risk scores."""
    a_cfg = cfg["anticipation"]
    H = a_cfg["horizon_s"]
    stride = info["vid_stride"]
    k = max(1, int(round(a_cfg["step_s"] * info["fps_eff"])))
    o = obj[obj["n_hist"] >= a_cfg["min_history_pts"]]
    o = o[(o["frame"] // stride) % k == 0] if frames is None else o[o["frame"].isin(frames)]
    out = []
    for frame, f in o[ANT_COLS + ["frame", "time_s"]].groupby("frame", sort=True):
        t = float(f["time_s"].iloc[0])
        vru = f[(f["role"] == "vru") & f["near_road"]]
        veh = f[f["role"] == "veh"]
        for kind in ("pv", "vv"):
            if kind == "pv":
                if not (len(vru) and len(veh)):
                    continue
                A, B = _arr(vru, ANT_COLS), _arr(veh, ANT_COLS)
                i, j = (m.ravel() for m in np.meshgrid(np.arange(len(vru)), np.arange(len(veh)), indexing="ij"))
            else:
                if len(veh) < 2:
                    continue
                A = B = _arr(veh, ANT_COLS)
                i, j = np.triu_indices(len(veh), 1)
            a = {c: v[i] for c, v in A.items()}
            b = {c: v[j] for c, v in B.items()}
            rx, ry = (b["kx"] - a["kx"]).astype(float), (b["ky"] - a["ky"]).astype(float)
            dist = np.hypot(rx, ry)
            keep = dist <= a_cfg["max_pair_dist_m"]
            if not keep.any():
                continue
            a = {c: v[keep] for c, v in a.items()}; b = {c: v[keep] for c, v in b.items()}
            for d_ in (a, b):
                for c in ANT_COLS[3:17]:
                    d_[c] = d_[c].astype(float)
            rx, ry, dist = rx[keep], ry[keep], dist[keep]
            ux, uy = b["kvx"] - a["kvx"], b["kvy"] - a["kvy"]
            spa, spb = np.hypot(a["kvx"], a["kvy"]), np.hypot(b["kvx"], b["kvy"])
            closing = -(rx * ux + ry * uy) / np.maximum(dist, 1e-6)
            pr = _pair_predictions(a, b, H)
            if kind == "pv":
                gate = spb >= 1.0
                code = np.where(a["category"] == "fast_mover", 1, 0)
                ptype = np.where(code == 1, CV_, PV)
                pet_ok = np.ones(len(rx), bool)
            else:
                gate = (np.maximum(spa, spb) >= 1.0) & (closing >= 0.5)
                code = np.full(len(rx), 2)
                ptype = np.full(len(rx), VV, dtype=object)
                pet_ok = angle_deg(a["kvx"], a["kvy"], b["kvx"], b["kvy"]) >= 30   # crossing paths only
            pr["pet_kf"] = np.where(pet_ok, pr["pet_kf"], np.inf)
            pr["pet_cv"] = np.where(pet_ok, pr["pet_cv"], np.inf)
            fin = lambda v: np.where(np.isfinite(v), v, H + 1)
            out.append(pd.DataFrame({
                "clip": clip, "frame": frame, "time_s": t, "id_a": a["track_id"].astype(int), "id_b": b["track_id"].astype(int),
                "pair_type": ptype, "pair_code": code, "gap_now": pr["gap_now"], "center_dist": dist,
                "rel_speed": np.hypot(ux, uy), "closing_speed": closing, "speed_a": spa, "speed_b": spb,
                "angle_deg": angle_deg(a["kvx"], a["kvy"], b["kvx"], b["kvy"]),
                "ttc_kf": fin(pr["ttc_kf"]), "min_gap_kf": pr["min_gap_kf"], "tmin_kf": pr["tmin_kf"],
                "ttc_cv": fin(pr["ttc_cv"]), "min_gap_cv": pr["min_gap_cv"],
                "pet_kf": fin(pr["pet_kf"]), "pet_cv": fin(pr["pet_cv"]),
                "a_on_road": a["on_road"].astype(int), "a_on_crosswalk": a["on_crosswalk"].astype(int),
                "gate": gate.astype(int),
                "score_cv": np.where(gate, physics_score(pr["ttc_cv"], pr["min_gap_cv"], H, pr["pet_cv"]),
                                     np.minimum(1 / (1 + np.maximum(pr["min_gap_cv"], 0)), 0.99)),
                "score_kf": np.where(gate, physics_score(pr["ttc_kf"], pr["min_gap_kf"], H, pr["pet_kf"]),
                                     np.minimum(1 / (1 + np.maximum(pr["min_gap_kf"], 0)), 0.99)),
            }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def label_samples(samples: pd.DataFrame, events: pd.DataFrame, horizon: float) -> pd.DataFrame:
    """y = 1 if the same pair has a near-miss within the next `horizon` seconds."""
    s = samples.copy()
    s["y"] = 0
    s["t_to_event"] = np.nan
    if events.empty or s.empty:
        return s
    key = lambda a, b: np.minimum(a, b).astype(np.int64) * 1_000_000 + np.maximum(a, b).astype(np.int64)
    s["pair"] = key(s["id_a"].to_numpy(), s["id_b"].to_numpy())
    ev = events.assign(pair=key(events["id_a"].to_numpy(), events["id_b"].to_numpy()))
    for clip in s["clip"].unique():
        es = ev[ev["clip"] == clip].groupby("pair")["time_s"].apply(np.array).to_dict()
        m = (s["clip"] == clip).to_numpy()
        sub = s.loc[m, ["pair", "time_s"]]
        tte = np.full(len(sub), np.nan)
        for i, (p, t) in enumerate(zip(sub["pair"].to_numpy(), sub["time_s"].to_numpy())):
            ts = es.get(p)
            if ts is not None:
                d = ts - t
                d = d[(d > 0) & (d <= horizon)]
                if len(d):
                    tte[i] = d.min()
        s.loc[m, "t_to_event"] = tte
    s["y"] = s["t_to_event"].notna().astype(int)
    return s


# --------------------------------------------------------------------------- evaluation
def evaluate(samples: pd.DataFrame, events: pd.DataFrame, score: str, thr: float, horizon: float, min_lead: float,
             w0: float, w1: float, step_s: float) -> dict:
    """Event-level anticipation metrics inside the window [w0, w1] (seconds)."""
    key = lambda a, b: np.minimum(a, b).astype(np.int64) * 1_000_000 + np.maximum(a, b).astype(np.int64)
    ev = events[(events["time_s"] >= w0) & (events["time_s"] <= w1)].copy()
    s = samples[(samples["time_s"] >= w0 - horizon) & (samples["time_s"] <= w1)]
    alarms = s[s[score] >= thr]
    al = alarms.assign(pair=key(alarms["id_a"].to_numpy(), alarms["id_b"].to_numpy()))
    ev["pair"] = key(ev["id_a"].to_numpy(), ev["id_b"].to_numpy())
    by_pair = {p: g["time_s"].to_numpy() for p, g in al.groupby("pair")}
    leads = []
    for e in ev.itertuples():
        ts = by_pair.get(e.pair, np.array([]))
        ok = ts[(ts >= e.time_s - horizon) & (ts <= e.time_s - min_lead)]
        leads.append(e.time_s - ok.min() if len(ok) else np.nan)
    ev["lead_s"] = leads
    # alarm episodes (contiguous warnings of one pair) that start inside the window
    eps_true = eps_all = 0
    ev_by_pair = {p: g["time_s"].to_numpy() for p, g in ev.groupby("pair")}
    ev_all = events.assign(pair=key(events["id_a"].to_numpy(), events["id_b"].to_numpy()))
    ev_all_by_pair = {p: g["time_s"].to_numpy() for p, g in ev_all.groupby("pair")}
    for p, ts in by_pair.items():
        ts = np.sort(ts)
        cuts = np.nonzero(np.diff(ts) > 2.5 * step_s)[0]
        starts = np.r_[ts[0], ts[cuts + 1]]
        ends = np.r_[ts[cuts], ts[-1]]
        te = ev_all_by_pair.get(p, np.array([]))
        for s0, s1 in zip(starts, ends):
            if s0 < w0 or s0 > w1:
                continue
            eps_all += 1
            if ((te >= s0 - 1.0) & (te <= s1 + horizon)).any():
                eps_true += 1
    minutes = (w1 - w0) / 60
    n_ev = len(ev)
    hit = ev["lead_s"].notna()
    return {"score": score, "threshold": round(float(thr), 3), "events": int(n_ev), "anticipated": int(hit.sum()),
            "recall": round(hit.mean(), 3) if n_ev else np.nan,
            "alarm_episodes": int(eps_all), "true_alarms": int(eps_true),
            "precision": round(eps_true / eps_all, 3) if eps_all else np.nan,
            "false_alarms_per_min": round((eps_all - eps_true) / minutes, 2) if minutes else np.nan,
            "median_lead_s": round(float(ev.loc[hit, "lead_s"].median()), 2) if hit.any() else np.nan,
            "mean_lead_s": round(float(ev.loc[hit, "lead_s"].mean()), 2) if hit.any() else np.nan,
            "_events": ev}


def pr_curve(samples, events, score, horizon, min_lead, w0, w1, step_s, n=25):
    s = samples[(samples["time_s"] >= w0 - horizon) & (samples["time_s"] <= w1)][score]
    if s.empty:
        return pd.DataFrame()
    qs = np.unique(np.r_[np.quantile(s, np.linspace(0.50, 0.9995, n)), np.linspace(s.min(), s.max(), n)])
    rows = []
    for q in qs:
        r = evaluate(samples, events, score, q, horizon, min_lead, w0, w1, step_s)
        rows.append({k: v for k, v in r.items() if not k.startswith("_")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- segment selection
def select_segment(events: pd.DataFrame, durations: dict, length_s: float, step_s: float, pv_weight: float):
    best, table = None, []
    for clip, dur in durations.items():
        e = events[events["clip"] == clip] if len(events) else events
        starts = np.arange(0, max(dur - length_s, 0) + 1e-9, step_s) if dur > length_s else np.array([0.0])
        for s0 in starts:
            s1 = min(s0 + length_s, dur)
            w = e[(e["time_s"] >= s0) & (e["time_s"] < s1)] if len(e) else e
            n_pv = int((w["pair_type"] != VV).sum()) if len(w) else 0
            n_vv = int((w["pair_type"] == VV).sum()) if len(w) else 0
            sc = pv_weight * n_pv + n_vv
            table.append({"clip": clip, "start_s": s0, "end_s": s1, "n_ped_cyc_vehicle": n_pv,
                          "n_vehicle_vehicle": n_vv, "score": sc})
            if best is None or sc > best["score"]:
                best = table[-1]
    return best, pd.DataFrame(table)
