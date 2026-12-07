"""Traffic intelligence: turn object tracks into traffic statistics and intersection states.

Everything here works on the cleaned rows from preprocess.prepare() (pixel columns sx, sy, speed in m/s).
The intersection is a four-leg crossing with crosswalks named north, south, west and east (image
directions: north = top of the frame).

  passes()           every vehicle that drives through: approach it came from, leg it left by, movement
                     (through / left / right / U-turn) and when it crossed the stop line
  fit_signal()       the traffic signal, reconstructed from when each approach's vehicles enter the junction:
                     cycle length, green time per phase, offset, and a cycle-by-cycle check that it is fixed
  ped_crossings()    every pedestrian crossing: crosswalk, start time, and the signal at that moment
  state_per_second() the intersection state each second (signal, arrivals, vehicles waiting, people waiting
                     and crossing, near-misses), the table that the forecasting step and the twin read
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from .config import Zones

APPROACHES = ["N", "S", "W", "E"]
NAMES = {"N": "north", "S": "south", "W": "west", "E": "east"}
# movement for (approach, exit). Image y points down, so a vehicle from the north heads south (+y) and
# its right turn goes west.
MOVES = {("N", "S"): "through", ("N", "W"): "right", ("N", "E"): "left", ("N", "N"): "U-turn",
         ("S", "N"): "through", ("S", "E"): "right", ("S", "W"): "left", ("S", "S"): "U-turn",
         ("W", "E"): "through", ("W", "S"): "right", ("W", "N"): "left", ("W", "W"): "U-turn",
         ("E", "W"): "through", ("E", "N"): "right", ("E", "S"): "left", ("E", "E"): "U-turn"}
PHASE_OF = {"N": "NS", "S": "NS", "W": "EW", "E": "EW"}
# crosswalks on the west and east legs cross the east-west street, so they run with the north-south phase
CROSSWALK_PHASE = {"west": "NS", "east": "NS", "north": "EW", "south": "EW"}
CORNERS = ["NW", "NE", "SW", "SE"]


# ---------------------------------------------------------------- geometry
def geometry(zones: Zones) -> dict:
    """Stop lines (outer crosswalk edges), the junction box between the crosswalks, and the visible legs."""
    cw = {k: v.bounds for k, v in zones.crosswalks.items()}   # (minx, miny, maxx, maxy)
    x0, x1 = cw["west"][2], cw["east"][0]
    y0, y1 = cw["north"][3], cw["south"][1]
    stop = {"N": ("sy", cw["north"][1], +1), "S": ("sy", cw["south"][3], -1),
            "W": ("sx", cw["west"][0], +1), "E": ("sx", cw["east"][2], -1)}
    rb = zones.road.bounds
    legs = {"N": shapely.box(cw["north"][0], rb[1], cw["north"][2], cw["north"][1]),
            "S": shapely.box(cw["south"][0], cw["south"][3], cw["south"][2], rb[3]),
            "W": shapely.box(rb[0], cw["west"][1], cw["west"][0], cw["west"][3]),
            "E": shapely.box(cw["east"][2], cw["east"][1], rb[2], cw["east"][3])}
    return {"box": (x0, y0, x1, y1), "center": ((x0 + x1) / 2, (y0 + y1) / 2), "stop": stop, "legs": legs}


def _crossings(vals, t, thr, sgn):
    """Times where vals crosses thr in direction sgn (+1: from below to above)."""
    d = (vals - thr) * sgn
    i = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    return t[i + 1]


# ---------------------------------------------------------------- vehicles
def passes(df: pd.DataFrame, zones: Zones) -> pd.DataFrame:
    """One row per moving vehicle that enters the junction over a stop line."""
    geo = geometry(zones)
    rows = []
    veh = df[df["category"] == "vehicle_moving"].sort_values(["track_id", "time_s"])
    for tid, g in veh.groupby("track_id"):
        t = g["time_s"].to_numpy()
        entries = []
        for a, (col, thr, sgn) in geo["stop"].items():
            for te in _crossings(g[col].to_numpy(), t, thr, sgn):
                entries.append((te, a))
        if not entries:
            continue
        t_in, a = min(entries)
        exits = []
        for b, (col, thr, sgn) in geo["stop"].items():
            for tx in _crossings(g[col].to_numpy(), t, thr, -sgn):
                if tx > t_in:
                    exits.append((tx, b))
        t_out, b = (min(exits) if exits else (np.nan, None))
        sp = g.loc[(g["time_s"] >= t_in - 1) & (g["time_s"] <= t_in + 1), "speed_mps"]
        rows.append({"track_id": tid, "approach": a, "exit": b, "movement": MOVES.get((a, b), "unknown"),
                     "t_in": round(float(t_in), 2), "t_out": round(float(t_out), 2) if b else np.nan,
                     "speed_at_stop_line_kmh": round(float(sp.median()) * 3.6, 1) if len(sp) else np.nan})
    return pd.DataFrame(rows, columns=["track_id", "approach", "exit", "movement", "t_in", "t_out",
                                       "speed_at_stop_line_kmh"])


# ---------------------------------------------------------------- signal
def fit_signal(p: pd.DataFrame, duration: float, cycle_range=(60, 150), step=0.1, res=0.5,
               clearance_s=4.0, green_frac=(0.2, 0.8)) -> dict:
    """Fit a fixed-time two-phase signal (north-south, then east-west) to the stop-line entries.

    For every candidate cycle length the entries are folded onto one cycle. The best cycle, offset and split
    are the ones where north-south vehicles enter during the north-south green and east-west vehicles during
    the east-west green as often as possible. Greens here are "effective" greens: the part of the cycle in
    which vehicles actually enter, so a green with no late arrivals looks a little shorter than the real one.
    """
    tns = p.loc[p["approach"].map(PHASE_OF) == "NS", "t_in"].to_numpy()
    tew = p.loc[p["approach"].map(PHASE_OF) == "EW", "t_in"].to_numpy()
    n_tot = len(tns) + len(tew)
    if len(tns) < 5 or len(tew) < 5:
        return {"ok": False, "reason": "too few entries on one of the two phases"}
    cb = int(round(clearance_s / res))
    best = None
    for C in np.arange(cycle_range[0], cycle_range[1] + 1e-9, step):
        nb = int(round(C / res))
        d = (np.bincount((np.mod(tns, C) / res).astype(int) % nb, minlength=nb)
             - np.bincount((np.mod(tew, C) / res).astype(int) % nb, minlength=nb)).astype(float)
        cs = np.concatenate([[0.0], np.cumsum(np.tile(d, 3))])
        phi = np.arange(nb)
        for g in range(int(green_frac[0] * nb), int(green_frac[1] * nb) + 1):
            if g + 2 * cb >= nb:
                break
            a = cs[phi + g] - cs[phi]                         # north-south green
            b = cs[phi + nb - cb] - cs[phi + g + cb]          # east-west green
            s = a - b
            k = int(np.argmax(s))
            if best is None or s[k] > best[0]:
                best = (float(s[k]), float(C), int(k), int(g), nb)
    score, C, k, g, nb = best
    ns_start, ns_len = k * res, g * res
    ew_start, ew_len = (k + g + cb) * res, (nb - g - 2 * cb) * res
    sig = {"ok": True, "cycle_s": round(C, 1), "offset_s": round(ns_start % C, 1), "clearance_s": clearance_s,
           "ns_green_s": round(ns_len, 1), "ew_green_s": round(ew_len, 1),
           "ns_start_in_cycle_s": round(ns_start % C, 1), "ew_start_in_cycle_s": round(ew_start % C, 1),
           "fit_score": round(score / n_tot, 3), "n_entries": int(n_tot)}
    sig.update(_agreement(p, sig))
    sig["drift"] = _drift(p, sig, duration)
    return sig


def phase_at(t, sig: dict):
    """Signal at time(s) t: phase ('NS', 'EW' or 'change'), seconds into it and seconds left."""
    t = np.asarray(t, float)
    C = sig["cycle_s"]
    u = np.mod(t - sig["offset_s"], C)                 # 0 = start of north-south green
    ns, cl, ew = sig["ns_green_s"], sig["clearance_s"], sig["ew_green_s"]
    bounds = np.array([0, ns, ns + cl, ns + cl + ew, C])
    names = np.array(["NS", "change", "EW", "change"])
    i = np.clip(np.searchsorted(bounds, u, side="right") - 1, 0, 3)
    return names[i], u - bounds[i], bounds[i + 1] - u


def _agreement(p, sig, grace_s=None):
    """Share of entries made during the right green (or the change interval just after it)."""
    grace = sig["clearance_s"] if grace_s is None else grace_s
    ph, into, _ = phase_at(p["t_in"].to_numpy(), sig)
    want = p["approach"].map(PHASE_OF).to_numpy()
    on_green = ph == want
    on_change = (ph == "change") & (into <= grace)
    out = {"entries_on_green_pct": round(100 * on_green.mean(), 1),
           "entries_on_change_pct": round(100 * (on_change & ~on_green).mean(), 1),
           "entries_outside_green_pct": round(100 * (~on_green & ~on_change).mean(), 1)}
    return out


def _drift(p, sig, duration, window_cycles=3, max_shift_s=10, res=0.5):
    """Re-fit only the offset in a sliding window. A fixed-time signal shows shifts close to zero."""
    C = sig["cycle_s"]
    rows = []
    k = 0
    while (k + window_cycles) * C <= duration + C:
        w0, w1 = k * C, (k + window_cycles) * C
        sub = p[(p["t_in"] >= w0) & (p["t_in"] < w1)]
        if len(sub) >= 8:
            best = (-1e9, 0.0)
            for sh in np.arange(-max_shift_s, max_shift_s + 1e-9, res):
                s2 = dict(sig, offset_s=sig["offset_s"] + sh)
                ph, _, _ = phase_at(sub["t_in"].to_numpy(), s2)
                score = (ph == sub["approach"].map(PHASE_OF).to_numpy()).mean() - 0.002 * abs(sh)
                if score > best[0]:
                    best = (score, sh)
            rows.append({"window_start_s": round(w0, 1), "shift_s": float(best[1]), "n": int(len(sub))})
        k += 1
    sh = np.array([r["shift_s"] for r in rows]) if rows else np.array([0.0])
    return {"windows": rows, "median_abs_shift_s": round(float(np.median(np.abs(sh))), 1),
            "max_abs_shift_s": round(float(np.max(np.abs(sh))), 1)}


# ---------------------------------------------------------------- pedestrians
def ped_crossings(df: pd.DataFrame, zones: Zones, sig: dict | None, ppm: float, min_in_s=2.0, min_along_m=4.0,
                  standing_mps: float | None = None) -> pd.DataFrame:
    """Pedestrian crossings: a pedestrian enters a crosswalk and walks along it.

    standing_mps: if set, time inside the crosswalk area before and after walking across it (speed along the
    crosswalk below this, over 1 s) is not part of the crossing, so a crossing starts when the person starts across.
    Used by the simulation twin (Step 4), where people wait at the corner inside the drawn crosswalk area; Step 2
    leaves it off, so its results do not change.
    """
    peds = df[df["category"] == "pedestrian"].sort_values(["track_id", "time_s"])
    x, y = peds["sx"].to_numpy(), peds["sy"].to_numpy()
    inside = {n: shapely.contains_xy(poly, x, y) for n, poly in zones.crosswalks.items()}
    rows = []
    for name, poly in zones.crosswalks.items():
        bx0, by0, bx1, by1 = poly.bounds
        along = "sx" if (bx1 - bx0) >= (by1 - by0) else "sy"
        sub = peds.assign(_in=inside[name])
        for tid, g in sub.groupby("track_id"):
            m = g["_in"].to_numpy()
            if not m.any():
                continue
            t = g["time_s"].to_numpy()
            # runs of being inside, joined across gaps of up to 1 s
            idx = np.flatnonzero(m)
            breaks = np.flatnonzero(np.diff(t[idx]) > 1.0)
            for seg in np.split(idx, breaks + 1):
                if standing_mps is not None and len(seg) > 2:
                    # speed along the crosswalk, over 1 s
                    pos, ts = g[along].to_numpy()[seg] / ppm, t[seg]
                    k = max(2, int(round(1.0 / max(np.median(np.diff(ts)), 1e-3))))
                    j = np.arange(len(seg))
                    lo, hi = np.clip(j - k // 2, 0, len(seg) - 1), np.clip(j + k - k // 2, 0, len(seg) - 1)
                    vm = np.abs(pos[hi] - pos[lo]) / np.maximum(ts[hi] - ts[lo], 1e-3)
                    mv = np.flatnonzero(vm >= standing_mps)
                    if len(mv) == 0:
                        continue
                    # the walk across: the moving stretch that covers the most ground along the crosswalk
                    runs = np.split(mv, np.flatnonzero(np.diff(mv) > 1) + 1)
                    run = max(runs, key=lambda r_: abs(pos[r_[-1]] - pos[r_[0]]))
                    i0, i1 = run[0], run[-1]
                    # the 1 s window sees the first step half a second early: start where the person actually left
                    while i0 < i1 and abs(pos[i0 + 1] - pos[run[0]]) < 0.15:
                        i0 += 1
                    while i1 > i0 and abs(pos[i1 - 1] - pos[run[-1]]) < 0.15:
                        i1 -= 1
                    seg = seg[i0:i1 + 1]
                t0, t1 = t[seg[0]], t[seg[-1]]
                dist = abs(g[along].iloc[seg[-1]] - g[along].iloc[seg[0]]) / ppm
                if t1 - t0 < min_in_s or dist < min_along_m:
                    continue
                started_outside = seg[0] > 0      # we saw the person before they stepped in
                rows.append({"track_id": tid, "crosswalk": name, "t_start": round(float(t0), 2),
                             "t_end": round(float(t1), 2), "distance_m": round(float(dist), 1),
                             "seen_starting": bool(started_outside)})
    out = pd.DataFrame(rows, columns=["track_id", "crosswalk", "t_start", "t_end", "distance_m", "seen_starting"])
    if sig and sig.get("ok") and len(out):
        C = sig["cycle_s"]
        own = out["crosswalk"].map(CROSSWALK_PHASE).to_numpy()
        own_start = np.where(own == "NS", sig["offset_s"], sig["offset_s"] + sig["ns_green_s"] + sig["clearance_s"])
        own_len = np.where(own == "NS", sig["ns_green_s"], sig["ew_green_s"])
        # start relative to the start of its own vehicle green (negative = before the vehicles get green)
        rel = np.mod(out["t_start"].to_numpy() - own_start + C / 2, C) - C / 2
        out["start_vs_green_s"] = np.round(rel, 1)
        lead = sig.get("walk_lead_s")
        if lead is None:
            lead = walk_lead(out)["walk_lead_s"]
        # pedestrian signal: walk from `lead` seconds before its vehicle green until that green ends
        u = np.mod(out["t_start"].to_numpy() - own_start + lead, C)          # 0 = walk starts
        walk_len = own_len + lead
        out["relation"] = np.where(u < walk_len, "with signal",
                                   np.where(u < walk_len + sig["clearance_s"], "during change", "against signal"))
    return out


def walk_lead(cross: pd.DataFrame, window_s=(-10, 5), q=10, min_n=8) -> dict:
    """How many seconds before the vehicles pedestrians get their walk signal (a leading pedestrian interval).

    The vehicle green here is when the first vehicles cross the stop line. People seen stepping off the curb
    near that moment start in a burst; the start of the burst (its 10th percentile) is the walk signal.
    """
    if "start_vs_green_s" not in cross or cross.empty:
        return {"walk_lead_s": 0.0, "n": 0}
    c = cross[cross["seen_starting"]]
    v = c.loc[c["start_vs_green_s"].between(*window_s), "start_vs_green_s"].to_numpy()
    if len(v) < min_n:
        return {"walk_lead_s": 0.0, "n": int(len(v)), "note": "too few crossings near the green to estimate"}
    lead = float(np.clip(-np.percentile(v, q), 0, 10))
    return {"walk_lead_s": round(lead, 1), "n": int(len(v)),
            "median_start_vs_vehicle_green_s": round(float(np.median(v)), 1),
            "share_before_vehicle_green_pct": round(100 * float((v < 0).mean()), 1)}


# ---------------------------------------------------------------- per-second state
def corner_of(x, y, center):
    return np.where(y < center[1], np.where(x < center[0], "NW", "NE"), np.where(x < center[0], "SW", "SE"))


def state_per_second(df: pd.DataFrame, zones: Zones, p: pd.DataFrame, cross: pd.DataFrame, events: pd.DataFrame,
                     sig: dict | None, params: dict, ppm: float, duration: float, periods: dict) -> pd.DataFrame:
    """One row per second with the intersection's state."""
    geo = geometry(zones)
    T = int(np.floor(duration))
    sec = np.arange(T)
    out = pd.DataFrame({"t": sec})
    out["period"] = "all"
    for name, (a, b) in (periods or {}).items():
        out.loc[(out["t"] >= a) & (out["t"] < b), "period"] = name
    if sig and sig.get("ok"):
        ph, into, left = phase_at(sec + 0.5, sig)
        out["signal"], out["signal_elapsed_s"], out["signal_left_s"] = ph, np.round(into, 1), np.round(left, 1)
        lead, C = sig.get("walk_lead_s", 0.0), sig["cycle_s"]
        for grp, cols, start, length in [("NS", "walk_west_east", sig["offset_s"], sig["ns_green_s"]),
                                         ("EW", "walk_north_south", sig["offset_s"] + sig["ns_green_s"] + sig["clearance_s"], sig["ew_green_s"])]:
            out[cols] = (np.mod(sec + 0.5 - start + lead, C) < length + lead).astype(int)

    # one snapshot per object per second
    snap = df.assign(t=np.floor(df["time_s"]).astype(int)).sort_values("time_s").groupby(["track_id", "t"]).first().reset_index()
    snap = snap[snap["t"] < T]
    x, y = snap["sx"].to_numpy(), snap["sy"].to_numpy()

    # vehicles: arrivals over the last 60 s, and vehicles waiting at each stop line now
    for a in APPROACHES:
        ent = p.loc[p["approach"] == a, "t_in"].to_numpy()
        cnt = np.bincount(np.floor(ent).astype(int).clip(0, T - 1), minlength=T) if len(ent) else np.zeros(T)
        out[f"{a}_entries"] = cnt.astype(int)
        out[f"{a}_flow_per_min"] = pd.Series(cnt).rolling(60, min_periods=1).sum().to_numpy().astype(int)
        in_leg = shapely.contains_xy(geo["legs"][a], x, y)
        first_in = p.loc[p["approach"] == a].set_index("track_id")["t_in"]
        later = snap["track_id"].map(first_in)
        waiting = (in_leg & (snap["category"] == "vehicle_moving").to_numpy() & (snap["speed_mps"] < 1.0).to_numpy()
                   & ~(later.notna() & (snap["t"] > later)).to_numpy())
        out[f"{a}_waiting"] = np.bincount(snap.loc[waiting, "t"], minlength=T)[:T]

    veh = (snap["category"] == "vehicle_moving").to_numpy()
    out["vehicles_moving"] = np.bincount(snap.loc[veh & (snap["speed_mps"] >= 1.0).to_numpy(), "t"], minlength=T)[:T]
    out["vehicles_in_view"] = np.bincount(snap.loc[veh, "t"], minlength=T)[:T]
    out["parked_in_view"] = np.bincount(snap.loc[(snap["category"] == "vehicle_stationary").to_numpy(), "t"], minlength=T)[:T]

    # pedestrians: on each crosswalk, and standing at each corner's curb
    ped = (snap["category"] == "pedestrian").to_numpy()
    out["pedestrians_in_view"] = np.bincount(snap.loc[ped, "t"], minlength=T)[:T]
    for name, poly in zones.crosswalks.items():
        m = ped & shapely.contains_xy(poly, x, y)
        out[f"on_{name}_crosswalk"] = np.bincount(snap.loc[m, "t"], minlength=T)[:T]
    wz = zones.waiting_zone(params["zones"]["waiting_zone_m"] * ppm, params["zones"]["sidewalk_band_m"] * ppm)
    still = ped & shapely.contains_xy(wz, x, y) & (snap["speed_mps"] < params["behaviour"]["wait_speed_mps"]).to_numpy()
    corner = corner_of(x, y, geo["center"])
    for k in CORNERS:
        out[f"{k}_waiting"] = np.bincount(snap.loc[still & (corner == k), "t"], minlength=T)[:T]

    # crossings starting now, and crossings against the signal under way
    if len(cross):
        out["crossings_started"] = np.bincount(np.floor(cross["t_start"]).astype(int).clip(0, T - 1), minlength=T)[:T]
        if "relation" in cross:
            against = np.zeros(T, int)
            for _, r in cross[cross["relation"] == "against signal"].iterrows():
                against[int(r["t_start"]):min(T, int(r["t_end"]) + 1)] += 1
            out["crossing_against_signal"] = against
    else:
        out["crossings_started"] = 0

    # near-misses (TTC / PET), marked at the second they happen
    nm = np.zeros(T, int)
    if events is not None and len(events):
        for t in events["time_s"].to_numpy():
            if 0 <= t < T:
                nm[int(t)] += 1
    out["near_misses"] = nm
    return out


# ---------------------------------------------------------------- summaries
def turning_table(p: pd.DataFrame, by_period: dict | None = None) -> pd.DataFrame:
    q = p[p["exit"].notna()]
    tab = q.pivot_table(index="approach", columns="movement", values="track_id", aggfunc="count", fill_value=0)
    tab = tab.reindex(index=[a for a in APPROACHES if a in tab.index])
    tab["total"] = tab.sum(axis=1)
    return tab


def period_of(t, periods: dict):
    t = np.asarray(t, float)
    out = np.full(t.shape, "all", dtype=object)
    for name, (a, b) in (periods or {}).items():
        out[(t >= a) & (t < b)] = name
    return out
