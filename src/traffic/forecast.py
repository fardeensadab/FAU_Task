"""Step 3, the predictive twin: forecast the intersection's state and every road user's next few seconds.

State forecasts (10 to 60 s ahead), from results/intelligence/<clip>/state_per_second.csv:
  queue_<A>        vehicles waiting at approach A's stop line at t + h
  arrivals_<A>     vehicles entering the junction from A during (t, t + h]
  waiting_<K>      people waiting at corner K at t + h
  crossings        pedestrian crossings starting during (t, t + h]
Forecasters: persistence (now = later); the cycle profile (the average at that point of the signal cycle, from
training data); the twin forecast, which scales the cycle profile by how busy the last 5 minutes were and blends it
with the current value (one weight per target and horizon, fitted on training data); and gradient boosting on recent
history plus the signal, for comparison. The signal is known in advance, so every forecaster may use it.

Ghost futures (1 to 5 s ahead), from the cleaned tracks:
  constant velocity, and a signal-aware version for vehicles: one heading for a stop line that will be red when it
  gets there stops at the line, and a stopped one starts after its green comes on.
Both use only the past: positions and velocities are fitted to the last second of raw detections.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import intelligence as I

APPROACHES = I.APPROACHES
CORNERS = I.CORNERS


# ---------------------------------------------------------------- state forecasts
def targets() -> dict:
    t = {}
    for a in APPROACHES:
        t[f"queue_{a}"] = ("level", f"{a}_waiting")
        t[f"arrivals_{a}"] = ("count", f"{a}_entries")
    for k in CORNERS:
        t[f"waiting_{k}"] = ("level", f"{k}_waiting")
    t["crossings"] = ("count", "crossings_started")
    return t


GROUP = lambda name: name.split("_")[0]          # queue / arrivals / waiting / crossings


def cycle_pos(t, sig):
    return np.mod(np.asarray(t, float) - sig["offset_s"], sig["cycle_s"])


def build_rows(st: pd.DataFrame, sig: dict, name: str, h: int, min_t: int = 120) -> pd.DataFrame:
    """One row per second t: features known at t, and the target at t + h."""
    kind, col = targets()[name]
    x = st[col].to_numpy(float)
    T = len(x)
    t = np.arange(min_t, T - h)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    f = pd.DataFrame({"t": t})
    if kind == "level":
        f["y"] = x[t + h]
        for lag in (0, 5, 10, 30, 60):
            f[f"lag{lag}"] = x[t - lag]
    else:
        f["y"] = cs[t + h + 1] - cs[t + 1]                 # count during (t, t + h]
    for w in (10, 30, 60, 120):
        f[f"mean{w}"] = (cs[t + 1] - cs[t + 1 - w]) / w      # recent average per second
    C = sig["cycle_s"]
    u0, uh = cycle_pos(t + 0.5, sig), cycle_pos(t + h + 0.5, sig)
    f["cycle_now"], f["cycle_then"] = u0, uh
    for nm, u in (("now", u0), ("then", uh)):
        f[f"sin_{nm}"], f[f"cos_{nm}"] = np.sin(2 * np.pi * u / C), np.cos(2 * np.pi * u / C)
    ph_now, _, left = I.phase_at(t + 0.5, sig)
    ph_then, _, _ = I.phase_at(t + h + 0.5, sig)
    for p in ("NS", "EW", "change"):
        f[f"now_{p}"] = (ph_now == p).astype(int)
        f[f"then_{p}"] = (ph_then == p).astype(int)
    f["signal_left_s"] = left
    if "walk_west_east" in st:
        f["walk_we_then"] = st["walk_west_east"].to_numpy()[t + h]
        f["walk_ns_then"] = st["walk_north_south"].to_numpy()[t + h]
    return f


def cycle_profile(st: pd.DataFrame, sig: dict, col: str, train_mask: np.ndarray, bin_s: float = 1.0) -> np.ndarray:
    """Average of `col` at each second of the cycle, from training seconds only."""
    C = sig["cycle_s"]
    nb = int(np.ceil(C / bin_s))
    u = (cycle_pos(st["t"].to_numpy() + 0.5, sig) // bin_s).astype(int) % nb
    x = st[col].to_numpy(float)
    s = np.bincount(u[train_mask], weights=x[train_mask], minlength=nb)
    n = np.bincount(u[train_mask], minlength=nb)
    prof = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return pd.Series(prof).interpolate(limit_direction="both").to_numpy()


def profile_forecast(rows: pd.DataFrame, prof: np.ndarray, sig: dict, kind: str, h: int, bin_s: float = 1.0):
    nb = len(prof)
    if kind == "level":
        return prof[(rows["cycle_then"].to_numpy() // bin_s).astype(int) % nb]
    # expected count over (t, t + h]: sum the per-second profile along the window
    out = np.zeros(len(rows))
    for k in range(1, h + 1):
        u = cycle_pos(rows["t"].to_numpy() + k + 0.5, sig)
        out += prof[(u // bin_s).astype(int) % nb]
    return out


def persistence_forecast(rows: pd.DataFrame, kind: str, h: int):
    return rows["lag0"].to_numpy() if kind == "level" else rows["mean120"].to_numpy() * h


def demand_ratio(st: pd.DataFrame, col: str, rows: pd.DataFrame, train_mean: float, window_s: int = 300) -> np.ndarray:
    """How busy it is now compared with the training average: mean over the last window_s seconds / training mean."""
    x = st[col].to_numpy(float)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    t = rows["t"].to_numpy()
    lo = np.maximum(0, t + 1 - window_s)
    recent = (cs[t + 1] - cs[lo]) / (t + 1 - lo)
    return np.clip(recent / max(train_mean, 1e-6), 0.3, 3.0)


def fit_blend(y, a, b) -> float:
    """Weight w in [0, 1] (steps of 0.05) minimising the mean absolute error of w * a + (1 - w) * b."""
    ws = np.linspace(0, 1, 21)
    return float(ws[np.argmin([np.mean(np.abs(w * a + (1 - w) * b - y)) for w in ws])])


FEATURES_DROP = ["t", "y"]


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    cols = [c for c in train.columns if c not in FEATURES_DROP]
    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(train[cols], train["y"])
    return np.clip(m.predict(test[cols]), 0, None)


def evaluate_split(st: pd.DataFrame, sig: dict, horizons, train_s, test_s, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on seconds in train_s, test on seconds in test_s (lists of [start, end) windows). A row is used for
    training only if its whole target window lies inside a training window."""
    def inside(t, h, wins):
        return np.any([(t >= a) & (t + h < b) for a, b in wins], axis=0)

    sec = st["t"].to_numpy()
    train_sec = np.any([(sec >= a) & (sec < b) for a, b in train_s], axis=0)
    res, preds, weights = [], [], []
    for name, (kind, col) in targets().items():
        prof = cycle_profile(st, sig, col, train_sec)
        for h in horizons:
            rows = build_rows(st, sig, name, h)
            tr = rows[inside(rows["t"].to_numpy(), h, train_s)]
            te = rows[inside(rows["t"].to_numpy(), h, test_s)]
            if len(tr) < 200 or len(te) < 50:
                continue
            te = te.copy()
            mean_tr = float(st.loc[train_sec, col].mean())
            prof_tr, prof_te = profile_forecast(tr, prof, sig, kind, h), profile_forecast(te, prof, sig, kind, h)
            adapt_tr = prof_tr * demand_ratio(st, col, tr, mean_tr)
            adapt_te = prof_te * demand_ratio(st, col, te, mean_tr)
            w = fit_blend(tr["y"].to_numpy(), persistence_forecast(tr, kind, h), adapt_tr)
            rows_pred = {"persistence": persistence_forecast(te, kind, h),
                         "cycle profile": prof_te,
                         "twin forecast": w * persistence_forecast(te, kind, h) + (1 - w) * adapt_te,
                         "gradient boosting": fit_predict(tr.assign(prof=adapt_tr), te.assign(prof=adapt_te))}
            weights.append({"split": label, "target": name, "horizon_s": h, "weight_on_now": round(w, 3)})
            for mname, yhat in rows_pred.items():
                err = yhat - te["y"].to_numpy()
                res.append({"split": label, "target": name, "group": GROUP(name), "horizon_s": h, "method": mname,
                            "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
                            "mean_actual": float(te["y"].mean()), "n": int(len(te))})
            preds.append(pd.DataFrame({"split": label, "t": te["t"].to_numpy(), "target": name, "horizon_s": h,
                                       "actual": te["y"].to_numpy(),
                                       **{k: np.round(v, 3) for k, v in rows_pred.items()}}))
    return pd.DataFrame(res), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()), pd.DataFrame(weights)


def skill_table(res: pd.DataFrame) -> pd.DataFrame:
    """MAE per group, horizon and method, averaged over the group's targets, plus skill against persistence."""
    g = res.groupby(["split", "group", "horizon_s", "method"])["MAE"].mean().unstack("method")
    for m in [c for c in g.columns if c != "persistence"]:
        g[f"skill_{m}"] = 1 - g[m] / g["persistence"]
    return g.reset_index()


# ---------------------------------------------------------------- ghost futures
def causal_states(df: pd.DataFrame, ppm: float, sample_dt: float = 1.0, history_s: float = 1.0, min_pts: int = 4):
    """Position and velocity of every object at whole-second times, fitted to the last second of raw detections."""
    rows = []
    for tid, g in df.sort_values("time_s").groupby("track_id"):
        t = g["time_s"].to_numpy()
        cx, cy = g["cx"].to_numpy() / ppm, g["cy"].to_numpy() / ppm
        cat = g["category"].iloc[0]
        for ts in np.arange(np.ceil(t[0] + history_s), t[-1], sample_dt):
            m = (t > ts - history_s) & (t <= ts)
            if m.sum() < min_pts:
                continue
            tt = t[m] - ts
            A = np.c_[np.ones(m.sum()), tt]
            (x0, vx), _, _, _ = np.linalg.lstsq(A, cx[m], rcond=None)
            (y0, vy), _, _, _ = np.linalg.lstsq(A, cy[m], rcond=None)
            rows.append((tid, cat, float(ts), x0, y0, vx, vy))
    return pd.DataFrame(rows, columns=["track_id", "category", "t", "x", "y", "vx", "vy"])


def truth_at(df: pd.DataFrame, ppm: float, states: pd.DataFrame, h: float, tol: float = 0.12) -> np.ndarray:
    """Smoothed position of each object at t + h (NaN when it is not tracked then)."""
    out = np.full((len(states), 2), np.nan)
    by = {tid: g for tid, g in df[["track_id", "time_s", "sx", "sy"]].groupby("track_id")}
    for i, (tid, t) in enumerate(zip(states["track_id"].to_numpy(), states["t"].to_numpy())):
        g = by[tid]
        tt = g["time_s"].to_numpy()
        j = np.searchsorted(tt, t + h)
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(tt) and abs(tt[k] - (t + h)) <= tol and (best is None or abs(tt[k] - t - h) < abs(tt[best] - t - h)):
                best = k
        if best is not None:
            out[i] = g["sx"].iloc[best] / ppm, g["sy"].iloc[best] / ppm
    return out


def approach_of(states: pd.DataFrame, geo_m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For vehicles heading into the junction: their approach, distance to its stop line (m) and speed along it."""
    n = len(states)
    app = np.full(n, None, dtype=object)
    dist = np.full(n, np.nan)
    vin = np.full(n, np.nan)
    x, y, vx, vy = (states[c].to_numpy() for c in ("x", "y", "vx", "vy"))
    for a, (col, thr, sgn) in geo_m["stop"].items():
        pos, vel = (y, vy) if col == "sy" else (x, vx)
        lo, hi = geo_m["lateral"][a]
        lat = x if col == "sy" else y
        d = (thr - pos) * sgn                        # > 0: before the stop line
        cand = (d > -0.5) & (d < 40) & (lat >= lo) & (lat <= hi) & ((vel * sgn > -0.3))
        better = cand & (np.isnan(dist) | (d < dist))
        app[better], dist[better], vin[better] = a, d[better], (vel * sgn)[better]
    return app, dist, vin


def geometry_m(zones, ppm: float) -> dict:
    g = I.geometry(zones)
    stop = {a: (col, thr / ppm, sgn) for a, (col, thr, sgn) in g["stop"].items()}
    cw = {k: [v / ppm for v in p.bounds] for k, p in zones.crosswalks.items()}
    lateral = {"N": (cw["north"][0], cw["north"][2]), "S": (cw["south"][0], cw["south"][2]),
               "W": (cw["west"][1], cw["west"][3]), "E": (cw["east"][1], cw["east"][3])}
    return {"stop": stop, "lateral": lateral}


def green_wait(t: np.ndarray, phase: np.ndarray, sig: dict, step: float = 0.25, max_s: float = 120) -> np.ndarray:
    """Seconds from t until `phase` is green (0 if green now)."""
    out = np.full(len(t), np.nan)
    todo = np.ones(len(t), bool)
    for k in np.arange(0, max_s, step):
        ph, _, _ = I.phase_at(t + k, sig)
        hit = todo & (ph == phase)
        out[hit] = k
        todo &= ~hit
        if not todo.any():
            break
    return out


GHOST_DEFAULTS = {"react_s": 1.5, "accel": 2.0, "headway_s": 1.2, "launch_window_s": 8.0, "vmax": 11.0,
                  "stop_buffer_m": 0.5, "car_spacing_m": 6.0}


def ghost_predict(states: pd.DataFrame, h: float, sig: dict, geo_m: dict, params: dict | None = None) -> dict:
    """Predicted positions at t + h: constant velocity, and the signal-aware version (vehicles only).

    Signal-aware rules for a vehicle on an approach, before its stop line:
      - moving, and its light will not be green when it gets to the line: brakes to a stop at the line, then
        leaves once its green has come on (after a reaction time)
      - stopped while its light is red: stays until green, then leaves after a reaction time plus a delay that
        grows with its place in the queue (one car every car_spacing_m)
      - stopped while green: only leaves if the green came on recently (a queue moving off); a vehicle still
        standing launch_window_s after the green started is blocked (turning, parking) and is predicted to stay
      - otherwise: constant velocity
    """
    P = {**GHOST_DEFAULTS, **(params or {})}
    x, y, vx, vy, t = (states[c].to_numpy() for c in ("x", "y", "vx", "vy", "t"))
    cv = np.c_[x + vx * h, y + vy * h]
    sa = cv.copy()
    veh = (states["category"] == "vehicle_moving").to_numpy()
    app, dist, vin = approach_of(states, geo_m)
    ok = veh & (app != None)                                   # noqa: E711
    if ok.any():
        idx = np.flatnonzero(ok)
        phase = np.array([I.PHASE_OF[a] for a in app[idx]])
        wait = green_wait(t[idx], phase, sig)                     # seconds until its green (0 = green now)
        ph_now, into_now, _ = I.phase_at(t[idx], sig)
        elapsed = np.where(ph_now == phase, into_now, np.inf)    # seconds since its green came on
        v = np.clip(vin[idx], 0, None)
        d = np.clip(dist[idx] - P["stop_buffer_m"], 0, None)
        q = np.clip(d / P["car_spacing_m"], 0, 5)                 # rough place in the queue
        arrive = np.where(v > 0.3, d / np.maximum(v, 0.3), np.inf)
        ph_arr, _, _ = I.phase_at(t[idx] + np.minimum(arrive, 1e6), sig)
        stopped = v <= 0.3
        will_stop = ~stopped & (ph_arr != phase) & (wait > 0)

        def go(tau):                                             # distance after tau seconds of moving off
            tau = np.clip(tau, 0, None)
            return np.where(tau * P["accel"] > P["vmax"], P["vmax"] * tau - P["vmax"] ** 2 / (2 * P["accel"]),
                            0.5 * P["accel"] * tau ** 2)

        start = np.where(wait > 0, wait + P["react_s"] + P["headway_s"] * q,
                         np.where(elapsed <= P["launch_window_s"],
                                  np.maximum(0, P["react_s"] + P["headway_s"] * q - elapsed), np.inf))
        travel = v * h
        travel = np.where(stopped, go(h - start), travel)
        t_stop = np.where(v > 0.3, 2 * d / np.maximum(v, 0.3), 0)          # constant deceleration to the line
        travel = np.where(will_stop, np.minimum(v * h, d) + go(h - np.maximum(t_stop, wait + P["react_s"])), travel)
        hold = stopped | will_stop
        for k, i in enumerate(idx):
            col, thr, sgn = geo_m["stop"][app[i]]
            if col == "sy":
                sa[i] = x[i] + (0 if hold[k] else vx[i] * h), y[i] + sgn * travel[k]
            else:
                sa[i] = x[i] + sgn * travel[k], y[i] + (0 if hold[k] else vy[i] * h)
    return {"constant velocity": cv, "signal-aware": sa, "_approach": app, "_dist": dist}


def calibrate_ghosts(st: pd.DataFrame, truths: dict, sig: dict, geo_m: dict, train_mask: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Choose reaction time, acceleration, queue headway and launch window on training seconds only."""
    import itertools
    app, _, _ = approach_of(st, geo_m)
    near = (app != None) & (st["category"] == "vehicle_moving").to_numpy() & train_mask   # noqa: E711
    rows = []
    grid = itertools.product([1.5, 2.5, 3.5, 4.5, 5.5], [0.5, 0.75, 1.0, 1.5, 2.0], [1.0, 1.6, 2.2, 2.8, 3.4], [0.0, 1.5, 3.0, 5.0, 8.0])
    for react, acc, hw, lw in grid:
        P = {"react_s": react, "accel": acc, "headway_s": hw, "launch_window_s": lw}
        err = []
        for h, tr in truths.items():
            e = np.hypot(*(ghost_predict(st, h, sig, geo_m, P)["signal-aware"] - tr).T)
            err.append(np.nanmean(e[near]))
        rows.append({**P, "mean_error_m": float(np.mean(err))})
    tab = pd.DataFrame(rows).sort_values("mean_error_m")
    best = tab.iloc[0].drop("mean_error_m").to_dict()
    return best, tab


def ghost_eval(df: pd.DataFrame, ppm: float, sig: dict, zones, horizons=(1, 2, 3, 4, 5), periods=None,
               test_start_s: float = 1200, calib_horizons=(3, 5)):
    """Calibrate the signal-aware rules on seconds before test_start_s, then score both predictors.
    Returns (results, calibrated params, calibration table, states)."""
    geo_m = geometry_m(zones, ppm)
    st = causal_states(df, ppm)
    st = st[st["category"].isin(["vehicle_moving", "pedestrian", "fast_mover"])].reset_index(drop=True)
    truths = {h: truth_at(df, ppm, st, h) for h in sorted(set(horizons) | set(calib_horizons))}
    train = (st["t"].to_numpy() + max(horizons)) < test_start_s
    params, calib = calibrate_ghosts(st, {h: truths[h] for h in calib_horizons}, sig, geo_m, train)
    test = st["t"].to_numpy() >= test_start_s
    per = I.period_of(st["t"].to_numpy(), periods or {})
    rows = []
    for h in horizons:
        tr = truths[h]
        pr = ghost_predict(st, h, sig, geo_m, params)
        near = (pr["_approach"] != None) & (st["category"] == "vehicle_moving").to_numpy()   # noqa: E711
        groups = {"vehicles approaching a stop line": near,
                  "all moving vehicles": (st["category"] == "vehicle_moving").to_numpy(),
                  "pedestrians": (st["category"] == "pedestrian").to_numpy(),
                  "cyclists": (st["category"] == "fast_mover").to_numpy()}
        for method in ("constant velocity", "signal-aware"):
            e = np.hypot(*(pr[method] - tr).T)
            for gname, gm in groups.items():
                if method == "signal-aware" and gname in ("pedestrians", "cyclists"):
                    continue
                for split, sm in [("test (minutes 20-30)", test)] + [(f"period: {p}", per == p) for p in sorted(set(per))]:
                    m = gm & sm & ~np.isnan(e)
                    if m.sum() < 20:
                        continue
                    rows.append({"split": split, "group": gname, "method": method, "horizon_s": h, "n": int(m.sum()),
                                 "mean_error_m": round(float(e[m].mean()), 2),
                                 "median_error_m": round(float(np.median(e[m])), 2),
                                 "within_2m_pct": round(100 * float((e[m] <= 2).mean()), 1)})
    return pd.DataFrame(rows), params, calib, st
