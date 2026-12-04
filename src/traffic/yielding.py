"""Yielding at crosswalks: do vehicles slow down when a pedestrian is on the crosswalk they are about to cross?

One "pass" = one moving vehicle driving into one crosswalk (first time its centre enters the crosswalk polygon).
For every pass we look at the last metres before the crosswalk and record its speed profile, the lowest speed,
whether it stopped, and whether a pedestrian was on that crosswalk while it approached.

The intersection is signalised (Manhattan), so passes are split by movement:
  entering  - driving into the intersection: a stop here is mostly a red light, not yielding
  turning   - leaving the intersection after a turn: crosses pedestrians who usually have a green light (the
              classic yielding situation)
  straight  - leaving the intersection straight ahead
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from .analysis import PED, VEH, _arm
from .config import Zones

PED_IN_PATH, NO_PED = "pedestrian in path", "no pedestrian in path"
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
ARM_OF = {"north": "N", "south": "S", "east": "E", "west": "W"}

DEFAULTS = dict(
    profile_max_m=15.0,       # speed profile from 15 m before the crosswalk ...
    profile_bin_m=1.0,        # ... in 1 m bins
    window_m=10.0,            # "approach" = the last 10 m before the crosswalk
    min_observed_m=5.0,       # a pass is used only if at least 5 m of approach was seen
    ped_tolerance_m=0.75,     # pedestrian counts as on the crosswalk within 0.75 m of its edge
    near_path_m=6.0,          # pedestrian within 6 m of the point where the vehicle enters = in its path
    stop_mps=0.5,             # lowest speed below this = stopped
    slow_mps=1.5,             # lowest speed below this (5.4 km/h) = slowed to walking pace
    queue_ahead_m=10.0,       # another vehicle up to 10 m ahead and 2 m to the side = queued behind it
    queue_lateral_m=2.0,
    min_origin_px=200,        # first position must be this far from the centre to know the arm it came from
)


def _dist_m(poly, x, y, ppm):
    return shapely.distance(poly, shapely.points(x, y)) / ppm


def find_passes(df: pd.DataFrame, zones: Zones, ppm: float, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (passes, profile_rows). passes: one row per vehicle x crosswalk. profile_rows: approach rows with
    distance to the crosswalk, for speed profiles."""
    c = {**DEFAULTS, **(cfg or {})}
    cen = zones.center
    veh = df[df["category"] == VEH].sort_values(["track_id", "frame"])
    peds = df[df["category"] == PED]
    others = df[df["category"].isin([VEH])][["frame", "track_id", "sx", "sy"]]
    passes, prof = [], []
    for name, poly in zones.crosswalks.items():
        arm = ARM_OF[name]
        ped_poly = poly.buffer(c["ped_tolerance_m"] * ppm)
        p_in = peds[shapely.contains_xy(ped_poly, peds["sx"].to_numpy(), peds["sy"].to_numpy())]
        for tid, g in veh.groupby("track_id", sort=False):
            x, y = g["sx"].to_numpy(), g["sy"].to_numpy()
            inside = shapely.contains_xy(poly, x, y)
            if not inside.any() or inside[0]:
                continue  # never enters, or already inside when first seen (approach not observed)
            ie = int(np.argmax(inside))
            t = g["time_s"].to_numpy()
            sp = g["speed_mps"].to_numpy()
            d = _dist_m(poly, x[:ie + 1], y[:ie + 1], ppm)
            # keep only the continuous approach just before entry (stop at an earlier visit of the same crosswalk)
            appr = np.arange(ie + 1)
            appr = appr[d <= c["profile_max_m"]]
            if len(appr) < 2:
                continue
            gaps = np.where(np.diff(appr) > 1)[0]
            if len(gaps):
                appr = appr[gaps[-1] + 1:]
            observed = float(d[appr].max())
            win = appr[d[appr] <= c["window_m"]]
            # movement type
            vx, vy = g["vx"].to_numpy()[ie], g["vy"].to_numpy()[ie]
            radial = vx * (x[ie] - cen.x) + vy * (y[ie] - cen.y)
            if radial < 0:
                move, origin = "entering", arm
            else:
                r0 = np.hypot(x[0] - cen.x, y[0] - cen.y)
                origin = _arm(np.array([x[0]]), np.array([y[0]]), cen.x, cen.y)[0] if r0 >= c["min_origin_px"] else "?"
                if origin == "?" or origin == arm:
                    move = "exiting_unknown"
                elif origin == OPPOSITE[arm]:
                    move = "straight"
                else:
                    move = "turning"
            # pedestrians on this crosswalk while the vehicle was within window_m (up to entering)
            t0, t1 = t[win[0]], t[ie]
            pw = p_in[(p_in["time_s"] >= t0) & (p_in["time_s"] <= t1)]
            near = np.hypot(pw["sx"].to_numpy() - x[ie], pw["sy"].to_numpy() - y[ie]) / ppm <= c["near_path_m"]
            # lowest speed in the window and whether another vehicle was right ahead at that moment
            imin = win[np.argmin(sp[win])]
            hx, hy = x[ie] - x[win[0]], y[ie] - y[win[0]]
            hn = np.hypot(hx, hy)
            queued = False
            if hn > 1e-6:
                hx, hy = hx / hn, hy / hn
                f = others[(others["frame"] == g["frame"].iloc[imin]) & (others["track_id"] != tid)]
                rx, ry = (f["sx"].to_numpy() - x[imin]) / ppm, (f["sy"].to_numpy() - y[imin]) / ppm
                lon, lat = rx * hx + ry * hy, np.abs(-rx * hy + ry * hx)
                queued = bool(((lon > 0) & (lon <= c["queue_ahead_m"]) & (lat <= c["queue_lateral_m"])).any())
            passes.append({
                "track_id": tid, "crosswalk": name, "movement": move, "origin_arm": origin,
                "t_enter_s": round(float(t1), 2), "observed_approach_m": round(observed, 1),
                "used": observed >= c["min_observed_m"],
                "ped_on_crosswalk": bool(len(pw)), "n_peds": int(pw["track_id"].nunique()),
                "ped_near_path": bool(near.any()),
                "v_entry_mps": float(sp[ie]), "v_min_mps": float(sp[win].min()),
                "d_at_vmin_m": float(d[imin]),
                "stopped": bool(sp[win].min() < c["stop_mps"]), "slowed": bool(sp[win].min() < c["slow_mps"]),
                "approach_time_s": float(t1 - t0), "queued_behind_vehicle": queued,
            })
            prof.append(pd.DataFrame({"track_id": tid, "crosswalk": name, "dist_m": d[appr], "speed_mps": sp[appr]}))
    P = pd.DataFrame(passes)
    if P.empty:
        return P, pd.DataFrame()
    P["group"] = np.where(P["ped_near_path"], PED_IN_PATH, NO_PED)
    R = pd.concat(prof, ignore_index=True).merge(P[["track_id", "crosswalk", "movement", "group", "used",
                                                    "queued_behind_vehicle"]], on=["track_id", "crosswalk"])
    return P, R


def profiles(R: pd.DataFrame, max_m=15.0, bin_m=1.0, n_boot=1000, seed=0) -> pd.DataFrame:
    """Mean speed per distance bin (each pass counts once per bin) with a bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    R = R[R["used"]].copy()
    R["bin"] = (np.minimum(R["dist_m"], max_m - 1e-9) // bin_m) * bin_m + bin_m / 2
    per = R.groupby(["movement", "group", "track_id", "crosswalk", "bin"])["speed_mps"].mean().reset_index()
    rows = []
    for (mv, gr, b), s in per.groupby(["movement", "group", "bin"]):
        v = s["speed_mps"].to_numpy()
        bs = rng.choice(v, (n_boot, len(v))).mean(axis=1) if len(v) > 1 else np.array([v[0]])
        rows.append({"movement": mv, "group": gr, "dist_m": b, "n": len(v), "mean_mps": v.mean(),
                     "lo_mps": np.percentile(bs, 2.5), "hi_mps": np.percentile(bs, 97.5)})
    return pd.DataFrame(rows)


def summarize(P: pd.DataFrame) -> pd.DataFrame:
    """Per movement x group: number of passes, entry/lowest speed, share slowed and stopped."""
    from scipy.stats import fisher_exact, mannwhitneyu
    U = P[P["used"]]
    rows = []
    for mv, m in U.groupby("movement"):
        for gr, s in m.groupby("group"):
            rows.append({"movement": mv, "group": gr, "passes": len(s),
                         "median_entry_kmh": round(s["v_entry_mps"].median() * 3.6, 1),
                         "median_min_kmh": round(s["v_min_mps"].median() * 3.6, 1),
                         "slowed_pct": round(100 * s["slowed"].mean(), 1),
                         "stopped_pct": round(100 * s["stopped"].mean(), 1),
                         "queued_pct": round(100 * s["queued_behind_vehicle"].mean(), 1)})
        a, b = m[m["ped_near_path"]], m[~m["ped_near_path"]]
        if len(a) >= 3 and len(b) >= 3:
            p_v = mannwhitneyu(a["v_min_mps"], b["v_min_mps"]).pvalue
            p_s = fisher_exact([[a["slowed"].sum(), (~a["slowed"]).sum()], [b["slowed"].sum(), (~b["slowed"]).sum()]])[1]
            for r in rows:
                if r["movement"] == mv:
                    r["p_min_speed"], r["p_slowed"] = round(p_v, 3), round(p_s, 3)
    return pd.DataFrame(rows)


def compare_years(P_by_label: dict) -> pd.DataFrame:
    """Same movement and group, year A vs year B: lowest speed (Mann-Whitney) and stopped / slowed shares (Fisher)."""
    from scipy.stats import fisher_exact, mannwhitneyu
    (la, A), (lb, B) = list(P_by_label.items())[:2]
    A, B = A[A["used"]], B[B["used"]]
    rows = []
    for mv in ("turning", "entering", "straight"):
        for gr in (PED_IN_PATH, NO_PED):
            a = A[(A["movement"] == mv) & (A["group"] == gr)]
            b = B[(B["movement"] == mv) & (B["group"] == gr)]
            if len(a) < 3 or len(b) < 3:
                continue
            r = {"movement": mv, "group": gr, f"passes_{la}": len(a), f"passes_{lb}": len(b)}
            for k in ("stopped", "slowed"):
                r[f"{k}_pct_{la}"] = round(100 * a[k].mean(), 1)
                r[f"{k}_pct_{lb}"] = round(100 * b[k].mean(), 1)
                r[f"p_{k}"] = round(fisher_exact([[a[k].sum(), (~a[k]).sum()], [b[k].sum(), (~b[k]).sum()]])[1], 3)
            r[f"median_min_kmh_{la}"] = round(a["v_min_mps"].median() * 3.6, 1)
            r[f"median_min_kmh_{lb}"] = round(b["v_min_mps"].median() * 3.6, 1)
            r["p_min_speed"] = round(mannwhitneyu(a["v_min_mps"], b["v_min_mps"]).pvalue, 3)
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
MOVES = [("turning", "Turning out of the intersection"), ("entering", "Entering the intersection"),
         ("straight", "Leaving straight ahead")]


def fig_profiles(prof_by_label: dict, colors: dict, path, min_passes=5):
    import matplotlib.pyplot as plt
    labels = list(prof_by_label)
    fig, axes = plt.subplots(len(labels), 3, figsize=(15, 4.2 * len(labels)), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, lab in enumerate(labels):
        pr = prof_by_label[lab]
        for j, (mv, title) in enumerate(MOVES):
            ax = axes[i, j]
            for gr, ls in ((PED_IN_PATH, "-"), (NO_PED, "--")):
                s = pr[(pr["movement"] == mv) & (pr["group"] == gr)].sort_values("dist_m")
                n = int(s["n"].max()) if len(s) else 0
                s = s[s["n"] >= 3]
                if n < min_passes or s.empty:
                    ax.plot([], [], ls, color=colors.get(lab), lw=2, label=f"{gr} (n={n}, too few)")
                    continue
                ax.fill_between(s["dist_m"], s["lo_mps"] * 3.6, s["hi_mps"] * 3.6, color=colors.get(lab),
                                alpha=0.15 if ls == "-" else 0.07, lw=0)
                ax.plot(s["dist_m"], s["mean_mps"] * 3.6, ls, color=colors.get(lab), lw=2, label=f"{gr} (n={n})")
            ax.set_xlim(15, 0)
            ax.axvline(0, color="0.3", lw=1)
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(f"{lab}: {title}", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper right", frameon=False)
            if i == len(labels) - 1:
                ax.set_xlabel("distance to the crosswalk (m, vehicle centre)  →  crosswalk edge", fontsize=8)
            if j == 0:
                ax.set_ylabel("mean speed (km/h), 95% interval shaded", fontsize=8)
    fig.suptitle("Vehicle speed while approaching a crosswalk, with and without a pedestrian in the vehicle's path",
                 fontsize=11)
    fig.tight_layout()
    from .viz import save
    save(fig, path)


def fig_summary(P_by_label: dict, colors: dict, path):
    import matplotlib.pyplot as plt
    panels = [("stopped", "Stopped before the crosswalk", "% of passes (speed < 0.5 m/s)", 100),
              ("slowed", "Slowed to walking pace", "% of passes (speed < 1.5 m/s = 5.4 km/h)", 100),
              ("v_min_mps", "Lowest speed in the last 10 m", "median km/h", 3.6)]
    labels = list(P_by_label)
    bars = [(lab, gr) for lab in labels for gr in (NO_PED, PED_IN_PATH)]
    w = 0.8 / len(bars)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (col, title, ylabel, k) in zip(axes, panels):
        for bi, (lab, gr) in enumerate(bars):
            U = P_by_label[lab]
            U = U[U["used"]]
            for mi, (mv, _) in enumerate(MOVES):
                s = U[(U["movement"] == mv) & (U["group"] == gr)]
                x = mi - 0.4 + w * (bi + 0.5)
                if len(s) < 3:
                    ax.text(x, 0, "n<3", ha="center", va="bottom", fontsize=6, color="0.4", rotation=90)
                    continue
                v = (s[col].median() if col == "v_min_mps" else s[col].mean()) * k
                solid = gr == PED_IN_PATH
                ax.bar(x, v, w * 0.92, color=colors.get(lab) if solid else "white", edgecolor=colors.get(lab),
                       hatch=None if solid else "///", lw=1.2,
                       label=f"{lab}, {gr}" if mi == 0 else None)
                ax.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="0.15")
                ax.text(x, -0.02, f"{len(s)}", ha="center", va="top", fontsize=6, color="0.4",
                        transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(MOVES)))
        ax.set_xticklabels([m for m, _ in MOVES], fontsize=9)
        ax.tick_params(axis="x", pad=12)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Yielding at crosswalks in 2019 and 2025 (small grey numbers = passes per bar)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    from .viz import save
    save(fig, path)
