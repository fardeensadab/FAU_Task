"""Step 2, traffic intelligence: turn tracks into traffic statistics and the intersection's state over time.

    python scripts/run_intelligence.py --data-root /content/drive/MyDrive/FAU_Task_data --clip full2025

Needs <data-root>/tracks/<clip>_tracks.csv (scripts/run_tracking.py). Writes <data-root>/results/intelligence/<clip>/:
  signal.json                 reconstructed signal: cycle, greens, offset, how well it fits, cycle-by-cycle check
  vehicle_passes.csv          every vehicle through the junction: approach, exit, movement, stop-line time, signal
  turning_movements.csv       approach x movement counts (+ _by_period.csv)
  ped_crossings.csv           every crossing: crosswalk, start/end, signal at the start (with / against / change)
  near_misses.csv             TTC / PET near-misses (same definitions as the report), with the signal at the time
  state_per_second.csv        the intersection state each second (used by the forecasting step and the twin)
  brightness.csv              how dark the video is over time (to read the dusk / evening results with care)
  summary.md, summary.json
  figures/fig_i01..fig_i08*.png
and <data-root>/exports/<clip>/tracks_by_frame.csv (cleaned tracks, the same columns the twin export reads).
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
from traffic import intelligence as I
from traffic.config import load_clip, load_params, params_for
from traffic.export import zone_labels
from traffic.preprocess import load_tracks, prepare

COL = {"N": "#1f4e9c", "S": "#5a8fe0", "W": "#c4611a", "E": "#e8a25b", "NS": "#3b6fc4", "EW": "#d9822b",
       "change": "#d9d9d9", "with signal": "#3a9a5b", "during change": "#e0b43a", "against signal": "#d1453b"}
PHASE_LABEL = {"NS": "north-south green", "EW": "east-west green", "change": "change interval"}


def log(m):
    print(m, flush=True)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def brightness(video: Path, duration: float, every_s=15.0) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rows = []
    for t in np.arange(0, duration, every_s):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            rows.append({"t": float(t), "mean_brightness": round(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()), 1)})
    cap.release()
    return pd.DataFrame(rows)


def shade_phases(ax, sig, t0, t1, y0=0, y1=1, alpha=0.18):
    """Shade signal phases between t0 and t1 on a time axis."""
    if not sig.get("ok"):
        return
    ts = np.arange(t0, t1, 0.25)
    ph, _, _ = I.phase_at(ts, sig)
    start = 0
    for i in range(1, len(ts) + 1):
        if i == len(ts) or ph[i] != ph[start]:
            ax.axvspan(ts[start], ts[min(i, len(ts) - 1)], ymin=y0, ymax=y1, color=COL[ph[start]], alpha=alpha, lw=0)
            start = i


def cycle_bands(ax, sig):
    C, ns, cl, ew = sig["cycle_s"], sig["ns_green_s"], sig["clearance_s"], sig["ew_green_s"]
    for a, b, k in [(0, ns, "NS"), (ns, ns + cl, "change"), (ns + cl, ns + cl + ew, "EW"), (ns + cl + ew, C, "change")]:
        ax.axvspan(a, b, color=COL[k], alpha=0.16, lw=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--skip-near-misses", action="store_true")
    ap.add_argument("--cycle-range", nargs=2, type=float, default=[60, 150])
    a = ap.parse_args()
    c = load_clip(REPO / "configs" / f"{a.clip}.yaml")
    prm = params_for(c.raw, load_params())
    periods = c.raw.get("periods") or {}
    out = a.data_root / "results" / "intelligence" / a.clip
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- tracks
    raw, meta = load_tracks(tracks_csv(a.data_root, a.clip))
    df, summ, info = prepare(raw, meta, c.zones, prm, c.scale_px_per_m)
    ppm, duration = info["px_per_m"], info["duration_s"]
    log(f"{a.clip}: {duration / 60:.1f} min, {summ.shape[0]} tracks, scale {ppm:.2f} px/m")

    exp = a.data_root / "exports" / a.clip
    exp.mkdir(parents=True, exist_ok=True)
    e = df.copy()
    e["x_m"], e["y_m"] = (e["sx"] / ppm).round(3), (e["sy"] / ppm).round(3)
    e["zone"] = zone_labels(e, c.zones, prm["zones"]["sidewalk_band_m"] * ppm)
    e[["frame", "time_s", "track_id", "cls", "category", "conf", "x1", "y1", "x2", "y2", "sx", "sy", "x_m", "y_m",
       "vx", "vy", "speed_mps", "zone"]].round(3).to_csv(exp / "tracks_by_frame.csv", index=False)

    # ---------------------------------------------------------------- vehicles and signal
    p = I.passes(df, c.zones)
    sig = I.fit_signal(p, duration, cycle_range=tuple(a.cycle_range))
    if sig.get("ok"):
        log(f"signal: cycle {sig['cycle_s']} s, north-south green {sig['ns_green_s']} s, east-west green "
            f"{sig['ew_green_s']} s, {sig['entries_on_green_pct']}% of entries on green, "
            f"cycle-by-cycle shift median {sig['drift']['median_abs_shift_s']} s")
        ph, _, _ = I.phase_at(p["t_in"].to_numpy(), sig)
        p["signal_at_entry"] = ph
        p["on_green"] = ph == p["approach"].map(I.PHASE_OF).to_numpy()
    else:
        log(f"signal could not be fitted: {sig.get('reason')}")
    p["period"] = I.period_of(p["t_in"], periods)
    p.to_csv(out / "vehicle_passes.csv", index=False)
    turns = I.turning_table(p)
    turns.to_csv(out / "turning_movements.csv")
    if periods:
        tp = (p[p["exit"].notna()].groupby(["period", "approach", "movement"]).size().unstack(fill_value=0))
        tp.to_csv(out / "turning_movements_by_period.csv")

    # ---------------------------------------------------------------- pedestrians
    # first pass gives each crossing its start relative to the vehicle green; from those, estimate how early
    # the walk signal comes on, then classify every crossing against the pedestrian signal
    lpi = I.walk_lead(I.ped_crossings(df, c.zones, sig, ppm)) if sig.get("ok") else {}
    if sig.get("ok"):
        sig["walk_lead_s"] = lpi["walk_lead_s"]
        log(f"pedestrian walk signal starts about {lpi['walk_lead_s']} s before the vehicle green (n = {lpi['n']})")
    cross = I.ped_crossings(df, c.zones, sig, ppm)
    cross["period"] = I.period_of(cross["t_start"], periods)
    cross.to_csv(out / "ped_crossings.csv", index=False)

    # ---------------------------------------------------------------- near-misses
    events = pd.DataFrame(columns=["time_s"])
    all_events = events
    if not a.skip_near_misses:
        from traffic import conflicts as Cf
        acfg = yaml.safe_load(open(REPO / "configs" / "accident.yaml"))
        obj = Cf.object_table(df, c.zones, info, acfg)
        events = Cf.build_events(obj, Cf.ttc_conflicts(obj, acfg), Cf.pet_conflicts(obj, acfg), acfg, a.clip, info["fps"])
        if len(events):
            if sig.get("ok"):
                events["signal"], events["signal_elapsed_s"], _ = I.phase_at(events["time_s"].to_numpy(), sig)
            events["period"] = I.period_of(events["time_s"], periods)
            events["trusted"] = True
            vv_ok = (c.raw.get("near_misses") or {}).get("vehicle_vehicle_periods")
            if vv_ok is not None:
                events.loc[(events["pair_type"] == "vehicle-vehicle") & ~events["period"].isin(vv_ok), "trusted"] = False
        events.to_csv(out / "near_misses.csv", index=False)
        n_set = int((~events["trusted"]).sum()) if len(events) else 0
        log(f"near-misses: {len(events)} ({n_set} set aside as unreliable, see configs/{a.clip}.yaml)")
    all_events = events
    events = events[events["trusted"]] if len(events) and "trusted" in events else events

    # ---------------------------------------------------------------- state per second
    st = I.state_per_second(df, c.zones, p, cross, events, sig, prm, ppm, duration, periods)
    st.to_csv(out / "state_per_second.csv", index=False)
    video = a.data_root / c.video
    if video.exists():
        br = brightness(video, duration)
    elif (out / "brightness.csv").exists():
        br = pd.read_csv(out / "brightness.csv")          # keep the earlier measurement
    else:
        br = pd.DataFrame(columns=["t", "mean_brightness"])
    br.to_csv(out / "brightness.csv", index=False)

    # ---------------------------------------------------------------- summary
    per = list(periods) or ["all"]
    mins = {k: ((periods[k][1] - periods[k][0]) / 60 if periods else duration / 60) for k in per}
    by_period = {}
    for k in per:
        pk, ck = p[p["period"] == k], cross[cross["period"] == k]
        rel = ck["relation"].value_counts(normalize=True).mul(100).round(1).to_dict() if "relation" in ck else {}
        by_period[k] = {
            "minutes": round(mins[k], 1),
            "vehicles_per_min": round(len(pk) / mins[k], 1),
            "crossings_per_min": round(len(ck) / mins[k], 1),
            "crossings_by_signal_pct": rel,
            "near_misses": int((events.get("period") == k).sum()) if len(events) else 0,
            "near_misses_set_aside": int(((all_events.get("period") == k) & ~all_events["trusted"]).sum()) if len(all_events) and "trusted" in all_events else 0,
            "mean_brightness": round(float(br.loc[I.period_of(br["t"], periods) == k, "mean_brightness"].mean()), 1) if len(br) else None,
        }
    summary = {"clip": a.clip, "minutes": round(duration / 60, 1), "vehicle_passes": int(len(p)),
               "pedestrian_crossings": int(len(cross)), "near_misses": int(len(events)),
               "near_misses_set_aside": int(len(all_events) - len(events)),
               "signal": {k: v for k, v in sig.items() if k != "drift"} | ({"drift": {k: v for k, v in sig["drift"].items() if k != "windows"}} if sig.get("ok") else {}),
               "leading_pedestrian_interval": lpi,
               "turning_movements": turns.to_dict(orient="index"),
               "by_period": by_period}
    (out / "signal.json").write_text(json.dumps(sig, indent=2, default=float))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_md(out / "summary.md", summary, turns)

    # ---------------------------------------------------------------- figures
    figures(fig_dir, sig, p, cross, events, st, br, periods, turns, duration)
    log(f"done -> {out}")


def write_md(path, s, turns):
    L = [f"# Traffic intelligence: {s['clip']} ({s['minutes']} min)", ""]
    g = s["signal"]
    if g.get("ok"):
        L += ["## Signal (reconstructed from vehicle movements)",
              f"- Cycle: **{g['cycle_s']} s**, north-south green about **{g['ns_green_s']} s**, east-west green about "
              f"**{g['ew_green_s']} s**, {g['clearance_s']} s change interval between them (assumed).",
              f"- {g['entries_on_green_pct']}% of vehicles entered on their green, {g['entries_on_change_pct']}% during "
              f"the change interval, {g['entries_outside_green_pct']}% outside both.",
              f"- Fixed-time check: re-fitting the start of green every 3 cycles moves it by a median of "
              f"{g['drift']['median_abs_shift_s']} s (largest {g['drift']['max_abs_shift_s']} s).", ""]
    l = s["leading_pedestrian_interval"]
    if l.get("median_start_vs_vehicle_green_s") is not None:
        L += ["## Pedestrian signal", f"- The walk signal appears to come on about **{l['walk_lead_s']} s before** "
              f"the vehicles move (a leading pedestrian interval): people who step off the curb near the green start "
              f"a median of {l['median_start_vs_vehicle_green_s']} s relative to the first vehicles "
              f"({l['share_before_vehicle_green_pct']}% before them, n = {l['n']}).",
              "- Crossings are classified against this pedestrian signal: walk from that head start until the vehicle "
              "green ends, then the change interval.", ""]
    L += ["## Turning movements (vehicles)", turns.to_markdown(), "",
          "## By lighting period", "| period | min | vehicles/min | crossings/min | with signal % | against % | near-misses | set aside | brightness |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in s["by_period"].items():
        r = v["crossings_by_signal_pct"]
        L.append(f"| {k} | {v['minutes']} | {v['vehicles_per_min']} | {v['crossings_per_min']} | "
                 f"{r.get('with signal', '')} | {r.get('against signal', '')} | {v['near_misses']} | {v['near_misses_set_aside']} | {v['mean_brightness']} |")
    L += ["", "Pedestrian numbers after dark depend on how well the detector sees people in low light: "
          "check them against the hand counts per period before reading them as real changes.",
          "Near-misses set aside: vehicle-vehicle events outside the periods where they were checked as reliable "
          "(see the clip config); they stay in near_misses.csv with trusted = False."]
    path.write_text("\n".join(L))


def figures(fd, sig, p, cross, events, st, br, periods, turns, duration):
    ok = sig.get("ok")
    # i01: everything folded onto one cycle
    if ok:
        C = sig["cycle_s"]
        bins = np.arange(0, C + 1, 1)
        fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
        u = np.mod(p["t_in"] - sig["offset_s"], C)
        for a_ in ax:
            cycle_bands(a_, sig)
        ax[0].hist([u[p["approach"] == x] for x in I.APPROACHES], bins=bins, stacked=True,
                   color=[COL[x] for x in I.APPROACHES], label=[f"from {I.NAMES[x]}" for x in I.APPROACHES])
        ax[0].set_ylabel("vehicles entering"); ax[0].legend(fontsize=8, ncol=4, loc="upper right")
        ax[0].set_title(f"Signal reconstructed from vehicle movements: cycle {C} s "
                        f"(shaded: blue = north-south green, orange = east-west green, grey = change)", fontsize=10)
        if len(cross):
            uc = np.mod(cross["t_start"] - sig["offset_s"], C)
            grp = cross["crosswalk"].map(I.CROSSWALK_PHASE)
            ax[1].hist([uc[grp == "NS"], uc[grp == "EW"]], bins=bins, stacked=True, color=[COL["NS"], COL["EW"]],
                       label=["west and east crosswalks (cross the east-west street)",
                              "north and south crosswalks (cross the north-south street)"])
            ax[1].set_ylabel("crossings starting"); ax[1].legend(fontsize=8, loc="upper right")
        if len(events):
            ue = np.mod(events["time_s"] - sig["offset_s"], C)
            ax[2].hist(ue, bins=np.arange(0, C + 3, 3), color="#d1453b")
        ax[2].set_ylabel("near-misses"); ax[2].set_xlabel("seconds into the cycle (0 = start of north-south green)")
        save(fig, fd / "fig_i01_signal_cycle.png")

        # i02: timelines, one window per period
        wins = [(k, a0 + 60, min(a0 + 300, b0)) for k, (a0, b0) in periods.items()] or [("all", 0, min(240, duration))]
        fig, ax = plt.subplots(len(wins), 1, figsize=(12, 2.6 * len(wins)), squeeze=False)
        rows = I.APPROACHES + ["west/east crosswalks", "north/south crosswalks"]
        for a_, (k, t0, t1) in zip(ax[:, 0], wins):
            shade_phases(a_, sig, t0, t1, alpha=0.2)
            for i, x in enumerate(I.APPROACHES):
                tt = p.loc[(p["approach"] == x) & p["t_in"].between(t0, t1), "t_in"]
                a_.scatter(tt, np.full(len(tt), i), marker="|", s=160, color=COL[x])
            for j, grp in enumerate(["NS", "EW"]):
                tt = cross.loc[(cross["crosswalk"].map(I.CROSSWALK_PHASE) == grp) & cross["t_start"].between(t0, t1), "t_start"]
                a_.scatter(tt, np.full(len(tt), 4 + j), marker="o", s=14, color=COL[grp])
            a_.set_yticks(range(len(rows)), [f"vehicles from {I.NAMES[x]}" for x in I.APPROACHES] + rows[4:], fontsize=8)
            a_.set_xlim(t0, t1); a_.set_ylim(-0.7, len(rows) - 0.3); a_.invert_yaxis()
            a_.set_title(f"{k}: {t0 / 60:.0f}-{t1 / 60:.0f} min (shading = reconstructed signal)", fontsize=10)
        ax[-1, 0].set_xlabel("time in video (s)")
        fig.tight_layout()
        save(fig, fd / "fig_i02_signal_timeline.png")

        # i03: fixed-time check
        w = pd.DataFrame(sig["drift"]["windows"])
        if len(w):
            fig, a_ = plt.subplots(figsize=(10, 3))
            a_.axhline(0, color="#888", lw=1)
            a_.plot(w["window_start_s"] / 60, w["shift_s"], marker="o", color="#3b6fc4")
            a_.set_ylim(-11, 11); a_.set_xlabel("minute"); a_.set_ylabel("shift of green start (s)")
            a_.set_title("Is the signal fixed-time? Start of green re-fitted every 3 cycles (0 = same timing all along)", fontsize=10)
            save(fig, fd / "fig_i03_signal_fixed_time_check.png")

    # i04: turning movements
    tm = turns.drop(columns="total", errors="ignore")
    if len(tm):
        order = [m for m in ["through", "left", "right", "U-turn", "unknown"] if m in tm.columns]
        fig, a_ = plt.subplots(figsize=(8, 3.6))
        left = np.zeros(len(tm))
        cm = {"through": "#3b6fc4", "left": "#d9822b", "right": "#3a9a5b", "U-turn": "#9467bd", "unknown": "#999"}
        for m in order:
            a_.barh([f"from {I.NAMES[x]}" for x in tm.index], tm[m], left=left, color=cm[m], label=m)
            left += tm[m].to_numpy()
        for i, v in enumerate(left):
            a_.text(v + 1, i, str(int(v)), va="center", fontsize=9)
        a_.invert_yaxis(); a_.set_xlabel("vehicles"); a_.legend(fontsize=8, ncol=len(order), loc="lower right")
        a_.set_title("Turning movements by approach", fontsize=10)
        save(fig, fd / "fig_i04_turning_movements.png")

    # i05: flows over time
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.4, 1]})
    m = st.assign(minute=st["t"] // 60)
    for x in I.APPROACHES:
        ax[0].plot(m.groupby("minute")[f"{x}_entries"].sum(), marker=".", color=COL[x], label=f"from {I.NAMES[x]}")
    ax[0].set_ylabel("vehicles / min"); ax[0].legend(fontsize=8, ncol=4)
    ax[1].plot(m.groupby("minute")["crossings_started"].sum(), marker=".", color="#555", label="crossings started")
    ax[1].plot(m.groupby("minute")["pedestrians_in_view"].mean(), color="#e0301e", label="pedestrians in view (average)")
    ax[1].set_ylabel("people"); ax[1].legend(fontsize=8)
    ax[2].bar(m.groupby("minute")["near_misses"].sum().index, m.groupby("minute")["near_misses"].sum(), color="#d1453b")
    ax[2].set_ylabel("near-misses")
    if len(br):
        ax[3].plot(br["t"] / 60, br["mean_brightness"], color="#444")
    ax[3].set_ylabel("brightness"); ax[3].set_xlabel("minute")
    for a_ in ax:
        for k, (a0, b0) in periods.items():
            a_.axvline(a0 / 60, color="#bbb", lw=0.8, ls="--")
    for k, (a0, b0) in periods.items():
        ax[0].text((a0 + b0) / 120, ax[0].get_ylim()[1] * 0.95, k, ha="center", va="top", fontsize=9, color="#666")
    ax[0].set_title("Traffic over the recording", fontsize=10)
    save(fig, fd / "fig_i05_flows_over_time.png")

    # i06: crossings and the signal
    if "relation" in cross and len(cross):
        rel = ["with signal", "during change", "against signal"]
        groups = [(k, cross[cross["period"] == k]) for k in (periods or {"all": None})]
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        t = cross.groupby("crosswalk")["relation"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=rel, fill_value=0) * 100
        t.plot.barh(stacked=True, ax=ax[0], color=[COL[r] for r in rel], legend=False)
        ax[0].set_xlabel("% of crossings"); ax[0].set_title("Crossings by signal at the start, per crosswalk", fontsize=10)
        t2 = pd.DataFrame({k: g["relation"].value_counts(normalize=True).reindex(rel, fill_value=0) * 100 for k, g in groups}).T
        t2.plot.barh(stacked=True, ax=ax[1], color=[COL[r] for r in rel])
        ax[1].set_xlabel("% of crossings"); ax[1].set_title("Per lighting period", fontsize=10); ax[1].legend(fontsize=8)
        save(fig, fd / "fig_i06_crossings_and_signal.png")

    # i07: queues and waiting over the cycle
    if ok:
        C = sig["cycle_s"]
        u = np.floor(np.mod(st["t"] + 0.5 - sig["offset_s"], C)).astype(int)
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        for a_ in ax:
            cycle_bands(a_, sig)
        for x in I.APPROACHES:
            ax[0].plot(st.groupby(u)[f"{x}_waiting"].mean(), color=COL[x], label=f"from {I.NAMES[x]}")
        ax[0].set_title("Vehicles waiting at the stop line (visible part of each approach)", fontsize=10)
        ax[0].set_xlabel("seconds into the cycle"); ax[0].legend(fontsize=8)
        cc = {"NW": "#7b3294", "NE": "#c2a5cf", "SW": "#008837", "SE": "#a6dba0"}
        for k in I.CORNERS:
            ax[1].plot(st.groupby(u)[f"{k}_waiting"].mean(), color=cc[k], label=f"{k} corner")
        ax[1].set_title("People waiting at each corner", fontsize=10)
        ax[1].set_xlabel("seconds into the cycle"); ax[1].legend(fontsize=8)
        save(fig, fd / "fig_i07_waiting_over_cycle.png")


if __name__ == "__main__":
    main()
