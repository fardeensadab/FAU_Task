"""Step 4, the simulation twin: SUMO model of the intersection, calibrated and validated on the real video,
then used for what-if scenarios.

    pip install eclipse-sumo sumolib            (SUMO itself; no separate install needed)
    python scripts/run_simulation.py --data-root <folder> --clip full2025              # everything
    python scripts/run_simulation.py --data-root <folder> --clip full2025 --steps calibrate

Needs Step 2 results (results/intelligence/<clip>) and the tracks. Settings: configs/sim_<clip>.yaml.
Steps (results/simulation/<clip>/):
  calibrate   driver settings fitted on video minutes 0-15 (calibration.csv, calibrated.json)
  validate    5 runs compared with the measurements on minutes 15-30 (validation.csv, fig_s01, fig_s02)
  scenarios   what-ifs, 10 runs each, against the baseline (scenarios.csv, scenarios_summary.csv, fig_s03)
  twin        the first run of each scenario for the replay twin (twin/)
Near-misses in the simulation use the same code and thresholds as the real video (TTC / PET), on trajectories
converted to camera coordinates; they are scored at 5 Hz.
Pedestrian crossings are measured the same way in both, with the crossing starting when the person starts to walk
across (people waiting at the corner stand inside the drawn crosswalk area; Step 2 counts from when they step in).
"""
import argparse
import itertools
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import yaml

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
from traffic import conflicts as Cf
from traffic import intelligence as I
from traffic import simulation as Sm
from traffic.config import load_clip, load_params, params_for

APPS = ["N", "S", "W", "E"]
TRAIN, TEST = (0, 900), (900, 1800)
STANDING_MPS = 0.6          # below this speed along the crosswalk a person is waiting, not crossing


def hard_braking(d: pd.DataFrame) -> float:
    """1st percentile of vehicle acceleration (speed change over 1 s, m/s^2): how hard the hardest braking is."""
    v = d[(d["category"] == "vehicle_moving") & (d["x1"] > 15) & (d["y1"] > 15) & (d["x2"] < 817) & (d["y2"] < 817)]
    out = []
    for _, g in v.sort_values(["track_id", "time_s"]).groupby("track_id"):
        t, s = g["time_s"].to_numpy(), g["speed_mps"].to_numpy()
        j = np.searchsorted(t, t + 1.0)
        ok = j < len(t)
        out.append((s[j[ok]] - s[ok]) / (t[j[ok]] - t[ok]))
    return float(np.percentile(np.concatenate(out), 1)) if out else np.nan


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------- context shared by worker processes
class Ctx:
    def __init__(self, data_root: Path, clip: str):
        self.data_root, self.clip = data_root, clip
        self.c = load_clip(REPO / "configs" / f"{clip}.yaml")
        self.cfg = yaml.safe_load(open(REPO / "configs" / f"sim_{clip}.yaml"))
        self.prm = params_for(self.c.raw, load_params())
        self.acfg = yaml.safe_load(open(REPO / "configs" / "accident.yaml"))
        self.ppm = self.c.scale_px_per_m
        self.H = 832 / self.ppm
        self.periods = self.c.raw["periods"]
        R = data_root / "results" / "intelligence" / clip
        self.sig = json.loads((R / "signal.json").read_text())
        self.vp = pd.read_csv(R / "vehicle_passes.csv")
        self.state = pd.read_csv(R / "state_per_second.csv")
        nm = pd.read_csv(R / "near_misses.csv")
        self.nm = nm[nm["trusted"]] if "trusted" in nm else nm
        self.out = data_root / "results" / "simulation" / clip
        self.W = self.cfg["simulation"]["warmup_s"]
        vc = self.out / "video_crossings.csv"          # written by the build step
        self.cross = pd.read_csv(vc) if vc.exists() else pd.read_csv(R / "ped_crossings.csv")
        vk = self.out / "video_kinematics.json"
        self.kin = json.loads(vk.read_text())["hard_braking_mps2"] if vk.exists() else {}
        # share of people crossing against the signal per period, measured the way the simulation is measured
        if "relation" in self.cross:
            self.cfg["pedestrians"]["against_signal"] = {
                p: float((g["relation"] == "against signal").mean()) for p, g in self.cross.groupby("period")}


def video_extras(ctx: Ctx):
    """From the video tracks: cyclists' approaches and movements (same stop-line logic as vehicles), and the
    pedestrian crossings measured the way the simulation is measured."""
    from traffic.preprocess import load_tracks, prepare
    if all((ctx.out / f).exists() for f in ("bike_passes.csv", "video_crossings.csv", "video_kinematics.json")):
        return
    raw, meta = load_tracks(tracks_csv(ctx.data_root, ctx.clip))
    df, _, _ = prepare(raw, meta, ctx.c.zones, ctx.prm, ctx.c.scale_px_per_m)
    f = df[df["category"] == "fast_mover"].copy()
    f["category"] = "vehicle_moving"
    ctx.out.mkdir(parents=True, exist_ok=True)
    I.passes(f, ctx.c.zones).to_csv(ctx.out / "bike_passes.csv", index=False)
    vc = I.ped_crossings(df, ctx.c.zones, ctx.sig, ctx.ppm, standing_mps=STANDING_MPS)
    vc["period"] = I.period_of(vc["t_start"], ctx.periods)
    vc.to_csv(ctx.out / "video_crossings.csv", index=False)
    ctx.cross = vc
    kin = {w: hard_braking(df[(df["time_s"] >= a) & (df["time_s"] < b)]) for w, (a, b) in (("train", TRAIN), ("test", TEST))}
    (ctx.out / "video_kinematics.json").write_text(json.dumps({"hard_braking_mps2": kin}, indent=2))


# ---------------------------------------------------------------- one run
def simulate(ctx: Ctx, scen: dict, calib: dict, seed: int, end_video_s: float, workdir: Path, keep=False) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    net = (Sm.build_network(ctx.cfg, ctx.H, workdir / "net", calib["turn_accel"]) if calib.get("turn_accel")
           else ctx.out / "network" / "net.net.xml")
    links = Sm.link_groups(net)
    tls = Sm.tls_program(links, ctx.sig, ctx.cfg["signal"], scen, ctx.W, workdir / "tls.add.xml")
    bp = pd.read_csv(ctx.out / "bike_passes.csv")
    rt = Sm.write_demand(workdir / "routes.rou.xml", ctx.cfg, ctx.vp, bp, ctx.cross, ctx.periods, ctx.W, scen, calib, ctx.H)
    r = Sm.run(net, rt, tls, workdir, ctx.W + end_video_s, seed, ctx.W)
    d = Sm.fcd_to_tracks(r["fcd"], ctx.H, ctx.ppm, ctx.W)
    ti = r["tripinfo"]
    if not keep:
        r["fcd"].unlink(missing_ok=True)
    return {"tracks": d, "tripinfo": ti, "teleports": r["teleports"]}


def measure(ctx: Ctx, d: pd.DataFrame, windows: dict, sig: dict, conflicts: bool, tripinfo: Path | None = None,
            duration: float = 1800) -> dict:
    """The same measurements as the real video, per time window."""
    p = I.passes(d, ctx.c.zones)
    cross = I.ped_crossings(d, ctx.c.zones, sig, ctx.ppm, standing_mps=STANDING_MPS)
    st = I.state_per_second(d, ctx.c.zones, p, cross, None, sig, ctx.prm, ctx.ppm, duration, {})
    ev = pd.DataFrame(columns=["time_s", "pair_type"])
    if conflicts:
        d5 = d[d["frame"] % 2 == 0]                                    # 5 Hz
        info = {"px_per_m": ctx.ppm, "fps": 10.0, "fps_eff": 5.0, "duration_s": duration}
        obj = Cf.object_table(d5, ctx.c.zones, info, ctx.acfg)
        ev = Cf.build_events(obj, Cf.ttc_conflicts(obj, ctx.acfg), Cf.pet_conflicts(obj, ctx.acfg), ctx.acfg, "sim", 5.0)
    out = {}
    for w, (a, b) in windows.items():
        out[w] = summarize(p, cross, st, ev, a, b, sig)
        out[w]["hard_braking_mps2"] = hard_braking(d[(d["time_s"] >= a) & (d["time_s"] < b)])
        if tripinfo is not None:
            out[w].update(Sm.tripinfo(tripinfo, ctx.W, a, b))
    return out


def summarize(p, cross, st, ev, a, b, sig) -> dict:
    q = p[(p["t_in"] >= a) & (p["t_in"] < b)]
    m = {"minutes": (b - a) / 60}
    for app in APPS:
        m[f"passes_{app}"] = int((q["approach"] == app).sum())
    for mv in ("through", "left", "right"):
        m[f"speed_{mv}_kmh"] = float(q.loc[q["movement"] == mv, "speed_at_stop_line_kmh"].median()) if (q["movement"] == mv).any() else np.nan
    c = cross[(cross["t_start"] >= a) & (cross["t_start"] < b)]
    m["crossings"] = int(len(c))
    m["against_pct"] = float(100 * (c["relation"] == "against signal").mean()) if len(c) and "relation" in c else np.nan
    m["crossing_speed_mps"] = float((c["distance_m"] / (c["t_end"] - c["t_start"])).median()) if len(c) else np.nan
    s = st[(st["t"] >= a) & (st["t"] < b)]
    u = np.floor(np.mod(s["t"] + 0.5 - sig["offset_s"], sig["cycle_s"])).astype(int)
    m["queue_profile"] = {app: s.groupby(u)[f"{app}_waiting"].mean().reindex(range(int(sig["cycle_s"]) + 1)).tolist() for app in APPS}
    m["corner_waiting_mean"] = float(s[[f"{k}_waiting" for k in I.CORNERS]].sum(axis=1).mean())
    e = ev[(ev["time_s"] >= a) & (ev["time_s"] < b)] if len(ev) else ev
    # Footprints overlapping (gap 0) would be a collision. None happened in the video; in SUMO they happen because
    # vehicles and pedestrians do not physically block each other inside the junction. Counted apart, not as
    # near-misses.
    if len(e) and "min_gap_m" in e:
        ov = e["min_gap_m"].fillna(1.0) <= 0.05
        m["overlaps"] = int(ov.sum())
        e = e[~ov]
    else:
        m["overlaps"] = 0
    for pt in ("pedestrian-vehicle", "cyclist-vehicle", "vehicle-vehicle"):
        m[f"nm_{pt}"] = int((e["pair_type"] == pt).sum()) if len(e) else 0
    m["nm_vru"] = m["nm_pedestrian-vehicle"] + m["nm_cyclist-vehicle"]
    return m


def real_summary(ctx: Ctx, a, b) -> dict:
    m = summarize(ctx.vp, ctx.cross, ctx.state, ctx.nm.copy(), a, b, ctx.sig)
    w = "train" if (a, b) == TRAIN else "test" if (a, b) == TEST else None
    m["hard_braking_mps2"] = ctx.kin.get(w, np.nan)
    return m


def queue_rmse(sim_prof: dict, real_prof: dict) -> float:
    err = []
    for app in APPS:
        s, r = np.array(sim_prof[app], float), np.array(real_prof[app], float)
        ok = ~np.isnan(s) & ~np.isnan(r)
        err.append(np.sqrt(np.mean((s[ok] - r[ok]) ** 2)))
    return float(np.mean(err))


def loss(sim: dict, real: dict) -> dict:
    sp = np.nanmean([abs(sim[f"speed_{mv}_kmh"] - real[f"speed_{mv}_kmh"]) / real[f"speed_{mv}_kmh"] for mv in ("through", "left", "right")])
    qr = queue_rmse(sim["queue_profile"], real["queue_profile"])
    tp = np.mean([abs(sim[f"passes_{a}"] - real[f"passes_{a}"]) / max(real[f"passes_{a}"], 1) for a in APPS])
    hb = abs(sim["hard_braking_mps2"] - real["hard_braking_mps2"]) / abs(real["hard_braking_mps2"]) \
        if np.isfinite(real.get("hard_braking_mps2", np.nan)) else 0.0
    return {"speed_err": float(sp), "queue_rmse": qr, "throughput_err": float(tp), "braking_err": float(hb),
            "loss": float(sp + qr + tp + hb)}


# ---------------------------------------------------------------- workers (top level, for process pools)
def _job_calib(args):
    data_root, clip, calib, seed, wd = args
    ctx = Ctx(data_root, clip)
    r = simulate(ctx, {}, calib, seed, TRAIN[1], Path(wd))
    m = measure(ctx, r["tracks"], {"train": TRAIN}, ctx.sig, conflicts=False, tripinfo=r["tripinfo"], duration=TRAIN[1])["train"]
    m["teleports"] = r["teleports"]
    shutil.rmtree(wd, ignore_errors=True)
    return calib, m


def _job_full(args):
    data_root, clip, scen_name, scen, calib, seed, wd, keep = args
    ctx = Ctx(data_root, clip)
    r = simulate(ctx, scen, calib, seed, 1800, Path(wd), keep=keep)
    m = measure(ctx, r["tracks"], {"train": TRAIN, "test": TEST, "all": (0, 1800)}, ctx.sig, conflicts=True, tripinfo=r["tripinfo"])
    for w in m:
        m[w]["teleports"] = r["teleports"]
    if keep:
        r["tracks"].to_pickle(Path(wd) / "tracks.pkl")
    else:
        shutil.rmtree(wd, ignore_errors=True)
    return scen_name, seed, m


# ---------------------------------------------------------------- steps
def step_build(ctx: Ctx):
    Sm.build_network(ctx.cfg, ctx.H, ctx.out / "network")
    video_extras(ctx)
    log("network built")


def step_calibrate(ctx: Ctx, workers: int):
    real = real_summary(ctx, *TRAIN)
    g = ctx.cfg["calibration"]["grid"]
    base = {"against_factor": 0.75, "ped_speed_scale": 1.15}   # pedestrians are fitted in stage 2
    keys = ["crossing_gap_m", "impatience", "tau", "speed_factor", "accel", "decel", "turn_accel"]
    grid_a = [dict(base, **dict(zip(keys, v))) for v in itertools.product(*[g[k] for k in keys])]
    seeds = [1, 2]                                         # two seeds per setting, averaged, against noise
    jobs = [(ctx.data_root, ctx.clip, cal, s, str(ctx.out / "tmp" / f"cal{i}_{s}")) for i, cal in enumerate(grid_a) for s in seeds]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, (cal, m) in enumerate(ex.map(_job_calib, jobs)):
            if i % 20 == 0:
                log(f"  calibration run {i + 1}/{len(jobs)}")
            rows.append({**cal, **loss(m, real), "against_pct": m["against_pct"], "vehicle_delay_s": m["vehicle_delay_s"],
                         "crossing_speed_mps": m["crossing_speed_mps"], "hard_braking_mps2": m["hard_braking_mps2"]})
    tab = pd.DataFrame(rows).groupby(keys + ["against_factor", "ped_speed_scale"], as_index=False).mean(numeric_only=True).sort_values("loss")
    best = tab.iloc[0][keys].to_dict()
    log(f"stage 1 best: {best} loss {tab.iloc[0]['loss']:.3f}")
    # stage 2: share of red-light walkers, to match the measured share of crossings against the signal
    # stage 2: pedestrians. Share of red-light walkers (to match the share of crossings against the signal) and
    # walking speed (to match the crossing speed measured the same way as in the video)
    grid_b = [dict(best, against_factor=af, ped_speed_scale=ps) for af in g["against_factor"] for ps in g["ped_speed_scale"]]
    jobs = [(ctx.data_root, ctx.clip, cal, s, str(ctx.out / "tmp" / f"af{i}_{s}")) for i, cal in enumerate(grid_b) for s in seeds]
    rows2 = []
    with ProcessPoolExecutor(workers) as ex:
        for cal, m in ex.map(_job_calib, jobs):
            rows2.append({**cal, **loss(m, real), "against_pct": m["against_pct"], "vehicle_delay_s": m["vehicle_delay_s"],
                          "crossing_speed_mps": m["crossing_speed_mps"]})
    tab2 = pd.DataFrame(rows2).groupby(keys + ["against_factor", "ped_speed_scale"], as_index=False).mean(numeric_only=True)
    tab2["ped_err"] = ((tab2["against_pct"] - real["against_pct"]).abs() / max(real["against_pct"], 1)
                       + (tab2["crossing_speed_mps"] - real["crossing_speed_mps"]).abs() / real["crossing_speed_mps"])
    best2 = tab2.sort_values(["ped_err", "loss"]).iloc[0]
    fitted = {k: float(best2[k]) for k in keys + ["against_factor", "ped_speed_scale"]}
    pd.concat([tab.assign(stage=1), tab2.assign(stage=2)]).round(4).to_csv(ctx.out / "calibration.csv", index=False)
    (ctx.out / "calibrated.json").write_text(json.dumps({"fitted": fitted, "real_train": {k: v for k, v in real.items() if k != "queue_profile"}}, indent=2, default=float))
    log(f"calibrated: {fitted}")
    return fitted


def run_many(ctx: Ctx, scens: dict, calib: dict, seeds, workers: int, keep_first=False):
    jobs = []
    for name, sc in scens.items():
        for s in seeds:
            keep = keep_first and s == seeds[0]
            jobs.append((ctx.data_root, ctx.clip, name, sc, calib, s, str(ctx.out / "runs" / f"{name}_seed{s}"), keep))
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for name, s, m in ex.map(_job_full, jobs):
            res.append((name, s, m))
            log(f"  {name} seed {s} done")
    return res


def flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "queue_profile"}


def step_validate(ctx: Ctx, calib: dict, seeds, workers: int):
    res = run_many(ctx, {"baseline": {}}, calib, seeds, workers, keep_first=True)
    rows = []
    for _, s, m in res:
        for w in ("train", "test"):
            rows.append({"source": "simulation", "seed": s, "window": w, **flat(m[w]),
                         "queue_rmse": queue_rmse(m[w]["queue_profile"], real_summary(ctx, *(TRAIN if w == "train" else TEST))["queue_profile"])})
    for w, (a, b) in (("train", TRAIN), ("test", TEST)):
        rows.append({"source": "video", "seed": None, "window": w, **flat(real_summary(ctx, a, b))})
    v = pd.DataFrame(rows)
    v.round(4).to_csv(ctx.out / "validation.csv", index=False)
    (ctx.out / "validation_queues.json").write_text(json.dumps([m["test"]["queue_profile"] for _, _, m in res]))
    figs_validation(ctx, v)
    return v


def step_scenarios(ctx: Ctx, calib: dict, seeds, workers: int):
    scens = ctx.cfg["scenarios"]
    res = run_many(ctx, scens, calib, seeds, workers, keep_first=True)
    rows = [{"scenario": n, "seed": s, **flat(m["all"])} for n, s, m in res]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(ctx.out / "scenarios.csv", index=False)
    return summarize_scenarios(ctx, t)


def summarize_scenarios(ctx: Ctx, t: pd.DataFrame) -> pd.DataFrame:
    # (The share crossing against the signal is not compared: it is measured against the real signal timing, which a
    # scenario changes.)
    metrics = ["nm_vru", "nm_pedestrian-vehicle", "nm_cyclist-vehicle", "nm_vehicle-vehicle", "overlaps",
               "vehicle_delay_s", "pedestrian_delay_s"]
    summ = []
    base = t[t["scenario"] == "baseline"].set_index("seed")
    for n, g in t.groupby("scenario", sort=False):
        r = {"scenario": n, "runs": len(g)}
        g = g.set_index("seed")
        for mtr in metrics:
            x = g[mtr].astype(float)
            r[mtr] = x.mean()
            r[f"{mtr}_ci95"] = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            if n != "baseline":
                # same seeds as the baseline (same random arrivals), so compare run by run
                diff = (x - base[mtr].astype(float)).dropna()
                b0 = base[mtr].astype(float).mean()
                r[f"{mtr}_change_pct"] = 100 * diff.mean() / b0 if b0 else np.nan
                r[f"{mtr}_change_ci95_pct"] = 100 * 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) / b0 if b0 and len(diff) > 1 else np.nan
        summ.append(r)
    s = pd.DataFrame(summ)
    s.round(3).to_csv(ctx.out / "scenarios_summary.csv", index=False)
    figs_scenarios(ctx, s)
    return s


# ---------------------------------------------------------------- the replay twin
TWIN_RUNS = ["baseline", "no_head_start", "longer_head_start", "pedestrian_scramble", "demand_plus_30"]


def step_twin(ctx: Ctx):
    """One simulated run per scenario (seed 1) in the replay twin's input format: tracks like
    exports/<clip>/tracks_by_frame.csv, near-misses like Step 2's, and the signal as the simulated vehicles show it.
    scripts/make_twin_data.py --datasets sim sim_no_head_start sim_longer_head_start sim_scramble sim_demand_plus_30
    turns them into twin data."""
    out = ctx.out / "twin"
    out.mkdir(parents=True, exist_ok=True)
    for name in TWIN_RUNS:
        p = ctx.out / "runs" / f"{name}_seed1" / "tracks.pkl"
        if not p.exists():
            log(f"  no kept run for {name} (run the scenarios step first)")
            continue
        d = pd.read_pickle(p)
        d["x_m"], d["y_m"] = (d["sx"] / ctx.ppm).round(3), (d["sy"] / ctx.ppm).round(3)
        zone = np.full(len(d), None, dtype=object)
        for cw, poly in ctx.c.zones.crosswalks.items():
            zone[shapely.contains_xy(poly, d["sx"].to_numpy(), d["sy"].to_numpy())] = f"crosswalk_{cw}"
        d["zone"] = zone
        cols = ["frame", "time_s", "track_id", "category", "x1", "y1", "x2", "y2", "sx", "sy", "x_m", "y_m", "vx", "vy",
                "speed_mps", "zone"]
        d[cols].to_csv(out / f"{name}_tracks.csv", index=False)
        d5 = d[d["frame"] % 2 == 0]
        info = {"px_per_m": ctx.ppm, "fps": 10.0, "fps_eff": 5.0, "duration_s": 1800}
        obj = Cf.object_table(d5, ctx.c.zones, info, ctx.acfg)
        ev = Cf.build_events(obj, Cf.ttc_conflicts(obj, ctx.acfg), Cf.pet_conflicts(obj, ctx.acfg), ctx.acfg, "sim", 5.0)
        ev["trusted"] = ev["min_gap_m"].fillna(1.0) > 0.05            # overlaps are not near-misses (see summary)
        ev.to_csv(out / f"{name}_near_misses.csv", index=False)
        sig = I.fit_signal(I.passes(d, ctx.c.zones), 1800)
        sig = {k: v for k, v in sig.items() if k != "drift"}
        scen = ctx.cfg["scenarios"].get(name, {}) or {}
        sig["walk_lead_s"] = ctx.sig.get("walk_lead_s", 0) + scen.get("walk_lead_s", ctx.cfg["signal"]["walk_lead_s"]) \
            - ctx.cfg["signal"]["walk_lead_s"] if not scen.get("scramble_s") else 0.0
        if scen.get("scramble_s"):
            # the fit has no all-pedestrian phase, so its east-west green runs on through it: take the scramble out
            sig["scramble_s"] = scen["scramble_s"]
            sig["startup_s"] = ctx.cfg["signal"]["startup_s"]
            sig["ew_green_s"] = round(sig["cycle_s"] - sig["ns_green_s"] - 2 * sig["clearance_s"] - scen["scramble_s"], 1)
        (out / f"{name}_signal.json").write_text(json.dumps(sig, indent=1, default=float))
        log(f"  twin export {name}: {d['track_id'].nunique()} road users, {int(ev['trusted'].sum())} near-misses")


# ---------------------------------------------------------------- figures
def figs_validation(ctx, v):
    profiles = json.loads((ctx.out / "validation_queues.json").read_text())
    fd = ctx.out / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    real = real_summary(ctx, *TEST)
    C = ctx.sig["cycle_s"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
    for a_, app in zip(ax, APPS):
        for prof in profiles:
            a_.plot(prof[app], color="#3b6fc4", alpha=0.35, lw=1)
        a_.plot(real["queue_profile"][app], color="#222", lw=2, label="video")
        a_.plot([], [], color="#3b6fc4", label=f"simulation ({len(profiles)} runs)")
        a_.set_title(f"from the {I.NAMES[app]}", fontsize=10); a_.set_xlabel("seconds into the cycle"); a_.set_xlim(0, C)
    ax[0].set_ylabel("vehicles waiting"); ax[0].legend(fontsize=8)
    fig.suptitle("Validation (minutes 15-30, not used for fitting): vehicles waiting at the stop line over the signal cycle", fontsize=11)
    fig.savefig(fd / "fig_s01_validation_queues.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    t = v[v["window"] == "test"]
    sim, vid = t[t["source"] == "simulation"], t[t["source"] == "video"].iloc[0]
    items = [("passes_N", "vehicles from north"), ("passes_S", "vehicles from south"), ("passes_W", "vehicles from west"),
             ("passes_E", "vehicles from east"), ("crossings", "pedestrian crossings"), ("against_pct", "% crossing against signal"),
             ("speed_through_kmh", "through speed at stop line (km/h)"), ("speed_left_kmh", "left-turn speed (km/h)"),
             ("speed_right_kmh", "right-turn speed (km/h)"), ("hard_braking_mps2", "hardest braking (m/s², 1st pct)"),
             ("nm_pedestrian-vehicle", "pedestrian near-misses"), ("nm_cyclist-vehicle", "cyclist near-misses")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, (k, lab) in enumerate(items):
        x = sim[k].astype(float)
        rv = float(vid[k])
        if rv < 0:                                    # braking: compare magnitudes
            x, rv = -x, -rv
        ax.errorbar(x.mean() / rv if rv else np.nan, i, xerr=(x.std() / rv if rv else 0), fmt="o", color="#3b6fc4")
        fmt = ".1f" if k in ("against_pct", "hard_braking_mps2") else ".0f"
        ax.text(2.05, i, f"video {rv:{fmt}}, simulation {x.mean():{fmt}}", va="center", fontsize=8.5)
    ax.axvline(1, color="#222", lw=1.2); ax.axvspan(0.8, 1.2, color="#3a9a5b", alpha=0.08)
    ax.set_yticks(range(len(items)), [l for _, l in items]); ax.invert_yaxis(); ax.set_xlim(0, 2)
    ax.set_xlabel("simulation / video (1 = same; band = within 20%)")
    ax.set_title("Validation on minutes 15-30: simulation (mean of 5 runs, bar = spread) against the video", fontsize=10.5)
    fig.savefig(fd / "fig_s02_validation_measures.png", dpi=150, bbox_inches="tight"); plt.close(fig)


NAMES = {"baseline": "baseline (as measured)", "no_head_start": "no pedestrian head start",
         "longer_head_start": "7 s pedestrian head start", "pedestrian_scramble": "pedestrian scramble phase",
         "demand_plus_30": "30% more traffic and people"}


def figs_scenarios(ctx, s):
    fd = ctx.out / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    panels = [("nm_vru", "pedestrian and cyclist near-misses"), ("vehicle_delay_s", "vehicle delay"),
              ("pedestrian_delay_s", "pedestrian delay")]
    b = s[s["scenario"] == "baseline"].iloc[0]
    o = s[s["scenario"] != "baseline"]
    lab = [NAMES.get(n, n) for n in o["scenario"]]
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.6), sharey=True)
    for a_, (k, title) in zip(ax, panels):
        x, e = o[f"{k}_change_pct"].to_numpy(), o[f"{k}_change_ci95_pct"].to_numpy()
        sig_ = np.abs(x) > e
        a_.barh(lab, x, xerr=e, color=["#3b6fc4" if q else "#b9c7de" for q in sig_], capsize=3)
        a_.axvline(0, color="#222", lw=1)
        unit = "per 30 min" if k.startswith("nm") else "s"
        a_.set_title(f"{title}\n(baseline {b[k]:.1f} {unit})", fontsize=10)
        a_.set_xlabel("change against the baseline (%)")
    ax[0].invert_yaxis()
    fig.suptitle(f"What-if scenarios in the calibrated simulation: mean of {int(b['runs'])} runs, bars = 95% interval of the change "
                 "(pale = not clearly different from the baseline)", fontsize=10.5, y=1.08)
    fig.savefig(fd / "fig_s03_scenarios.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def write_summary(ctx, calib, v, s):
    L = ["# Simulation twin (SUMO)", "", "## Calibration (video minutes 0-15)",
         "Fitted driver and pedestrian settings: " + ", ".join(f"{k} {v_}" for k, v_ in calib.items()), ""]
    if v is not None:
        t = v[v["window"] == "test"]
        sim, vid = t[t["source"] == "simulation"], t[t["source"] == "video"].iloc[0]
        L += ["## Validation (minutes 15-30, not used for fitting; simulation = mean of 5 runs ± s.d.)", "",
              "| measure | video | simulation |", "|---|---|---|"]
        for k in ["passes_N", "passes_S", "passes_W", "passes_E", "crossings", "against_pct", "speed_through_kmh",
                  "speed_left_kmh", "speed_right_kmh", "crossing_speed_mps", "hard_braking_mps2", "corner_waiting_mean",
                  "nm_pedestrian-vehicle", "nm_cyclist-vehicle", "nm_vehicle-vehicle", "overlaps"]:
            L.append(f"| {k} | {float(vid[k]):.2f} | {sim[k].astype(float).mean():.2f} ± {sim[k].astype(float).std():.2f} |")
        L.append(f"| queue profile error (vehicles, RMSE) | 0 | {sim['queue_rmse'].mean():.2f} |")
        L += ["", "Video vehicle-vehicle near-misses after dark are not trusted (see Step 2), so the video's 0 in that row "
              "covers daylight only. Overlaps: simulated road users whose footprints overlap (a collision in reality; "
              "in SUMO pedestrians and vehicles do not block each other physically), counted apart from near-misses."]
    if s is not None:
        L += ["", f"## What-if scenarios (30 min, mean of {int(s['runs'].iloc[0])} runs; change against the baseline with "
              "its 95% interval, from run-by-run differences on the same random arrivals)", "",
              "| scenario | ped+cyclist near-misses | vehicle delay (s) | pedestrian delay (s) |", "|---|---|---|---|"]
        for _, r in s.iterrows():
            ch = lambda k: "" if r["scenario"] == "baseline" else \
                f" ({r[f'{k}_change_pct']:+.0f}% ± {r[f'{k}_change_ci95_pct']:.0f})"
            L.append(f"| {r['scenario']} | {r['nm_vru']:.1f} ± {r['nm_vru_ci95']:.1f}{ch('nm_vru')} | "
                     f"{r['vehicle_delay_s']:.1f}{ch('vehicle_delay_s')} | {r['pedestrian_delay_s']:.1f}{ch('pedestrian_delay_s')} |")
    (ctx.out / "summary.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--steps", nargs="+", default=["build", "calibrate", "validate", "scenarios", "twin"],
                    help="build calibrate validate scenarios twin, or report (figures and summary from saved results)")
    ap.add_argument("--seeds", type=int, default=5, help="runs for the validation")
    ap.add_argument("--scenario-seeds", type=int, default=10, help="runs per what-if scenario")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ctx = Ctx(a.data_root, a.clip)
    ctx.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1, a.seeds + 1))
    if "build" in a.steps:
        step_build(ctx)
    calib = None
    if "calibrate" in a.steps:
        calib = step_calibrate(ctx, a.workers)
    if calib is None:
        calib = json.loads((ctx.out / "calibrated.json").read_text())["fitted"]
    v = step_validate(ctx, calib, seeds, a.workers) if "validate" in a.steps else (
        pd.read_csv(ctx.out / "validation.csv") if (ctx.out / "validation.csv").exists() else None)
    s = step_scenarios(ctx, calib, list(range(1, a.scenario_seeds + 1)), a.workers) if "scenarios" in a.steps else (
        summarize_scenarios(ctx, pd.read_csv(ctx.out / "scenarios.csv")) if (ctx.out / "scenarios.csv").exists() else None)
    if "twin" in a.steps:
        step_twin(ctx)
    if "report" in a.steps and v is not None and (ctx.out / "validation_queues.json").exists():
        figs_validation(ctx, v)
    write_summary(ctx, calib, v, s)
    shutil.rmtree(ctx.out / "tmp", ignore_errors=True)
    log(f"done -> {ctx.out}")


if __name__ == "__main__":
    main()
