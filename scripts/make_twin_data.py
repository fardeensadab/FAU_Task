"""Build the data for the replay twin of the intersection.

For each clip this writes, into --out (default website/assets/twin):
  plate_<year>.jpg   empty intersection: the median of many frames, so moving
                     people and vehicles disappear and only the street remains
  tracks_<year>.json every cleaned track, resampled to 5 positions per second
  twin_<year>.mp4    small copy of the anonymized video, to play next to the twin
  twin_<year>_clear.mp4  the same clip without the blur, for the blur switch
and one shared meta.json with the scale, crosswalk zones and 2019 near-misses.

The 30-minute 2025 recording ("2025full") adds what the predictive twin needs, and has no video copy:
  plate_2025full_<period>.jpg   one empty-street image per lighting period (day, dusk, evening)
  forecast_2025full.json        the state each second and the twin's forecasts 10, 30 and 60 s ahead
  and in meta.json: the reconstructed signal, the ghost-future settings and the trusted near-misses.
  Needs results/intelligence/full2025 and results/forecast/full2025 in --data-root.

Usage:
  python scripts/make_twin_data.py --data-root D:/Personal/FAU/Task/FAU_Task_data
  python scripts/make_twin_data.py --data-root D:/Personal/FAU/Task/FAU_Task_data --datasets 2025full --no-video
"""
import argparse
import shutil
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HZ = 5                      # positions per second in the export
DATASETS = {
    "2019": {"clip": "clip2019", "video": "clip2019_7min.mp4", "events": "full2019"},
    "2025": {"clip": "clip2025", "video": "clip2025_7min.mp4", "events": None},
    "2025full": {"clip": "full2025", "video": "2025_sample.mp4", "events": "intelligence", "no_video": True},
    # Step 4: one simulated run (scripts/run_simulation.py --steps twin), on the 30-minute video's empty-street images
    "sim": {"clip": "full2025", "video": "2025_sample.mp4", "events": "simulation", "no_video": True,
            "sim": "baseline", "plates_from": "2025full"},
    "sim_scramble": {"clip": "full2025", "video": "2025_sample.mp4", "events": "simulation", "no_video": True,
                     "sim": "pedestrian_scramble", "plates_from": "2025full"},
    "sim_no_head_start": {"clip": "full2025", "video": "2025_sample.mp4", "events": "simulation", "no_video": True,
            "sim": "no_head_start", "plates_from": "2025full"},
    "sim_longer_head_start": {"clip": "full2025", "video": "2025_sample.mp4", "events": "simulation", "no_video": True,
            "sim": "longer_head_start", "plates_from": "2025full"},
    "sim_demand_plus_30": {"clip": "full2025", "video": "2025_sample.mp4", "events": "simulation", "no_video": True,
            "sim": "demand_plus_30", "plates_from": "2025full"},
}


def plate(video: Path, out: Path, n: int = 150, ignore=None):
    """Median of n frames spread over the whole video."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    img = np.median(np.stack(frames), axis=0).astype(np.uint8)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return img.shape[1], img.shape[0]


def heading(dx, dy, speed, min_speed=0.5):
    """Direction of travel in degrees; held from the last moving sample, smoothed over 1 s."""
    h = np.degrees(np.arctan2(dy, dx))
    h = np.degrees(np.unwrap(np.radians(h)))
    h = pd.Series(h).rolling(5, center=True, min_periods=1).median().to_numpy()
    out, last = np.zeros_like(h), np.nan
    for i, (a, s) in enumerate(zip(h, speed)):
        if s >= min_speed or np.isnan(last):
            last = a
        out[i] = last
    first = np.flatnonzero(speed >= min_speed)
    if len(first):
        out[: first[0]] = out[first[0]]
    return out


def vehicle_kind(length_m):
    return "bus" if length_m >= 9 else "truck" if length_m >= 6.3 else "van" if length_m >= 5.4 else "car"


def export_tracks(csv: Path, ppm: float, road_m, kinds_fixed: dict):
    d = pd.read_csv(csv)
    d["k"] = np.round(d["time_s"] * HZ).astype(int)
    tracks = []
    for tid, g in d.groupby("track_id"):
        g = g.sort_values("time_s").groupby("k").first()
        if len(g) < 3:
            continue
        ks = np.arange(g.index.min(), g.index.max() + 1)
        g = g.reindex(ks)
        x = g["x_m"].interpolate().to_numpy()
        y = g["y_m"].interpolate().to_numpy()
        sp = g["speed_mps"].interpolate().fillna(0).to_numpy()
        dx = np.gradient(x) if len(x) > 1 else np.zeros_like(x)
        dy = np.gradient(y) if len(y) > 1 else np.zeros_like(y)
        cat = g["category"].dropna().mode().iloc[0]
        # vehicles creep and jitter in queues, so only trust their direction above 1 m/s
        hd = heading(dx, dy, sp, 1.0 if cat.startswith("vehicle") else 0.5)
        w = ((g["x2"] - g["x1"]) / ppm).dropna()
        h = ((g["y2"] - g["y1"]) / ppm).dropna()
        long_side = float(np.median(np.maximum(w, h)))
        short_side = float(np.median(np.minimum(w, h)))
        # The screen box grows when a vehicle is at an angle, so measure length and width
        # only while it drives along one of the two streets (within 15 degrees).
        bw = ((g["x2"] - g["x1"]) / ppm).to_numpy(); bh = ((g["y2"] - g["y1"]) / ppm).to_numpy()
        ang = np.abs(((hd + 45) % 90) - 45)
        along_x = (np.abs(np.cos(np.radians(hd))) > 0.7)
        ok = (sp > 1.0) & (ang < 15) & ~np.isnan(bw) & ~np.isnan(bh)
        if ok.sum() >= 5:
            Ls = np.where(along_x, bw, bh)[ok]; Ws = np.where(along_x, bh, bw)[ok]
            # upper quartile: a long vehicle is often cut off at the frame edge or by trees
            long_side, short_side = float(np.percentile(Ls, 75)), float(np.median(Ws))
        moving = sp[sp > 0.5]
        crossed = sorted({z.replace("crosswalk_", "") for z in g["zone"].dropna()
                          if str(z).startswith("crosswalk_")})
        path = float(np.nansum(np.hypot(np.diff(x), np.diff(y))))
        t = {
            "id": int(tid),
            "c": {"pedestrian": "p", "fast_mover": "f",
                  "vehicle_moving": "v", "vehicle_stationary": "s"}[cat],
            "k": int(ks[0]),
            "x": np.round(x * 10).astype(int).tolist(),
            "y": np.round(y * 10).astype(int).tolist(),
            "s": np.round(sp * 10).astype(int).tolist(),
            "h": np.round((hd + 180) % 360 - 180).astype(int).tolist(),
            "info": {
                "dur": round(len(ks) / HZ, 1),
                "med": round(float(np.median(moving)) if len(moving) else 0.0, 2),
                "path": round(path, 1),
                "cw": crossed,
            },
        }
        if t["c"] in "vs":
            on_road = np.mean([cv2.pointPolygonTest(road_m, (float(px), float(py)), False) >= 0
                               for px, py in zip(x[::5], y[::5])])
            if on_road < 0.3:
                continue    # a "vehicle" that is mostly off the road: a tracking error on a building
        if t["c"] == "s":
            # parked: no reliable motion, so take the orientation from the box shape
            t["h"] = [0 if float(np.median(w)) >= float(np.median(h)) else 90] * len(ks)
        if t["c"] in "vs":
            t["L"] = round(min(max(long_side, 3.5), 12.0), 2)
            t["W"] = round(min(max(short_side, 1.6), 2.6), 2)
            t["kind"] = kinds_fixed.get(int(tid), vehicle_kind(t["L"]))
        tracks.append(t)
    duration = float(d["time_s"].max())
    return tracks, duration


def near_misses(events_csv: Path, clip: str, duration: float):
    e = pd.read_csv(events_csv)
    e = e[(e["clip"] == clip) & (e["time_s"] <= duration)].copy()
    e = e.sort_values(["time_s", "severity_s"])
    keep = []
    for _, r in e.iterrows():
        if keep and abs(r.time_s - keep[-1]["t"]) < 0.6 and r.pair_type == keep[-1]["pair"]:
            continue                       # same moment, already kept the most severe
        keep.append({
            "t": round(float(r.time_s), 2),
            "pair": r.pair_type,
            "sev": "serious" if r.severity == "serious" else "near-miss",
            "measure": r.measure,
            "value": round(float(r.severity_s), 2),
            "gap": None if pd.isna(r.min_gap_m) else round(float(r.min_gap_m), 1),
            "x": round(float(r.x), 2),
            "y": round(float(r.y), 2),
        })
    return keep


def small_video(src: Path, out: Path, size: int = 480, crf: int = 30):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an",
        "-vf", f"scale={size}:{size}", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ], check=True)


def plate_window(video: Path, out: Path, t0: float, t1: float, n: int = 120):
    """Median of n frames between t0 and t1 seconds."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    for t in np.linspace(t0 + 1, t1 - 1, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    img = np.median(np.stack(frames), axis=0).astype(np.uint8)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def intelligence_events(csv: Path, duration: float):
    """Trusted near-misses from scripts/run_intelligence.py, in the twin's format."""
    if not csv.exists():
        return []
    e = pd.read_csv(csv)
    if "trusted" in e:
        e = e[e["trusted"]]
    e = e[e["time_s"] <= duration].sort_values("time_s")
    return [{"t": round(float(r.time_s), 2), "pair": r.pair_type,
             "sev": "serious" if r.severity == "serious" else "near-miss", "measure": r.measure,
             "value": round(float(r.severity_s), 2),
             "gap": None if pd.isna(r.min_gap_m) else round(float(r.min_gap_m), 1),
             "x": round(float(r.x), 2), "y": round(float(r.y), 2)} for r in e.itertuples()]


def forecast_json(data_root: Path, clip: str, out: Path):
    """State per second and out-of-period twin forecasts, as compact arrays indexed by second."""
    st = pd.read_csv(data_root / "results" / "intelligence" / clip / "state_per_second.csv")
    fc = pd.read_csv(data_root / "results" / "forecast" / clip / "state_forecasts.csv")
    T = len(st)
    state_cols = [c for c in st.columns if c.endswith("_waiting") or c in ("crossings_started", "near_misses")]
    j = {"T": T, "state": {c: st[c].astype(int).tolist() for c in state_cols}, "forecast": {}, "horizons": []}
    for (tgt, h), g in fc.groupby(["target", "horizon_s"]):
        arr = np.full(T, np.nan)
        arr[g["t"].to_numpy()] = g["twin forecast"].to_numpy()
        j["forecast"].setdefault(tgt, {})[str(int(h))] = [None if np.isnan(v) else round(float(v), 2) for v in arr]
        j["horizons"] = sorted(set(j["horizons"]) | {int(h)})
    out.write_text(json.dumps(j, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "website" / "assets" / "twin")
    ap.add_argument("--video-dir", type=Path, default=None,
                    help="folder with <clip>_both.mp4 and <clip>_boxes.mp4 (default: <data-root>/videos_out)")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="folder with <clip>_7min.mp4 (default: <data-root>/raw)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--keep-plate", action="store_true", help="reuse existing plate images")
    ap.add_argument("--datasets", nargs="+", default=["2019", "2025"], choices=list(DATASETS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    video_dir = a.video_dir or a.data_root / "videos_out"
    raw_dir = a.raw_dir or a.data_root / "raw"

    old = json.loads((a.out / "meta.json").read_text()) if (a.out / "meta.json").exists() else {}
    sj = a.data_root / "results" / "scale.json"
    ppm = json.loads(sj.read_text())["px_per_m"] if sj.exists() else old.get("px_per_m")
    meta = {"hz": HZ, "px_per_m": ppm, "years": dict(old.get("years", {}))}
    for year in a.datasets:
        d = DATASETS[year]
        clip = d["clip"]
        cfg = yaml.safe_load((ROOT / "configs" / f"{clip}.yaml").read_text())
        ppm = cfg.get("scale_px_per_m") or ppm
        meta["px_per_m"] = meta["px_per_m"] or ppm
        video = raw_dir / d["video"]
        simdir = a.data_root / "results" / "simulation" / clip / "twin"
        if d.get("plates_from"):
            # the simulation runs on the same street: reuse that dataset's empty-street images
            src = d["plates_from"]
            if not (a.out / f"plate_{src}.jpg").exists():
                raise SystemExit(f"make the {src} dataset first (its empty-street images are reused)")
            shutil.copy(a.out / f"plate_{src}.jpg", a.out / f"plate_{year}.jpg")
            wpx = hpx = cv2.imread(str(a.out / f"plate_{year}.jpg")).shape[0]
        elif a.keep_plate and (a.out / f"plate_{year}.jpg").exists():
            wpx = hpx = cv2.imread(str(a.out / f"plate_{year}.jpg")).shape[0]
        else:
            wpx, hpx = plate(video, a.out / f"plate_{year}.jpg")
        zones = {n: [[round(px / ppm, 2), round(py / ppm, 2)] for px, py in poly]
                 for n, poly in cfg["crosswalks"].items()}
        road_m = np.array(cfg["road"], np.float32) / ppm
        fixed = yaml.safe_load((ROOT / "configs" / "twin_vehicle_types.yaml").read_text()) or {}
        tracks_csv = simdir / f"{d['sim']}_tracks.csv" if d.get("sim") else a.data_root / "exports" / clip / "tracks_by_frame.csv"
        tracks, duration = export_tracks(tracks_csv, ppm, road_m, {} if d.get("sim") else fixed.get(clip) or {})
        (a.out / f"tracks_{year}.json").write_text(json.dumps(
            {"year": year, "duration": duration, "tracks": tracks}, separators=(",", ":")))
        if d["events"] == "simulation":
            events = intelligence_events(simdir / f"{d['sim']}_near_misses.csv", duration)
        elif d["events"] == "intelligence":
            events = intelligence_events(a.data_root / "results" / "intelligence" / clip / "near_misses.csv", duration)
        elif d["events"]:
            events = near_misses(a.data_root / "accident" / "events.csv", d["events"], duration)
        else:
            events = []
        y = {
            "width_m": round(wpx / ppm, 2), "height_m": round(hpx / ppm, 2),
            "duration": duration, "zones": zones, "near_misses": events,
            "counts": {c: sum(t["c"] == c for t in tracks) for c in "pfvs"},
            "vehicle_kinds": {k: sum(t.get("kind") == k for t in tracks) for k in ("car", "van", "truck", "bus")},
            "video": not d.get("no_video", False),
        }
        if "height" in old.get("years", {}).get(year, {}):        # keep make_depth.py's output
            y["height"] = old["years"][year]["height"]
        periods = cfg.get("periods")
        if periods and d.get("no_video"):
            y["periods"] = periods
            y["plates"] = {}
            for name, (p0, p1) in periods.items():
                f = f"plate_{year}_{name}.jpg"
                if d.get("plates_from"):
                    shutil.copy(a.out / f"plate_{d['plates_from']}_{name}.jpg", a.out / f)
                elif not (a.keep_plate and (a.out / f).exists()):
                    plate_window(video, a.out / f, p0, min(p1, duration))
                y["plates"][name] = f
        intel = simdir / f"{d['sim']}_signal.json" if d.get("sim") else \
            a.data_root / "results" / "intelligence" / clip / "signal.json"
        if intel.exists():
            y["signal"] = {k: v for k, v in json.loads(intel.read_text()).items() if k != "drift"}
        gp = a.data_root / "results" / "forecast" / clip / "ghost_params.json"
        if gp.exists():
            y["ghost_params"] = json.loads(gp.read_text())
        if d.get("sim"):
            y["simulated"] = d["sim"]
            if "height" in old.get("years", {}).get(d["plates_from"], {}):
                y["height"] = old["years"][d["plates_from"]]["height"]
        elif (a.data_root / "results" / "forecast" / clip / "state_forecasts.csv").exists():
            forecast_json(a.data_root, clip, a.out / f"forecast_{year}.json")
            y["forecast"] = f"forecast_{year}.json"
        meta["years"][year] = y
        if not a.no_video and not d.get("no_video"):
            # blurred (default) and unblurred copies of the same clip, both with boxes
            small_video(video_dir / f"{clip}_both.mp4", a.out / f"twin_{year}.mp4")
            small_video(video_dir / f"{clip}_boxes.mp4", a.out / f"twin_{year}_clear.mp4")
        print(year, len(tracks), "tracks,", len(events), "near-misses")
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
