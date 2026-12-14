"""Build the website's media: 30 s video clips, posters and web-sized figures.

    python scripts/make_web_media.py --data-root /content/drive/MyDrive/FAU_Task_data

Reads videos_out/, accident/videos/, exports/ and the figures, and writes everything to
<data-root>/web_media/ in the same layout the website expects under website/assets/:
  videos/<name>.mp4, videos/<name>.jpg (poster), figures/<name>.webp, clips.json (chosen windows)
  (blurred clips plus the same windows without blur: boxes_clear_<year>, speed_clear_<year>)
Copy that folder's contents into website/assets/ (or upload them to your media host).
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
CLIP_S = 30.0

FIGURES = {  # web name: source path relative to data root (or repo results)
    "zones": "results/figures/fig00_zones.png",
    "counts": "results/figures/fig01_counts.png",
    "density": "results/figures/fig02_density.png",
    "speeds": "results/figures/fig03_speeds.png",
    "traj_ped": "results/figures/fig04a_trajectories_pedestrians_direction.png",
    "traj_veh": "results/figures/fig04b_trajectories_vehicles_speed.png",
    "heat_ped": "results/figures/fig05_heatmap_pedestrians.png",
    "heat_veh": "results/figures/fig06_heatmap_vehicles.png",
    "outside": "results/figures/fig07_outside_crosswalk.png",
    "usage": "results/figures/fig08_crosswalk_usage.png",
    "waiting": "results/figures/fig09_waiting.png",
    "od": "results/figures/fig10_vehicle_od.png",
    "yielding": "results/figures/fig12_yielding_summary.png",
    "fixed_objects": "results/figures/fig00b_static_objects_removed.png",
    "nm_anticipation": "accident/figures/acc04_anticipation.png",
    # digital twin page (website/digital-twin.html), steps 2 to 4 on the 30-minute 2025 video
    "twin_signal_cycle": "results/intelligence/full2025/figures/fig_i01_signal_cycle.png",
    "twin_signal_timeline": "results/intelligence/full2025/figures/fig_i02_signal_timeline.png",
    "twin_fixed_time": "results/intelligence/full2025/figures/fig_i03_signal_fixed_time_check.png",
    "twin_turning": "results/intelligence/full2025/figures/fig_i04_turning_movements.png",
    "twin_crossings_signal": "results/intelligence/full2025/figures/fig_i06_crossings_and_signal.png",
    "twin_forecast_error": "results/forecast/full2025/figures/fig_f01_state_forecast_error.png",
    "twin_forecast_example": "results/forecast/full2025/figures/fig_f02_forecast_example.png",
    "twin_ghost_accuracy": "results/forecast/full2025/figures/fig_f03_ghost_accuracy.png",
    "twin_ghost_example": "results/forecast/full2025/figures/fig_f04_ghost_example.png",
    "twin_sim_queues": "results/simulation/full2025/figures/fig_s01_validation_queues.png",
    "twin_sim_measures": "results/simulation/full2025/figures/fig_s02_validation_measures.png",
    "twin_sim_scenarios": "results/simulation/full2025/figures/fig_s03_scenarios.png",
}


def best_window(tracks_csv: Path, duration_s: float, clip_s=CLIP_S, step_s=5.0):
    """30 s window with the most going on: pedestrians, moving vehicles and especially fast movers."""
    d = pd.read_csv(tracks_csv, usecols=["frame", "time_s", "track_id", "category"])
    best, best_score = 0.0, -1.0
    for t0 in np.arange(0, duration_s - clip_s + 1e-6, step_s):
        w = d[(d["time_s"] >= t0) & (d["time_s"] < t0 + clip_s)]
        per = w.groupby("frame")["category"].value_counts().unstack(fill_value=0)
        ped = per.get("pedestrian", pd.Series(0)).mean()
        veh = per.get("vehicle_moving", pd.Series(0)).mean()
        fm_ids = w[w["category"] == "fast_mover"]["track_id"].nunique()
        veh_ids = w[w["category"] == "vehicle_moving"]["track_id"].nunique()
        score = ped + 2 * veh + 3 * fm_ids + 0.5 * veh_ids
        if score > best_score:
            best, best_score = float(t0), float(score)
    return best, best_score


def busiest_events_window(events_csv: Path, video_offset_s: float, video_len_s: float, clip_s=CLIP_S):
    """30 s window of the prediction video holding the most near-misses."""
    e = pd.read_csv(events_csv)
    t = e[e["clip"] == "full2019"]["time_s"].to_numpy() - video_offset_s
    t = t[(t >= 0) & (t <= video_len_s)]
    best, n_best = 0.0, -1
    for t0 in np.arange(0, video_len_s - clip_s + 1e-6, 1.0):
        n = int(((t >= t0 + 3) & (t <= t0 + clip_s - 2)).sum())  # leave room to see the warning before
        if n > n_best:
            best, n_best = float(t0), n
    return best, n_best


def cut(src: Path, start: float, out: Path, clip_s=CLIP_S, crf=23):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(src), "-t", f"{clip_s}",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.0", "-i", str(out), "-frames:v", "1", "-q:v", "4",
                    str(out.with_suffix(".jpg"))], check=True)


def to_webp(src: Path, out: Path, max_w=1800):
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(out, "WEBP", quality=86, method=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--extra-figures", type=Path, default=None,
                    help="folder with extra ready-made images to convert (e.g. the report's figures)")
    a = ap.parse_args()
    root, out = a.data_root, (a.out or a.data_root / "web_media")
    vids = out / "videos"
    chosen = {}
    for clip in ("clip2019", "clip2025"):
        t0, score = best_window(root / "exports" / clip / "tracks_by_frame.csv", 420.0)
        chosen[clip] = {"start_s": t0, "score": round(score, 1)}
        y = clip[-4:]
        cut(root / "videos_out" / f"{clip}_both.mp4", t0, vids / f"boxes_blur_{y}.mp4")
        cut(root / "videos_out" / f"{clip}_speed_blur.mp4", t0, vids / f"speed_{y}.mp4")
        # the same 30 s without the blur, for the website's blur switch
        for src, name in ((f"{clip}_boxes.mp4", f"boxes_clear_{y}.mp4"), (f"{clip}_speed.mp4", f"speed_clear_{y}.mp4")):
            if (root / "videos_out" / src).exists():
                cut(root / "videos_out" / src, t0, vids / name)
    pred = root / "accident" / "videos" / "prediction_full2019_160-460s.mp4"
    if pred.exists():
        t0, n = busiest_events_window(root / "accident" / "events.csv", 160.0, 300.0)
        chosen["prediction2019"] = {"start_s_in_video": t0, "recording_time_s": 160.0 + t0, "near_misses": n}
        cut(pred, t0, vids / "prediction_2019.mp4")
    for name, rel in FIGURES.items():
        src = root / rel
        if not src.exists():
            src = REPO / rel
        if src.exists():
            to_webp(src, out / "figures" / f"{name}.webp")
    if a.extra_figures:
        for p in sorted(a.extra_figures.glob("*.png")):
            to_webp(p, out / "figures" / f"{p.stem}.webp")
    (out / "clips.json").write_text(json.dumps(chosen, indent=2))
    print(json.dumps(chosen, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
