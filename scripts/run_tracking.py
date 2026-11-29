"""Detect + track one or more clips and save raw tracks to <data-root>/tracks/<clip>_tracks.csv.

    python scripts/run_tracking.py --clips clip2019 clip2025 --data-root /content/drive/MyDrive/FAU_Task_data
"""
import argparse
from pathlib import Path

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
from traffic.config import load_params, load_yaml
from traffic.tracking import run_tracking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--weights", default=None, help="override weights path (relative to data-root or absolute)")
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="for quick tests")
    ap.add_argument("--video", default=None, help="override video path (for tests)")
    a = ap.parse_args()
    p = load_params()["tracking"]
    weights = Path(a.weights or p["weights"])
    weights = weights if weights.is_absolute() else a.data_root / weights
    for clip in a.clips:
        c = load_yaml(REPO / "configs" / f"{clip}.yaml")
        video = Path(a.video) if a.video else a.data_root / c["video"]
        print(f"== {clip}: {video}")
        run_tracking(video, weights, tracks_csv(a.data_root, clip), imgsz=p["imgsz"], conf=p["conf"], iou=p["iou"],
                     vid_stride=a.stride or p["vid_stride"], tracker=REPO / p["tracker"], max_frames=a.max_frames)


if __name__ == "__main__":
    main()
