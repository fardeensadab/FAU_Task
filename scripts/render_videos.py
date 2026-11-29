"""Render output videos from the tracks.

  --mode boxes   bounding boxes + IDs (+ short trails)
  --mode blur    privacy video: strong Gaussian blur over every pedestrian
  --mode both    blur + boxes + IDs   (default: renders all three)

    python scripts/render_videos.py --data-root /content/drive/MyDrive/FAU_Task_data
"""
import argparse
from pathlib import Path

from _common import DEFAULT_DATA_ROOT, REPO, resolve_scales, tracks_csv
from traffic.config import load_clip, load_params
from traffic.preprocess import load_tracks, prepare
from traffic.render import render_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--modes", nargs="+", default=["boxes", "blur", "both"], choices=["boxes", "blur", "both"])
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    prm = load_params()
    scales, _ = resolve_scales(["clip2019", "clip2025"], a.data_root, prm)  # same scale as the analysis
    for clip in a.clips:
        c = load_clip(REPO / "configs" / f"{clip}.yaml")
        raw, meta = load_tracks(tracks_csv(a.data_root, clip))
        df, _, _ = prepare(raw, meta, c.zones, prm, scales.get(clip))
        video = a.data_root / c.video
        for mode in a.modes:
            out = a.data_root / "videos_out" / f"{clip}_{mode}.mp4"
            print(f"[{clip}] rendering {mode} -> {out}")
            render_video(video, df, out, blur=mode in ("blur", "both"), boxes=mode in ("boxes", "both"),
                         ids=True, trails=mode == "boxes", params=prm, ignore_poly=c.zones.ignore,
                         max_frames=a.max_frames, label=c.label)


if __name__ == "__main__":
    main()
