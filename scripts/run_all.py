"""Run the whole pipeline in one go and put every output in one place.

    python scripts/run_all.py --data-root /content/drive/MyDrive/FAU_Task_data

Steps
  1. download   videos + Constellation weights, cut the 7-minute daylight clips (skipped if already there)
  2. zones      fig00_zones.png (check the zone polygons)
  3. tracking   YOLOv8x + ByteTrack on both clips (GPU)          -> tracks/
  4. analysis   all metrics, figures, summary table, per-ID files -> results/, exports/
     4b yielding  vehicles slowing / stopping for pedestrians at crosswalks -> results/yielding/, fig11-12
  5. validation frames for hand counting + comparison with the manual counts -> validation/, results/
  6. videos     boxes, blur, both, speed, speed_blur for both clips -> videos_out/
  7. zip        results_for_repo.zip (small results to copy into the GitHub repo)

Output layout (<data-root>/):
  raw/  weights/  tracks/  results/  exports/  videos_out/  validation/  results_for_repo.zip
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _common import DEFAULT_DATA_ROOT, REPO

PY = sys.executable
S = REPO / "scripts"


def run(step, args):
    print(f"\n{'=' * 70}\n{step}\n{'=' * 70}", flush=True)
    t = time.time()
    subprocess.run([PY, *map(str, args)], check=True, cwd=REPO)
    print(f"-- {step} done in {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-tracking", action="store_true", help="re-use existing tracks/ (analysis only)")
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None, help="quick test on the first N frames")
    ap.add_argument("--weights", default=None, help="override weights (e.g. weights/constellation_yolov8n.pt for tests)")
    a = ap.parse_args()
    dr, results = a.data_root, a.data_root / "results"
    common = ["--data-root", dr]
    clips = ["--clips", *a.clips]
    t0 = time.time()

    if not a.skip_download:
        run("1/7 download data + weights, cut clips", [S / "download_data.py", *common, *clips])
    run("2/7 zone check figure", [S / "preview_zones.py", *common, *clips, "--results", results])
    have_tracks = all((dr / "tracks" / f"{c}_tracks.csv").exists() for c in a.clips)
    if a.skip_tracking and have_tracks:
        print("\nSkipping tracking (re-using tracks/)")
    else:
        extra = (["--max-frames", a.max_frames] if a.max_frames else []) + (["--weights", a.weights] if a.weights else [])
        run("3/7 detection + tracking (GPU)", [S / "run_tracking.py", *common, *clips, *extra])
    run("4/7 analysis: metrics, figures, per-ID files", [S / "run_analysis.py", *common, *clips, "--results", results])
    run("4b/7 yielding at crosswalks", [S / "run_yielding.py", *common, *clips, "--results", results])
    run("5a/7 validation frames", [S / "validation.py", "export", *common, *clips])
    run("5b/7 validation vs manual counts", [S / "validation.py", "compare", *common, *clips, "--results", results])
    if not a.skip_videos:
        extra = ["--max-frames", a.max_frames] if a.max_frames else []
        run("6/7 videos (boxes, blur, both, speed, speed_blur)", [S / "render_videos.py", *common, *clips, *extra])

    print(f"\n{'=' * 70}\n7/7 zip small results for the repo\n{'=' * 70}")
    z = shutil.make_archive(str(dr / "results_for_repo"), "zip", root_dir=dr, base_dir="results")
    print("->", z)
    print(f"\nALL DONE in {(time.time() - t0) / 60:.1f} min. Everything is in {dr}")


if __name__ == "__main__":
    main()
