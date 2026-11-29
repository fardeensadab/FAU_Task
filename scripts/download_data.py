"""Download the two sample videos + Constellation YOLOv8 weights, and cut the 7-minute clips.

    python scripts/download_data.py --data-root /content/drive/MyDrive/FAU_Task_data
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from _common import DEFAULT_DATA_ROOT, REPO
from traffic.config import load_yaml

HF_REPO = "mehmetkeremturkcan/constellation_urban_intersection_dataset"
WEIGHTS = {  # Google Drive IDs from the paper's GitHub model zoo
    "constellation_yolov8x.pt": "1y552RLi7Hk_fqz70EgEaq58x0v7rfQmM",   # YOLOv8x, VisDrone pretrain + aug, 95.4 mAP
    "constellation_yolov8n.pt": "1wRgVRFU_ibL59VhH9zCMreiWi-CUaojq",   # YOLOv8n, VisDrone pretrain + aug, 94.5 mAP
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--skip-weights", action="store_true")
    a = ap.parse_args()
    raw, wdir = a.data_root / "raw", a.data_root / "weights"
    raw.mkdir(parents=True, exist_ok=True); wdir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    for clip in a.clips:
        c = load_yaml(REPO / "configs" / f"{clip}.yaml")
        src = raw / c["source_video"]
        if not src.exists():
            print(f"Downloading {c['source_video']} ...")
            p = hf_hub_download(HF_REPO, c["source_video"], repo_type="dataset")
            shutil.copy(p, src)
        out = a.data_root / c["video"]
        if not out.exists():
            print(f"Trimming {src.name} [{c['trim_start_s']}s +{c['trim_duration_s']}s] -> {out.name}")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(c["trim_start_s"]), "-i", str(src),
                            "-t", str(c["trim_duration_s"]), "-c", "copy", str(out)], check=True)

    if not a.skip_weights:
        import gdown
        for name, fid in WEIGHTS.items():
            if not (wdir / name).exists():
                gdown.download(id=fid, output=str(wdir / name), quiet=False)
    print("Data ready in", a.data_root)


if __name__ == "__main__":
    main()
