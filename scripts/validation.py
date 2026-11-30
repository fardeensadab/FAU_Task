"""Manual-count validation.

Step 1 (export frames + blank sheet):
    python scripts/validation.py export --data-root /content/drive/MyDrive/FAU_Task_data
  -> <data-root>/validation/<clip>/*.png   and   <data-root>/validation/manual_counts.csv (fill it in)

Step 2 (after filling manual_counts.csv):
    python scripts/validation.py compare --data-root /content/drive/MyDrive/FAU_Task_data
  -> <results>/validation_per_frame.csv, <results>/validation_summary.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
import numpy as np

from traffic.config import load_clip, load_params
from traffic.preprocess import clean_detections
from traffic.validation import compare, export_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "compare"])
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--n", type=int, default=20, help="frames per clip")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    a = ap.parse_args()
    vdir = a.data_root / "validation"
    sheet = vdir / "manual_counts.csv"
    repo_sheet = REPO / "validation" / "manual_counts.csv"   # the filled-in manual counts, kept in the repo
    cfgs = {c: load_clip(REPO / "configs" / f"{c}.yaml") for c in a.clips}
    tracks = {c: pd.read_csv(tracks_csv(a.data_root, c)) for c in a.clips}
    if a.step == "export":
        parts = [export_frames(a.data_root / cfgs[c].video, tracks[c]["frame"].to_numpy(), vdir, c, a.n,
                               cfgs[c].zones.ignore) for c in a.clips]
        if sheet.exists():
            print("NOT overwriting existing", sheet)
        elif repo_sheet.exists():
            import shutil
            shutil.copy(repo_sheet, sheet)
            print("Copied filled-in manual counts from the repo to", sheet)
        else:
            pd.concat(parts).to_csv(sheet, index=False)
            print("Fill in:", sheet)
    else:
        src = sheet if sheet.exists() and pd.read_csv(sheet, encoding="utf-8-sig")["pedestrians"].notna().any() else repo_sheet
        if not src.exists():
            print("No filled-in manual_counts.csv found; skipping validation compare.")
            return
        print("Manual counts from", src)
        manual = pd.read_csv(src, encoding="utf-8-sig").dropna(subset=["pedestrians", "vehicles"])
        prm = load_params()
        ign = {c: cfgs[c].zones.ignore for c in a.clips}
        cleaned = {c: clean_detections(tracks[c], cfgs[c].zones, prm, tracks[c]["frame"].nunique())[0] for c in a.clips}
        per_raw, summ_raw = compare(manual, tracks, ign, "raw detector")
        per_cl, summ_cl = compare(manual, cleaned, ign, "after static-object filter")
        per, summ = pd.concat([per_raw, per_cl]), pd.concat([summ_raw, summ_cl])
        a.results.mkdir(parents=True, exist_ok=True)
        per.to_csv(a.results / "validation_per_frame.csv", index=False)
        summ.to_csv(a.results / "validation_summary.csv", index=False)
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
