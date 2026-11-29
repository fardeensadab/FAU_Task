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
from traffic.config import load_clip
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
    cfgs = {c: load_clip(REPO / "configs" / f"{c}.yaml") for c in a.clips}
    tracks = {c: pd.read_csv(tracks_csv(a.data_root, c)) for c in a.clips}
    if a.step == "export":
        parts = [export_frames(a.data_root / cfgs[c].video, tracks[c]["frame"].to_numpy(), vdir, c, a.n,
                               cfgs[c].zones.ignore) for c in a.clips]
        if sheet.exists():
            print("NOT overwriting existing", sheet)
        else:
            pd.concat(parts).to_csv(sheet, index=False)
            print("Fill in:", sheet)
    else:
        manual = pd.read_csv(sheet).dropna(subset=["pedestrians", "vehicles"])
        per, summ = compare(manual, tracks, {c: cfgs[c].zones.ignore for c in a.clips})
        a.results.mkdir(parents=True, exist_ok=True)
        per.to_csv(a.results / "validation_per_frame.csv", index=False)
        summ.to_csv(a.results / "validation_summary.csv", index=False)
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
