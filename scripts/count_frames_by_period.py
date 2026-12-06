"""Hand counts per lighting period, to check how well people and vehicles are detected as it gets dark.

Step 1, export frames and a blank sheet:
    python scripts/count_frames_by_period.py export --data-root /content/drive/MyDrive/FAU_Task_data --clip full2025
  -> <data-root>/validation/full2025/*.png (each frame plain and with a 100 px grid)
  -> <data-root>/validation/full2025_manual_counts.csv   fill in pedestrians, vehicles, cyclists for each frame

Step 2, after filling in the sheet:
    python scripts/count_frames_by_period.py compare --data-root /content/drive/MyDrive/FAU_Task_data --clip full2025
  -> <data-root>/results/intelligence/full2025/validation_by_period.csv

Count what you see in the whole frame except the grey camera housing in the top-left corner (it is ignored).
Vehicles include parked ones; a person on a bike counts as a cyclist, not a pedestrian.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
from traffic.config import load_clip, load_params, params_for, polygons
from traffic.preprocess import clean_detections
from traffic.validation import compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "compare"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--per-period", type=int, default=8, help="frames per lighting period")
    a = ap.parse_args()
    c = load_clip(REPO / "configs" / f"{a.clip}.yaml")
    periods = c.raw.get("periods") or {"all": [0, 1e9]}
    tracks = pd.read_csv(tracks_csv(a.data_root, a.clip))
    fps = tracks.loc[tracks["time_s"] > 0, "frame"].iloc[0] / tracks.loc[tracks["time_s"] > 0, "time_s"].iloc[0]
    vdir = a.data_root / "validation" / a.clip
    sheet = a.data_root / "validation" / f"{a.clip}_manual_counts.csv"

    if a.step == "export":
        vdir.mkdir(parents=True, exist_ok=True)
        frames = np.unique(tracks["frame"])
        cap = cv2.VideoCapture(str(a.data_root / c.video))
        rows = []
        for name, (p0, p1) in periods.items():
            inside = frames[(frames / fps >= p0 + 15) & (frames / fps < p1 - 15)]
            for f in inside[np.linspace(0, len(inside) - 1, a.per_period).astype(int)]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, img = cap.read()
                if not ok:
                    continue
                cv2.imwrite(str(vdir / f"{a.clip}_{name}_frame{f:05d}.png"), img)
                g = img.copy()
                if c.zones.ignore is not None:
                    for geom in polygons(c.zones.ignore):
                        cv2.fillPoly(g, [np.array(geom.exterior.coords, np.int32)], (90, 90, 90))
                for v in range(0, img.shape[1], 100):
                    cv2.line(g, (v, 0), (v, img.shape[0]), (0, 255, 255), 1)
                    cv2.line(g, (0, v), (img.shape[1], v), (0, 255, 255), 1)
                cv2.imwrite(str(vdir / f"{a.clip}_{name}_frame{f:05d}_grid.png"), g)
                rows.append({"clip": a.clip, "period": name, "frame": int(f), "time_s": round(f / fps, 1),
                             "pedestrians": "", "vehicles": "", "cyclists": "", "notes": ""})
        cap.release()
        if sheet.exists():
            print("NOT overwriting the existing sheet", sheet)
        else:
            pd.DataFrame(rows).to_csv(sheet, index=False)
            print(f"{len(rows)} frames in {vdir}\nFill in: {sheet}")
        return

    manual = pd.read_csv(sheet, encoding="utf-8-sig").dropna(subset=["pedestrians", "vehicles"])
    if manual.empty:
        raise SystemExit(f"No counts filled in yet: {sheet}")
    prm = params_for(c.raw, load_params())
    cleaned = clean_detections(tracks, c.zones, prm, tracks["frame"].nunique())[0]
    out = []
    for name, g in manual.groupby("period"):
        g = g.assign(clip=f"{name}")
        for version, t in [("raw detector", tracks), ("after static-object filter", cleaned)]:
            _, summ = compare(g, {name: t}, {name: c.zones.ignore}, version)
            out.append(summ.rename(columns={"clip": "period"}))
    res = pd.concat(out, ignore_index=True)
    dst = a.data_root / "results" / "intelligence" / a.clip
    dst.mkdir(parents=True, exist_ok=True)
    res.to_csv(dst / "validation_by_period.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
