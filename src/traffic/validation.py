"""Manual-count validation: export frames for hand counting, then compare with the tracker."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import polygons
import shapely


def export_frames(video, tracks_csv_frames: np.ndarray, out_dir, clip_name, n=20, ignore_poly=None, grid=100):
    """Save n evenly spaced frames (only frames that were tracked) as clean + gridded PNGs."""
    out = Path(out_dir) / clip_name
    out.mkdir(parents=True, exist_ok=True)
    frames = np.unique(tracks_csv_frames)
    pick = frames[np.linspace(0, len(frames) - 1, n).astype(int)]
    cap = cv2.VideoCapture(str(video))
    rows = []
    for f in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            continue
        cv2.imwrite(str(out / f"{clip_name}_frame{f:05d}.png"), img)
        g = img.copy()
        if ignore_poly is not None:
            for geom in polygons(ignore_poly):
                cv2.fillPoly(g, [np.array(geom.exterior.coords, np.int32)], (0, 0, 0))
        for v in range(0, img.shape[1], grid):
            cv2.line(g, (v, 0), (v, img.shape[0]), (0, 255, 255), 1)
            cv2.line(g, (0, v), (img.shape[1], v), (0, 255, 255), 1)
            cv2.putText(g, str(v // grid), (v + 3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(g, str(v // grid), (3, v + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"{clip_name}_frame{f:05d}_grid.png"), g)
        rows.append({"clip": clip_name, "frame": int(f), "pedestrians": "", "vehicles": "", "cyclists": "", "notes": ""})
    cap.release()
    return pd.DataFrame(rows)


def compare(manual: pd.DataFrame, tracks_by_clip: dict, ignore_by_clip: dict, version: str = "raw"
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """manual: clip, frame, pedestrians, vehicles[, cyclists]. tracks_by_clip: clip -> tracks df (raw or cleaned)."""
    rows = []
    for r in manual.to_dict("records"):
        t = tracks_by_clip[r["clip"]]
        g = t[t["frame"] == r["frame"]]
        ig = ignore_by_clip.get(r["clip"])
        if ig is not None and len(g):
            g = g[~shapely.contains_xy(ig, g["cx"].to_numpy(), g["cy"].to_numpy())]
        cyc = r.get("cyclists", np.nan)
        cyc = 0 if pd.isna(cyc) else cyc
        rows.append({"version": version, "clip": r["clip"], "frame": r["frame"],
                     "manual_ped": r["pedestrians"], "manual_cyc": cyc, "model_ped": int((g["cls"] == "pedestrian").sum()),
                     "manual_veh": r["vehicles"], "model_veh": int((g["cls"] == "vehicle").sum())})
    d = pd.DataFrame(rows)
    d["manual_ped_plus_cyc"] = d["manual_ped"] + d["manual_cyc"]
    summ = []
    for clip, g in d.groupby("clip"):
        for name, mcol, pcol in [("pedestrian", "manual_ped", "model_ped"),
                                 ("pedestrian+cyclist", "manual_ped_plus_cyc", "model_ped"),
                                 ("vehicle", "manual_veh", "model_veh")]:
            m, p = g[mcol].astype(float), g[pcol].astype(float)
            summ.append({"version": version, "clip": clip, "class": name,
                         "frames": len(g), "manual_total": int(m.sum()), "model_total": int(p.sum()),
                         "model_over_manual": round(p.sum() / m.sum(), 3) if m.sum() else np.nan,
                         "MAE_per_frame": round(float((p - m).abs().mean()), 2),
                         "mean_bias_per_frame": round(float((p - m).mean()), 2)})
    return d, pd.DataFrame(summ)
