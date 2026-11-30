"""Render output videos: bounding boxes + IDs, and/or strong Gaussian blur over pedestrians."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import polygons

BOX_COLORS = {"pedestrian": (40, 40, 230), "fast_mover": (40, 180, 40), "vehicle_moving": (220, 120, 30),
              "vehicle_stationary": (150, 150, 150)}  # BGR


def interpolate_boxes(df: pd.DataFrame, n_frames: int, max_gap_frames: int) -> pd.DataFrame:
    """Linearly interpolate each track's box onto every original frame (fills stride and short gaps)."""
    out = []
    for tid, g in df.sort_values("frame").groupby("track_id"):
        g = g.drop_duplicates("frame").set_index("frame")
        f0, f1 = int(g.index.min()), int(g.index.max())
        cols = ["x1", "y1", "x2", "y2"] + (["speed_mps"] if "speed_mps" in g else [])
        full = g[cols].reindex(np.arange(f0, f1 + 1))
        known = full["x1"].notna()
        # gap length for each missing frame -> don't bridge long gaps
        grp = known.cumsum()
        gap_len = (~known).groupby(grp).transform("sum")
        full = full.interpolate(limit_area="inside")
        full = full[known | (gap_len <= max_gap_frames)]
        full["track_id"] = tid
        full["category"] = g["category"].iloc[0]
        out.append(full.reset_index(names="frame"))
    if not out:
        return pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "track_id", "category"])
    res = pd.concat(out, ignore_index=True)
    return res[res["frame"] < n_frames]


def _blur_box(img, x1, y1, x2, y2, expand, sigma_factor, min_sigma):
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = bw * (1 + expand) + 4, bh * (1 + expand) + 4
    sigma = max(min_sigma, sigma_factor * max(bw, bh))
    pad = int(2 * sigma)
    X1, Y1 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
    X2, Y2 = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
    if X2 <= X1 or Y2 <= Y1:
        return
    PX1, PY1, PX2, PY2 = max(0, X1 - pad), max(0, Y1 - pad), min(w, X2 + pad), min(h, Y2 + pad)
    roi = img[PY1:PY2, PX1:PX2]
    # Strong Gaussian blur computed on a downscaled copy: equivalent to a very large sigma, ~100x faster.
    f = max(1.0, sigma / 3.0)
    rh, rw = roi.shape[:2]
    small = cv2.resize(roi, (max(1, int(rw / f)), max(1, int(rh / f))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 3.0)
    small = cv2.GaussianBlur(small, (0, 0), 3.0)  # second pass: no recoverable detail
    blurred = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
    img[Y1:Y2, X1:X2] = blurred[Y1 - PY1:Y2 - PY1, X1 - PX1:X2 - PX1]


def _label(img, text, x, y, color, scale=0.4, solid=True):
    """Readable small tag: white text on a solid box in the object's colour, kept inside the frame."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = int(min(max(0, x), img.shape[1] - tw - 4))
    y = int(min(max(th + 4, y), img.shape[0] - 2))
    if solid:
        cv2.rectangle(img, (x, y - th - 3), (x + tw + 3, y + 2), color, -1)
        cv2.putText(img, text, (x + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _speed_text(cat, v):
    if v is None or np.isnan(v):
        return ""
    return f"{v * 3.6:.0f} km/h" if cat.startswith("vehicle") else f"{v:.1f} m/s"


def render_video(video: str | Path, df: pd.DataFrame, out_path: str | Path, *, blur=True, boxes=False,
                 ids=True, trails=False, speed=False, trail_s: float = 1.5, params: dict | None = None,
                 ignore_poly=None, max_frames=None, label: str | None = None):
    """df: cleaned tracks (with category). Writes an H.264 mp4 (falls back to mp4v if ffmpeg missing)."""
    a = (params or {}).get("anonymize", {"box_expand": 0.35, "sigma_factor": 0.6, "min_sigma": 8, "max_gap_s": 1.0})
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes_all = interpolate_boxes(df, n, int(a["max_gap_s"] * fps))
    by_frame = {f: g for f, g in boxes_all.groupby("frame")}
    trail_pts = {}

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if ff:
        proc = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                 "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                                 "-pix_fmt", "yuv420p", str(out_path)], stdin=subprocess.PIPE)
        write = lambda fr: proc.stdin.write(fr.tobytes())
    else:
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        write = vw.write

    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(f)
        if g is not None:
            if blur:
                for r in g[g["category"].isin(["pedestrian", "fast_mover"])].itertuples():
                    _blur_box(img, r.x1, r.y1, r.x2, r.y2, a["box_expand"], a["sigma_factor"], a["min_sigma"])
            if boxes:
                for r in g.itertuples():
                    c = BOX_COLORS.get(r.category, (255, 255, 255))
                    if trails:
                        pts = trail_pts.setdefault(r.track_id, [])
                        pts.append((int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2)))
                        del pts[:-int(trail_s * fps)]
                        if len(pts) > 1:
                            cv2.polylines(img, [np.array(pts)], False, c, 2 if speed else 1, cv2.LINE_AA)
                    cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 1 if "ped" in r.category or r.category == "fast_mover" else 2)
                    if speed:
                        txt = f"#{int(r.track_id)} {_speed_text(r.category, getattr(r, 'speed_mps', np.nan))}"
                        _label(img, txt, r.x1, r.y1 - 2, c, 0.4)
                    elif ids:
                        cv2.putText(img, str(int(r.track_id)), (int(r.x1), int(r.y1) - 2), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.35, c, 1, cv2.LINE_AA)
        if ignore_poly is not None:
            for geom in polygons(ignore_poly):
                cv2.polylines(img, [np.array(geom.exterior.coords, np.int32)], True, (0, 0, 0), 1)
        if speed:
            items = [("pedestrian  #ID m/s", "pedestrian"), ("vehicle  #ID km/h", "vehicle_moving"),
                     ("parked vehicle", "vehicle_stationary"), ("fast mover / cyclist", "fast_mover")]
            x0, y0 = W - 190, H - 12 - 18 * len(items)
            ov = img.copy()
            cv2.rectangle(ov, (x0 - 6, y0 - 6), (W - 4, H - 6), (0, 0, 0), -1)
            img[:] = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
            for i, (name, key) in enumerate(items):
                cv2.rectangle(img, (x0, y0 + 18 * i), (x0 + 12, y0 + 12 + 18 * i), BOX_COLORS[key], -1)
                cv2.putText(img, name, (x0 + 18, y0 + 11 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if label:
            cv2.putText(img, f"{label}  t={f / fps:6.1f}s", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"{label}  t={f / fps:6.1f}s", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        write(img)
    cap.release()
    if ff:
        proc.stdin.close(); proc.wait()
    else:
        vw.release()
    return out_path
