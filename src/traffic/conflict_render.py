"""Videos for item 7.

prediction video: for the chosen segment, every warned pair shows
  * dotted predicted paths of both road users for the next seconds,
  * "ghost" footprints where both would be at the predicted moment of contact,
  * a cross at the predicted contact point and a TTC countdown (yellow <3 s, orange <2 s, red <1 s),
  * and, when a real near-miss happens, a magenta ring with its measured TTC / PET.
review video: short clips around each detected near-miss, numbered, for manual checking (with a review sheet).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .conflicts import _pair_predictions, ANT_COLS, predicted_pet
from .render import BOX_COLORS, _blur_box, _label, interpolate_boxes

COL_SEV = [(1.0, (0, 0, 255)), (2.0, (0, 140, 255)), (np.inf, (0, 215, 255))]  # BGR: red, orange, yellow
MAGENTA = (255, 0, 255)


def _writer(path, fps, W, H):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if ff:
        p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                              "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                              "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        return (lambda fr: p.stdin.write(fr.tobytes())), (lambda: (p.stdin.close(), p.wait()))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    return vw.write, vw.release


def _sev_color(ttc):
    for lim, c in COL_SEV:
        if ttc <= lim:
            return c
    return COL_SEV[-1][1]


def _footprint_poly(x, y, hx, hy, L, W, ppm):
    """Rectangle corners (px) of a footprint centred at (x, y) m with heading (hx, hy)."""
    px, py = -hy, hx
    c = []
    for sl, sw in [(1, 1), (1, -1), (-1, -1), (-1, 1)]:
        c.append(((x + sl * hx * L / 2 + sw * px * W / 2) * ppm, (y + sl * hy * L / 2 + sw * py * W / 2) * ppm))
    return np.array(c, np.int32)


def _dotted(img, pts, color, every=2, r=2):
    for i, (x, y) in enumerate(pts):
        if i % every == 0:
            cv2.circle(img, (int(x), int(y)), r, color, -1, cv2.LINE_AA)


def warnings_for_frames(obj: pd.DataFrame, frames, cfg: dict, horizon: float):
    """Kalman (or line-fit) predictions for every pair at each listed frame; keeps pairs with predicted TTC."""
    model = cfg["video"].get("model", "kalman")
    show = cfg["video"]["show_ttc_s"]
    o = obj[obj["frame"].isin(frames) & (obj["n_hist"] >= cfg["anticipation"]["min_history_pts"])]
    out = {}
    for frame, f in o.groupby("frame"):
        vru = f[(f["role"] == "vru") & f["near_road"]]
        veh = f[f["role"] == "veh"]
        items = []
        for kind in ("pv", "vv"):
            if kind == "pv":
                if not (len(vru) and len(veh)):
                    continue
                A, B = vru, veh
                i, j = (m.ravel() for m in np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij"))
            else:
                if len(veh) < 2:
                    continue
                A = B = veh
                i, j = np.triu_indices(len(veh), 1)
            a = {c: A[c].to_numpy()[i] for c in ANT_COLS}
            b = {c: B[c].to_numpy()[j] for c in ANT_COLS}
            for d_ in (a, b):
                for c in ANT_COLS[3:17]:
                    d_[c] = d_[c].astype(float)
            near = np.hypot(b["kx"] - a["kx"], b["ky"] - a["ky"]) <= cfg["anticipation"]["max_pair_dist_m"]
            if not near.any():
                continue
            a = {c: v[near] for c, v in a.items()}; b = {c: v[near] for c, v in b.items()}
            pr = _pair_predictions(a, b, horizon, pet=False)
            k_ = "k" if model == "kalman" else "c"
            X = lambda d, c: d[{"x": f"{k_}x" if k_ == "k" else "cx_", "y": f"{k_}y" if k_ == "k" else "cy_",
                                 "vx": f"{k_}vx", "vy": f"{k_}vy", "hx": f"{k_}hx", "hy": f"{k_}hy"}[c]]
            ttc = pr["ttc_kf"] if model == "kalman" else pr["ttc_cv"]
            pet, ta, tb = predicted_pet(*(X(a, c) for c in ("x", "y", "vx", "vy", "hx", "hy")), a["L_c"], a["W_c"],
                                        *(X(b, c) for c in ("x", "y", "vx", "vy", "hx", "hy")), b["L_c"], b["W_c"],
                                        horizon, return_times=True)
            spa, spb = np.hypot(a["kvx"], a["kvy"]), np.hypot(b["kvx"], b["kvy"])
            if kind == "pv":
                gate = spb >= 1.0
            else:
                gate = np.maximum(spa, spb) >= 1.0
                pet = np.where(angle_ok(a, b), pet, np.inf)
            warn_ttc = np.isfinite(ttc) & (ttc <= show)
            warn_pet = np.isfinite(pet) & (pet <= cfg["anticipation"].get("warn_pet_s", 1.0))
            for k in np.nonzero((warn_ttc | warn_pet) & gate)[0]:
                use_ttc = bool(warn_ttc[k])
                st = dict(a=tuple(float(X(a, c)[k]) for c in ("x", "y", "vx", "vy", "hx", "hy")) + (a["L_c"][k], a["W_c"][k]),
                          b=tuple(float(X(b, c)[k]) for c in ("x", "y", "vx", "vy", "hx", "hy")) + (b["L_c"][k], b["W_c"][k]),
                          ids=(int(a["track_id"][k]), int(b["track_id"][k])), kind=kind)
                if use_ttc:
                    items.append(dict(st, mode="TTC", value=float(ttc[k]), ta=float(ttc[k]), tb=float(ttc[k])))
                else:
                    items.append(dict(st, mode="PET", value=float(pet[k]), ta=float(ta[k]), tb=float(tb[k])))
        out[frame] = items
    return out


def angle_ok(a, b, min_deg=30):
    from .conflicts import angle_deg
    return angle_deg(a["kvx"], a["kvy"], b["kvx"], b["kvy"]) >= min_deg


def _draw_warning(img, w, ppm, horizon):
    # colour: collision course by TTC (red < 1 s, orange < 2 s, yellow < 3 s); close crossing by PET (scaled x2)
    col = _sev_color(w["value"] if w["mode"] == "TTC" else 2 * w["value"])
    T = min(max(w["ta"], w["tb"]) + 0.6, horizon)
    taus = np.arange(0, T + 1e-9, 0.1)
    for key, tk in (("a", w["ta"]), ("b", w["tb"])):
        x, y, vx, vy, hx, hy, L, W = w[key]
        pts = np.c_[(x + vx * taus) * ppm, (y + vy * taus) * ppm]
        _dotted(img, pts, col, every=1, r=2)
        gx, gy = x + vx * tk, y + vy * tk
        poly = _footprint_poly(gx, gy, hx, hy, L, W, ppm)
        ov = img.copy()
        cv2.fillPoly(ov, [poly], col)
        img[:] = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
        cv2.polylines(img, [poly], True, col, 1, cv2.LINE_AA)
    xa, ya, vxa, vya = w["a"][:4]
    xb, yb, vxb, vyb = w["b"][:4]
    cx = ((xa + vxa * w["ta"]) + (xb + vxb * w["tb"])) / 2 * ppm
    cy = ((ya + vya * w["ta"]) + (yb + vyb * w["tb"])) / 2 * ppm
    s = 9
    cv2.line(img, (int(cx - s), int(cy - s)), (int(cx + s), int(cy + s)), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(img, (int(cx - s), int(cy + s)), (int(cx + s), int(cy - s)), (0, 0, 255), 3, cv2.LINE_AA)
    txt = f"TTC {w['value']:.1f}s" if w["mode"] == "TTC" else f"PET {w['value']:.1f}s in {max(w['ta'], w['tb']):.1f}s"
    _label(img, txt, cx + 10, cy - 8, col, 0.45)


def render_prediction_video(video, obj, df_boxes, events, cfg, info, f0, f1, out_path, title=""):
    """Prediction / warning video for frames [f0, f1)."""
    ppm, H = info["px_per_m"], cfg["anticipation"]["horizon_s"]
    proc = np.sort(obj.loc[(obj["frame"] >= f0) & (obj["frame"] < f1), "frame"].unique())
    warns = warnings_for_frames(obj, proc, cfg, H)
    boxes = interpolate_boxes(df_boxes[(df_boxes["frame"] >= f0 - 60) & (df_boxes["frame"] < f1 + 60)], f1, 30)
    by_frame = {f: g for f, g in boxes.groupby("frame")}
    ev = events.copy()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f0))
    write, close = _writer(out_path, fps, W, Hh)
    blur = cfg["video"].get("blur_pedestrians", True)
    last = []
    for f in range(int(f0), int(f1)):
        ok, img = cap.read()
        if not ok:
            break
        g = by_frame.get(f)
        if g is not None:
            for r in g.itertuples():
                if blur and r.category in ("pedestrian", "fast_mover"):
                    _blur_box(img, r.x1, r.y1, r.x2, r.y2, 0.35, 0.6, 8)
            for r in g.itertuples():
                c = BOX_COLORS.get(r.category, (200, 200, 200))
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 1)
        if f in warns:
            last = warns[f]
        for w in sorted(last, key=lambda w: -w["value"]):
            _draw_warning(img, w, ppm, H)
        t = f / fps
        for e in ev[(ev["time_s"] - t).abs() <= 1.0].itertuples():
            cx, cy = e.x * ppm, e.y * ppm
            cv2.circle(img, (int(cx), int(cy)), 34, MAGENTA, 3, cv2.LINE_AA)
            meas = f"TTC {e.min_ttc_s:.1f}s" if pd.notna(e.min_ttc_s) else f"PET {e.pet_s:.1f}s"
            _label(img, f"NEAR-MISS {e.subtype.split(' ')[0]}  {meas}", cx - 60, cy - 40, MAGENTA, 0.45)
        # header + legend
        ov = img.copy()
        cv2.rectangle(ov, (0, 0), (W, 44), (0, 0, 0), -1)
        img[:] = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
        mname = {"cv": "constant velocity", "kalman": "Kalman filter"}.get(cfg["video"].get("model"), cfg["video"].get("model"))
        cv2.putText(img, f"{title}  t={t:6.1f}s   prediction: {mname}, {H:.0f} s ahead",
                    (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "dots = predicted path   shaded = predicted position at contact/crossing   X = predicted "
                    "contact   magenta = real near-miss", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        write(img)
    cap.release()
    close()
    return out_path


def render_review_video(videos: dict, objs: dict, events: pd.DataFrame, info_by_clip: dict, cfg: dict, out_path,
                        sheet_path):
    """Clips of +-pad seconds around each event (worst first), with both road users highlighted."""
    pad = cfg["video"]["review_pad_s"]
    ev = events.sort_values("severity_s").head(cfg["video"]["review_top_n"]).reset_index(drop=True)
    writer, close, t_out, rows = None, None, 0.0, []
    for n, e in enumerate(ev.itertuples(), 1):
        ppm = info_by_clip[e.clip]["px_per_m"]
        cap = cv2.VideoCapture(str(videos[e.clip]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if writer is None:
            writer, close = _writer(out_path, fps, W, H)
        f0 = max(0, int((e.time_s - pad) * fps))
        f1 = int((e.time_s + pad) * fps)
        o = objs[e.clip]
        A = o[o["track_id"] == e.id_a].set_index("frame")
        B = o[o["track_id"] == e.id_b].set_index("frame")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        rows.append({"review_no": n, "event_id": e.event_id, "clip": e.clip, "time_in_clip_s": round(e.time_s, 2),
                     "time_in_review_video_s": round(t_out + (e.time_s - f0 / fps), 1), "subtype": e.subtype,
                     "min_ttc_s": round(e.min_ttc_s, 2), "pet_s": round(e.pet_s, 2), "min_gap_m": round(e.min_gap_m, 2),
                     "real_near_miss (yes/no/unsure)": "", "notes": ""})
        for f in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            for T, col in [(A, (0, 0, 255)), (B, (255, 128, 0))]:
                past = T[(T.index <= f) & (T.index >= f - int(2 * fps))]
                if len(past) > 1:
                    cv2.polylines(img, [np.c_[past["sx"], past["sy"]].astype(np.int32)], False, col, 2, cv2.LINE_AA)
                if len(T):
                    near = T.index[np.argmin(np.abs(T.index - f))]
                    if abs(near - f) <= 4:
                        r = T.loc[near]
                        cv2.rectangle(img, (int(r.x1) - 3, int(r.y1) - 3), (int(r.x2) + 3, int(r.y2) + 3), col, 2)
            t = f / fps
            if abs(t - e.time_s) <= 0.5:
                cv2.circle(img, (int(e.x * ppm), int(e.y * ppm)), 34, MAGENTA, 3, cv2.LINE_AA)
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W, 44), (0, 0, 0), -1)
            img[:] = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
            meas = " ".join([f"TTC {e.min_ttc_s:.2f}s" if pd.notna(e.min_ttc_s) else "",
                             f"PET {e.pet_s:.2f}s" if pd.notna(e.pet_s) else ""]).strip()
            cv2.putText(img, f"Review {n}/{len(ev)}  {e.event_id}  {e.subtype}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"{meas}  closest gap {e.min_gap_m:.1f} m   t={t - e.time_s:+.1f}s from the near-miss",
                        (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            writer(img)
        t_out += (f1 - f0) / fps
        cap.release()
    if close:
        close()
    pd.DataFrame(rows).to_csv(sheet_path, index=False)
    return out_path
