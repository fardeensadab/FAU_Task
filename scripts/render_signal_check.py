"""Draw the reconstructed signal on the real video, to check by eye that vehicles move on green.

    python scripts/render_signal_check.py --data-root /content/drive/MyDrive/FAU_Task_data --clip full2025

Needs results/intelligence/<clip>/signal.json (scripts/run_intelligence.py). By default renders 3 minutes from
each lighting period; choose others with --windows 60-240 900-1080. Writes
results/intelligence/<clip>/signal_check_<start>-<end>s.mp4

What you see: a bar on each stop line (green, amber for the change interval, red) and a walking figure on each
crosswalk while its walk signal is on. If the reconstruction is right, queues start moving when their bar
turns green and people step off the curb when the walking figure appears.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from _common import DEFAULT_DATA_ROOT, REPO
from traffic import intelligence as I
from traffic.config import load_clip

GREEN, AMBER, RED, WHITE = (60, 200, 60), (40, 190, 240), (40, 40, 220), (255, 255, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--windows", nargs="*", default=None, help="start-end in seconds, e.g. 60-240")
    ap.add_argument("--crf", type=int, default=26)
    a = ap.parse_args()
    c = load_clip(REPO / "configs" / f"{a.clip}.yaml")
    out = a.data_root / "results" / "intelligence" / a.clip
    sig = json.loads((out / "signal.json").read_text())
    if not sig.get("ok"):
        raise SystemExit("No signal fitted for this clip.")
    periods = c.raw.get("periods") or {"all": [0, 240]}
    wins = ([tuple(map(float, w.split("-"))) for w in a.windows] if a.windows
            else [(p0 + 60, p0 + 240) for p0, _ in periods.values()])
    geo = I.geometry(c.zones)
    cw = {k: [int(v) for v in p.bounds] for k, p in c.zones.crosswalks.items()}
    lead, C = sig.get("walk_lead_s", 0.0), sig["cycle_s"]
    walk_start = {"NS": sig["offset_s"], "EW": sig["offset_s"] + sig["ns_green_s"] + sig["clearance_s"]}
    walk_len = {"NS": sig["ns_green_s"], "EW": sig["ew_green_s"]}

    cap = cv2.VideoCapture(str(a.data_root / c.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    for t0, t1 in wins:
        path = out / f"signal_check_{int(t0)}-{int(t1)}s.mp4"
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
        ok, f = cap.read()
        if not ok:
            print("cannot read", t0); continue
        h, w = f.shape[:2]
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        n = int((t1 - t0) * fps)
        for i in range(n):
            if i:
                ok, f = cap.read()
                if not ok:
                    break
            t = t0 + i / fps
            ph, into, left = I.phase_at(t, sig)
            ph, left = str(ph), float(left)
            for app, (col, thr, sgn) in geo["stop"].items():
                own = I.PHASE_OF[app]
                color = GREEN if ph == own else (AMBER if ph == "change" and _was(own, t, sig) else RED)
                name = I.NAMES[app]
                x0, y0, x1, y1 = cw[name]
                if col == "sy":
                    y = int(thr)
                    cv2.line(f, (x0, y), (x1, y), (0, 0, 0), 9); cv2.line(f, (x0, y), (x1, y), color, 5)
                else:
                    x = int(thr)
                    cv2.line(f, (x, y0), (x, y1), (0, 0, 0), 9); cv2.line(f, (x, y0), (x, y1), color, 5)
            for name, (x0, y0, x1, y1) in cw.items():
                grp = I.CROSSWALK_PHASE[name]
                walk = np.mod(t - walk_start[grp] + lead, C) < walk_len[grp] + lead
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                cv2.circle(f, (cx, cy), 15, (0, 0, 0), -1)
                cv2.circle(f, (cx, cy), 13, WHITE if walk else RED, 2)
                if walk:
                    cv2.putText(f, "W", (cx - 8, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
            label = {"NS": "north-south green", "EW": "east-west green", "change": "change"}[ph]
            cv2.rectangle(f, (0, h - 34), (w, h), (0, 0, 0), -1)
            cv2.putText(f, f"t = {t:6.1f} s   reconstructed signal: {label}, {left:4.1f} s left   (cycle {C} s)",
                        (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
            ff.stdin.write(f.tobytes())
        ff.stdin.close(); ff.wait()
        print("->", path)
    cap.release()


def _was(own, t, sig):
    """True if the change interval at time t follows this phase's green (amber for it, red for the others)."""
    ph, _, _ = I.phase_at(t - sig["clearance_s"] - 0.01, sig)
    return str(ph) == own


if __name__ == "__main__":
    main()
