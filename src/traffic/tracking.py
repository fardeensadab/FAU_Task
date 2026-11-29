"""Detection + ByteTrack tracking with the Constellation YOLOv8 weights."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2

CSV_FIELDS = ["frame", "time_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "cx", "cy"]


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def run_tracking(video: str | Path, weights: str | Path, out_csv: str | Path, *, imgsz=832, conf=0.1,
                 iou=0.6, vid_stride=2, tracker="bytetrack.yaml", device=None, half=True,
                 max_frames: int | None = None, progress_every=500) -> dict:
    """Track every `vid_stride`-th frame and write one CSV row per tracked box."""
    from ultralytics import YOLO
    import torch

    video, out_csv = Path(video), Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    info = video_info(video)
    fps = info["fps"]
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    half = bool(half and device != "cpu")

    model = YOLO(str(weights))
    names = model.names
    t0 = time.time()
    n_rows = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        stream = model.track(source=str(video), stream=True, persist=True, imgsz=imgsz, conf=conf, iou=iou,
                             vid_stride=vid_stride, tracker=str(tracker), device=device, half=half,
                             verbose=False)
        for i, r in enumerate(stream):
            frame = i * vid_stride
            if max_frames is not None and frame >= max_frames:
                break
            b = r.boxes
            if b is not None and b.id is not None and len(b):
                xyxy = b.xyxy.cpu().numpy()
                ids = b.id.int().cpu().numpy()
                cls = b.cls.int().cpu().numpy()
                cf = b.conf.cpu().numpy()
                for (x1, y1, x2, y2), tid, c, s in zip(xyxy, ids, cls, cf):
                    w.writerow([frame, round(frame / fps, 4), int(tid), names[int(c)], round(float(s), 3),
                                round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1),
                                round(float((x1 + x2) / 2), 1), round(float((y1 + y2) / 2), 1)])
                    n_rows += 1
            if progress_every and i and i % progress_every == 0:
                el = time.time() - t0
                print(f"  frame {frame}/{info['n_frames']}  {i / el:.1f} it/s", flush=True)

    elapsed = time.time() - t0
    if max_frames is not None:
        info["n_frames"] = min(info["n_frames"], max_frames)  # test runs: metrics use the processed span
    meta = {**info, "video": str(video), "weights": str(weights), "imgsz": imgsz, "conf": conf, "iou": iou,
            "vid_stride": vid_stride, "tracker": str(tracker), "device": str(device), "half": half,
            "rows": n_rows, "elapsed_s": round(elapsed, 1), "names": names}
    with open(out_csv.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done: {n_rows} rows in {elapsed:.0f}s -> {out_csv}")
    return meta
