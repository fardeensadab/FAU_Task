"""Turn each background plate into a rough height map for the 3D twin.

Depth Anything V2 estimates relative depth from one image. The camera looks
almost straight down, so anything closer to the camera than the street (trees,
poles, rooftops, parked trucks) sticks up from the ground. The street level is
found by fitting a plane to the road area, and what rises above it becomes the
height map. The model gives depth only up to an unknown scale, so heights are
approximate: --max-height sets how tall the highest point is drawn.

Writes, next to the plates in --twin (default website/assets/twin):
  height_<year>.png   8-bit height map, one cell per 4 pixels of the plate
and adds the height scale to meta.json.

Runs on CPU in a few minutes, or on a Colab GPU in seconds:
  pip install torch transformers pillow opencv-python pyyaml
  python scripts/make_depth.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[1]
CLIPS = {"2019": "clip2019", "2025": "clip2025", "2025full": "full2025"}


def ground_plane(disp, road_mask):
    """Least-squares plane through the road's disparity, refit without outliers."""
    ys, xs = np.nonzero(road_mask)
    z = disp[ys, xs]
    A = np.c_[np.ones_like(xs), xs, ys].astype(np.float64)
    keep = np.ones(len(z), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z - A @ coef
        keep = np.abs(res) < 1.5 * res[keep].std()
    yy, xx = np.mgrid[0:disp.shape[0], 0:disp.shape[1]]
    return coef[0] + coef[1] * xx + coef[2] * yy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", type=Path, default=ROOT / "website" / "assets" / "twin")
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Base-hf")
    ap.add_argument("--max-height", type=float, default=12.0,
                    help="meters given to the 99.5th percentile of the raised areas")
    ap.add_argument("--cell", type=int, default=4, help="plate pixels per height-map cell")
    ap.add_argument("--datasets", nargs="+", default=["2019", "2025"], choices=list(CLIPS))
    ap.add_argument("--thin-px", type=int, default=21,
                    help="raised features narrower than this many plate pixels are removed")
    a = ap.parse_args()

    device = 0 if torch.cuda.is_available() else -1
    depth = pipeline("depth-estimation", model=a.model, device=device)
    meta_path = a.twin / "meta.json"
    meta = json.loads(meta_path.read_text())

    for year in a.datasets:
        clip = CLIPS[year]
        ym = meta["years"].get(year, {})
        plate_file = (ym.get("plates") or {}).get("day", f"plate_{year}.jpg")   # daylight shows the most detail
        img = Image.open(a.twin / plate_file).convert("RGB")
        disp = depth(img)["predicted_depth"].squeeze().cpu().numpy().astype(np.float64)
        disp = cv2.resize(disp, img.size, interpolation=cv2.INTER_CUBIC)   # larger = closer

        cfg = yaml.safe_load((ROOT / "configs" / f"{clip}.yaml").read_text())
        road = np.zeros(disp.shape, np.uint8)
        cv2.fillPoly(road, [np.array(cfg["road"], np.int32)], 1)
        for poly in cfg.get("ignore") or []:
            cv2.fillPoly(road, [np.array(poly, np.int32)], 0)

        rise = disp - ground_plane(disp, road.astype(bool))
        rise = cv2.medianBlur(rise.astype(np.float32), 5)
        rise[rise < 0] = 0
        top = np.percentile(rise[rise > 0], 99.5)
        h = np.clip(rise / top, 0, 1) * a.max_height            # meters
        h[h < 0.4] = 0                                           # keep the street flat
        # drop thin features (poles, sign arms): as wedges in a single-view mesh they mislead
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.thin_px, a.thin_px))
        h = cv2.morphologyEx(h.astype(np.float32), cv2.MORPH_OPEN, k)
        for poly in cfg.get("ignore") or []:                     # camera housing: flat
            m = np.zeros(h.shape, np.uint8); cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
            h[m.astype(bool)] = 0

        small = cv2.resize(h, (img.size[0] // a.cell, img.size[1] // a.cell), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(a.twin / f"height_{year}.png"),
                    np.round(small / a.max_height * 255).astype(np.uint8))
        meta["years"][year]["height"] = {"file": f"height_{year}.png", "max_m": a.max_height,
                                         "cells": [small.shape[1], small.shape[0]], "model": a.model}
        print(year, "height map", small.shape, "raised share", round(float((small > 0).mean()), 3))

    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
