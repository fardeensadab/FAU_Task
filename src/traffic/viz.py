"""Figures: background plate, heatmaps, trajectories, comparison charts."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FRAME_W, FRAME_H, Zones, polygons

COLORS = {"2019": "#3b6fb6", "2025": "#d9822b"}
CAT_COLORS = {"pedestrian": "#e0301e", "vehicle_moving": "#1f77b4", "fast_mover": "#2ca02c",
              "vehicle_stationary": "#7f7f7f"}


def background_plate(video: str | Path, n: int = 40) -> np.ndarray:
    """Median of n evenly spaced frames: removes moving objects, gives a clean RGB background."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
    return cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)


def _outline(ax, zones: Zones, cw=True, road=True, color="white"):
    if road:
        x, y = zones.road.exterior.xy
        ax.plot(x, y, color=color, lw=0.8, alpha=0.7)
    if cw:
        for p in zones.crosswalks.values():
            x, y = p.exterior.xy
            ax.plot(x, y, color="yellow", lw=1.0, alpha=0.9)
    if zones.ignore is not None:
        for g in polygons(zones.ignore):
            x, y = g.exterior.xy
            ax.fill(x, y, color="black", alpha=0.5)


def density_map(x, y, cell_px=4, sigma_px=6, weights=None):
    nx, ny = FRAME_W // cell_px, FRAME_H // cell_px
    h, _, _ = np.histogram2d(np.asarray(y), np.asarray(x), bins=[ny, nx], range=[[0, FRAME_H], [0, FRAME_W]],
                             weights=weights)
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), sigma_px / cell_px)
    return cv2.resize(h, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)


def heatmap(ax, bg, zones, x, y, title, cell_px=4, sigma_px=6, cmap="inferno", vmax=None, log=True):
    ax.imshow(bg)
    if len(x):
        h = density_map(x, y, cell_px, sigma_px)
        if log:
            h = np.log1p(h)
        vmax = vmax or (np.percentile(h[h > 0], 99.5) if (h > 0).any() else 1)
        hm = np.ma.masked_less_equal(h, 0.02 * vmax)
        im = ax.imshow(hm, cmap=cmap, alpha=0.75, vmin=0, vmax=vmax)
    else:
        im = None
    _outline(ax, zones)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    return im


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pair_heatmaps(clips, getter, title, path, **kw):
    """clips: list of (label, bg, zones, data). getter(data) -> (x, y)."""
    fig, axes = plt.subplots(1, len(clips), figsize=(6 * len(clips), 6.2))
    axes = np.atleast_1d(axes)
    for ax, (label, bg, zones, data) in zip(axes, clips):
        x, y = getter(data)
        heatmap(ax, bg, zones, x, y, f"{label}  (n points={len(x)})", **kw)
    fig.suptitle(title, fontsize=13)
    save(fig, path)


def trajectories(ax, bg, zones, df, title, max_tracks=400):
    ax.imshow(bg, alpha=0.8)
    for cat in ["vehicle_moving", "pedestrian", "fast_mover"]:
        sub = df[df["category"] == cat]
        ids = sub["track_id"].unique()[:max_tracks]
        for tid in ids:
            g = sub[sub["track_id"] == tid]
            ax.plot(g["sx"], g["sy"], color=CAT_COLORS[cat], lw=0.7, alpha=0.45)
    _outline(ax, zones, road=False)
    for cat, c in CAT_COLORS.items():
        ax.plot([], [], color=c, label=cat.replace("_", " "))
    ax.legend(loc="lower right", fontsize=7, framealpha=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, FRAME_W); ax.set_ylim(FRAME_H, 0)
    ax.axis("off")


def crosswalk_usage_fig(results, path):
    """results: list of (label, bg, zones, usage_dict). Grid heatmap per crosswalk + lateral profiles."""
    names = list(results[0][3].keys())
    fig, axes = plt.subplots(len(results) + 1, len(names), figsize=(4.2 * len(names), 3.6 * (len(results) + 1)))
    for r, (label, bg, zones, usage) in enumerate(results):
        for c, name in enumerate(names):
            ax = axes[r, c]
            u = usage[name]
            x0, y0, x1, y1 = u["bounds"]
            grid = np.array(u["grid"], float)
            ax.imshow(bg[int(y0):int(y1), int(x0):int(x1)], extent=[x0, x1, y1, y0])
            ax.imshow(np.ma.masked_equal(grid, 0), cmap="viridis", alpha=0.8, extent=[x0, x1, y1, y0])
            ax.set_title(f"{label} {name}: {u['n_tracks']} peds, {u['pct_cells_unused']}% cells unused", fontsize=8)
            ax.axis("off")
    for c, name in enumerate(names):
        ax = axes[-1, c]
        for label, _, _, usage in results:
            share = usage[name]["lateral_share"]
            ax.plot(np.linspace(0.05, 0.95, len(share)), share, marker="o", label=label, color=COLORS.get(label))
        ax.axhline(1 / len(share), color="grey", ls="--", lw=0.8, label="uniform")
        edge = ("top → bottom" if results[0][3][name]["horizontal"] else "left → right")
        ax.set_xlabel(f"position across crosswalk width ({edge})", fontsize=8)
        ax.set_ylabel("share of pedestrian time", fontsize=8)
        ax.set_title(f"{name}: lateral use", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Crosswalk usage (cells = unique pedestrians per 0.5 m cell)", fontsize=12)
    fig.tight_layout()
    save(fig, path)


def bar_compare(ax, labels, values, title, ylabel, fmt="{:.1f}"):
    bars = ax.bar(labels, values, color=[COLORS.get(l, "grey") for l in labels])
    for b, v in zip(bars, values):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=8)


def dist_compare(ax, series: dict, title, xlabel, bins=30, rng=None):
    for label, s in series.items():
        s = pd.Series(s).dropna()
        if len(s):
            ax.hist(s, bins=bins, range=rng, density=True, alpha=0.5, label=f"{label} (n={len(s)}, median={s.median():.2f})",
                    color=COLORS.get(label))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("density", fontsize=8)
    ax.legend(fontsize=7)
