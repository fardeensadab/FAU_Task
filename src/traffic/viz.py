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


# ------------------------------------------------------------------ clearer trajectory figures
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


def _faded(bg, keep=0.45):
    """Greyscale, lightened background so coloured trajectories stand out."""
    g = np.dot(bg[..., :3], [0.299, 0.587, 0.114])[..., None].repeat(3, axis=2)
    return (keep * g + (1 - keep) * 255).astype(np.uint8)


def _tracks(df, cats, min_path_px):
    for tid, g in df[df["category"].isin(cats)].groupby("track_id"):
        g = g.sort_values("frame")
        xy = g[["sx", "sy"]].to_numpy()
        if len(xy) > 2 and np.hypot(*np.diff(xy, axis=0).T).sum() >= min_path_px:
            yield tid, g, xy


def traj_by_heading(ax, bg, zones, df, title, px_per_m, min_path_m=4.0):
    """Pedestrian paths coloured by walking direction (compass colours)."""
    ax.imshow(_faded(bg))
    segs, ang = [], []
    for _, g, xy in _tracks(df, ["pedestrian"], min_path_m * px_per_m):
        d = np.diff(xy, axis=0)
        segs.append(np.stack([xy[:-1], xy[1:]], axis=1))
        ang.append(np.degrees(np.arctan2(-d[:, 1], d[:, 0])) % 360)   # 0 = east, 90 = north
    if segs:
        lc = LineCollection(np.concatenate(segs), cmap="hsv", norm=Normalize(0, 360), linewidths=1.1, alpha=0.75)
        lc.set_array(np.concatenate(ang))
        ax.add_collection(lc)
    _outline(ax, zones, road=False)
    ax.set_xlim(0, FRAME_W); ax.set_ylim(FRAME_H, 0); ax.axis("off")
    ax.set_title(f"{title}  ({len(segs)} pedestrians)", fontsize=10)
    # compass legend
    ins = ax.inset_axes([0.80, 0.80, 0.18, 0.18], projection="polar")
    th = np.linspace(0, 2 * np.pi, 361)
    ins.scatter(th, np.ones_like(th), c=np.degrees(th), cmap="hsv", s=12, norm=Normalize(0, 360))
    ins.set_yticks([]); ins.set_xticks(np.radians([0, 90, 180, 270]), ["E", "N", "W", "S"], fontsize=7)
    ins.set_ylim(0, 1.2); ins.grid(False); ins.set_facecolor((1, 1, 1, 0.7))


def traj_by_speed(ax, bg, zones, df, title, px_per_m, cats=("vehicle_moving",), vmax=40, unit="km/h",
                  min_path_m=10.0, cmap="plasma"):
    """Paths coloured by instantaneous speed."""
    ax.imshow(_faded(bg))
    segs, spd = [], []
    k = 3.6 if unit == "km/h" else 1.0
    for _, g, xy in _tracks(df, list(cats), min_path_m * px_per_m):
        segs.append(np.stack([xy[:-1], xy[1:]], axis=1))
        spd.append(g["speed_mps"].to_numpy()[1:] * k)
    if segs:
        lc = LineCollection(np.concatenate(segs), cmap=cmap, norm=Normalize(0, vmax), linewidths=1.3, alpha=0.8)
        lc.set_array(np.concatenate(spd))
        ax.add_collection(lc)
        cb = plt.colorbar(lc, ax=ax, fraction=0.04, pad=0.01)
        cb.set_label(unit, fontsize=8)
    _outline(ax, zones, road=False)
    ax.set_xlim(0, FRAME_W); ax.set_ylim(FRAME_H, 0); ax.axis("off")
    ax.set_title(f"{title}  ({len(segs)} tracks)", fontsize=10)


def _resample(xy, n=60):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if d[-1] == 0:
        return np.repeat(xy[:1], n, axis=0)
    s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]


def _quadrant(x, y, cx, cy):
    return ("N" if y < cy else "S") + ("W" if x < cx else "E")


def flow_lines(ax, bg, zones, df, title, kind, px_per_m, min_count=2):
    """Main flows: median path for each origin->destination, line width = number of tracks.
    kind='pedestrian': corner to corner (NW/NE/SW/SE); kind='vehicle': street arm to street arm (N/S/E/W)."""
    from .analysis import _arm  # same arm definition as the OD table
    import shapely
    ax.imshow(_faded(bg, 0.4))
    c = zones.center
    groups = {}
    if kind == "pedestrian":
        offroad = lambda x, y: not shapely.contains_xy(zones.road, x, y)
        for _, g, xy in _tracks(df, ["pedestrian"], 6 * px_per_m):
            (x0, y0), (x1, y1) = xy[0], xy[-1]
            if not (offroad(x0, y0) and offroad(x1, y1)):
                continue
            a, b = _quadrant(x0, y0, c.x, c.y), _quadrant(x1, y1, c.x, c.y)
            if a != b:
                groups.setdefault((a, b), []).append(_resample(xy))
        cmap = plt.get_cmap("tab20")
    else:
        for _, g, xy in _tracks(df, ["vehicle_moving"], 15 * px_per_m):
            (x0, y0), (x1, y1) = xy[0], xy[-1]
            if np.hypot(x0 - c.x, y0 - c.y) < 200 or np.hypot(x1 - c.x, y1 - c.y) < 200:
                continue
            a = _arm(np.array([x0]), np.array([y0]), c.x, c.y)[0]
            b = _arm(np.array([x1]), np.array([y1]), c.x, c.y)[0]
            if a != b:
                groups.setdefault((a, b), []).append(_resample(xy))
        cmap = plt.get_cmap("tab10")
    items = sorted([(k, v) for k, v in groups.items() if len(v) >= min_count], key=lambda kv: -len(kv[1]))
    mx = max([len(v) for _, v in items], default=1)
    for i, ((a, b), paths) in enumerate(items):
        med = np.median(np.stack(paths), axis=0)
        w = 1.5 + 9 * len(paths) / mx
        col = cmap(i % cmap.N)
        ax.plot(med[:, 0], med[:, 1], color=col, lw=w, alpha=0.75, solid_capstyle="round",
                label=f"{a}→{b}: {len(paths)}")
        j = int(0.75 * len(med))
        ax.annotate("", xy=med[j + 1], xytext=med[j - 1],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0, mutation_scale=10 + w * 2))
    _outline(ax, zones, road=False)
    ax.set_xlim(0, FRAME_W); ax.set_ylim(FRAME_H, 0); ax.axis("off")
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.85, ncol=2 if len(items) > 8 else 1,
              title="from→to: count", title_fontsize=7)
    ax.set_title(title, fontsize=10)
