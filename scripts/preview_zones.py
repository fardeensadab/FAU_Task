"""Draw the configured zones on a background frame of each clip, to check the polygons.

    python scripts/preview_zones.py --data-root /content/drive/MyDrive/FAU_Task_data
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _common import DEFAULT_DATA_ROOT, REPO
from traffic.config import load_clip, load_params, polygons
from traffic import viz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--px-per-m", type=float, default=12.0, help="only for drawing derived zones")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    a = ap.parse_args()
    prm = load_params()
    fig, axes = plt.subplots(1, len(a.clips), figsize=(7 * len(a.clips), 7))
    for ax, clip in zip(axes, a.clips):
        c = load_clip(REPO / "configs" / f"{clip}.yaml")
        bg = viz.background_plate(a.data_root / c.video, n=25)
        ax.imshow(bg)
        z = c.zones
        ppm = c.scale_px_per_m or a.px_per_m
        for geom, col, lab in [(z.sidewalk_band(prm["zones"]["sidewalk_band_m"] * ppm), "cyan", "sidewalk band"),
                               (z.waiting_zone(prm["zones"]["waiting_zone_m"] * ppm, prm["zones"]["sidewalk_band_m"] * ppm), "lime", "waiting zones"),
                               (z.road, "red", "road")] + [(p, "yellow", None) for p in z.crosswalks.values()]:
            for g in polygons(geom):
                x, y = g.exterior.xy
                ax.plot(x, y, color=col, lw=1.5)
        for col, lab in [("red", "road"), ("yellow", "crosswalks"), ("cyan", "sidewalk band"), ("lime", "waiting zones")]:
            ax.plot([], [], color=col, label=lab)
        if z.ignore is not None:
            for g in polygons(z.ignore):
                x, y = g.exterior.xy
                ax.fill(x, y, color="black", alpha=0.6)
        ax.legend(loc="lower left", fontsize=8)
        ax.set_title(c.label); ax.axis("off")
    out = a.results / "figures" / "fig00_zones.png"
    viz.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main()
