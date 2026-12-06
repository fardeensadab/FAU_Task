"""Load clip/zone configs and build shapely geometry."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAME_W = FRAME_H = 832


def polygons(geom):
    """Yield the polygon parts of any shapely geometry (skips stray lines/points from set operations)."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from polygons(g)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_params(path: str | Path | None = None) -> dict:
    return load_yaml(path or REPO_ROOT / "configs" / "params.yaml")


def params_for(clip_raw: dict, params: dict) -> dict:
    """Shared parameters with a clip's own `params_override` section merged in (nested keys)."""
    import copy

    def merge(a, b):
        for k, v in b.items():
            a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a
    return merge(copy.deepcopy(params), clip_raw.get("params_override") or {})


@dataclass
class Zones:
    road: Polygon
    crosswalks: dict[str, Polygon]
    ignore: Polygon | None
    frame: Polygon = field(default_factory=lambda: box(0, 0, FRAME_W, FRAME_H))

    @property
    def crosswalk_union(self):
        return unary_union(list(self.crosswalks.values()))

    @property
    def valid(self):
        """Frame area minus ignored regions."""
        return self.frame.difference(self.ignore) if self.ignore is not None else self.frame

    @property
    def center(self):
        return self.crosswalk_union.centroid

    def road_outside_crosswalks(self, tol_px: float, curb_px: float = 0.0):
        """Road surface away from crosswalks (tol_px leeway) and away from the curb edge (curb_px)."""
        road = self.road.buffer(-curb_px) if curb_px else self.road
        return road.difference(self.crosswalk_union.buffer(tol_px)).intersection(self.valid)

    def sidewalk_band(self, width_px: float):
        return self.road.buffer(width_px).difference(self.road).intersection(self.valid)

    def waiting_zone(self, dist_px: float, sidewalk_width_px: float):
        """Curb areas next to crosswalk ends (outside the road, within dist_px of a crosswalk)."""
        near = self.crosswalk_union.buffer(dist_px)
        return near.difference(self.road).intersection(self.sidewalk_band(sidewalk_width_px))


@dataclass
class ClipConfig:
    name: str
    label: str
    video: str
    raw: dict
    zones: Zones
    scale_px_per_m: float | None


def load_clip(path: str | Path) -> ClipConfig:
    c = load_yaml(path)
    ignore = unary_union([Polygon(p) for p in c.get("ignore") or []]) if c.get("ignore") else None
    zones = Zones(
        road=Polygon(c["road"]),
        crosswalks={k: Polygon(v) for k, v in c["crosswalks"].items()},
        ignore=ignore,
    )
    return ClipConfig(c["name"], str(c["label"]), c["video"], c, zones, c.get("scale_px_per_m"))


def clip_config_path(name: str) -> Path:
    return REPO_ROOT / "configs" / f"{name}.yaml"
