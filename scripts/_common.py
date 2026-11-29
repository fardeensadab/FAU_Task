import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_DATA_ROOT = REPO / "data"   # on Colab pass --data-root /content/drive/MyDrive/FAU_Task_data


def tracks_csv(data_root: Path, clip: str) -> Path:
    return Path(data_root) / "tracks" / f"{clip}_tracks.csv"


def resolve_scales(clips, data_root, prm):
    """Return {clip: px_per_m or None}. Uses one shared scale when calibration.shared is true and no clip
    config sets scale_px_per_m explicitly."""
    from traffic.config import load_clip
    from traffic.preprocess import load_tracks, shared_scale
    cfgs = {c: load_clip(REPO / "configs" / f"{c}.yaml") for c in clips}
    if any(cfg.scale_px_per_m for cfg in cfgs.values()) or not prm["calibration"].get("shared", True):
        return {c: cfg.scale_px_per_m for c, cfg in cfgs.items()}, None
    raws = [load_tracks(tracks_csv(data_root, c))[0] for c in clips]
    sc = shared_scale(raws, [cfgs[c].zones for c in clips], prm["calibration"]["car_length_m"])
    print(f"Shared scale: {sc['px_per_m']:.2f} px/m from {sc['n_vehicle_tracks']} vehicle tracks")
    return {c: sc["px_per_m"] for c in clips}, sc
