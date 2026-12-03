"""Yielding at crosswalks (extra analysis): do vehicles slow down or stop when a pedestrian is in their path?

    python scripts/run_yielding.py --data-root /content/drive/MyDrive/FAU_Task_data

Uses the existing tracks (tracks/<clip>_tracks.csv), the same cleaning as run_analysis.py and the shared scale.
Outputs
  results/yielding/passes_<clip>.csv       one row per vehicle x crosswalk it drove into
  results/yielding/speed_profiles.csv      mean speed by distance to the crosswalk (1 m bins, 95% bootstrap interval)
  results/yielding/yielding_summary.csv    per year x movement x group; *_not_queued rows exclude vehicles queued
                                           behind another vehicle
  results/yielding/year_comparison.csv     2019 vs 2025 for the same movement and group
  results/yielding/summary.md
  results/figures/fig11_yielding_speed_profiles.png, fig12_yielding_summary.png
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from _common import DEFAULT_DATA_ROOT, REPO, resolve_scales, tracks_csv
from traffic import viz
from traffic import yielding as Y
from traffic.config import load_clip, load_params
from traffic.preprocess import load_tracks, prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--results", type=Path, default=None)
    a = ap.parse_args()
    res = a.results or a.data_root / "results"
    out = res / "yielding"
    out.mkdir(parents=True, exist_ok=True)
    prm = load_params()
    sj = res / "scale.json"
    if sj.exists():
        s = json.loads(sj.read_text())["px_per_m"]
        scales = {c: s for c in a.clips}
    else:
        scales, _ = resolve_scales(a.clips, a.data_root, prm)

    P_by, prof_by, summ = {}, {}, []
    for clip in a.clips:
        c = load_clip(REPO / "configs" / f"{clip}.yaml")
        raw, meta = load_tracks(tracks_csv(a.data_root, clip))
        df, _, info = prepare(raw, meta, c.zones, prm, scales[clip])
        P, R = Y.find_passes(df, c.zones, info["px_per_m"])
        P.round(3).to_csv(out / f"passes_{clip}.csv", index=False)
        pr = Y.profiles(R)
        P_by[c.label], prof_by[c.label] = P, pr
        summ.append(Y.summarize(P).assign(year=c.label, scope="all passes"))
        summ.append(Y.summarize(P[~P["queued_behind_vehicle"]]).assign(year=c.label, scope="not queued"))
        print(f"[{clip}] {len(P)} vehicle-crosswalk passes, {int(P['used'].sum())} with >= 5 m of approach seen")

    profiles = pd.concat([p.assign(year=l) for l, p in prof_by.items()], ignore_index=True)
    profiles.round(3).to_csv(out / "speed_profiles.csv", index=False)
    S = pd.concat(summ, ignore_index=True)
    S = S[["year", "scope"] + [c for c in S.columns if c not in ("year", "scope")]]
    S.to_csv(out / "yielding_summary.csv", index=False)
    YC = Y.compare_years(P_by)
    YC.to_csv(out / "year_comparison.csv", index=False)

    fig_dir = res / "figures"
    Y.fig_profiles(prof_by, viz.COLORS, fig_dir / "fig11_yielding_speed_profiles.png")
    Y.fig_summary(P_by, viz.COLORS, fig_dir / "fig12_yielding_summary.png")

    md = ["# Yielding at crosswalks", "",
          "One pass = one moving vehicle driving into one crosswalk. Only passes with at least 5 m of approach in view "
          "are used. 'Pedestrian in path' = a pedestrian on that crosswalk within 6 m of the point where the vehicle "
          "enters it, while the vehicle was in its last 10 m. Stopped = lowest speed in the last 10 m < 0.5 m/s; "
          "slowed = < 1.5 m/s (5.4 km/h). p values: Mann-Whitney (lowest speed) and Fisher exact (slowed), "
          "pedestrian in path vs not, same year and movement.", "",
          "Movements: turning = leaving the intersection after a turn (crosses pedestrians who usually have a green "
          "light: the real yielding case); entering = driving into the intersection (a stop is mostly a red light); "
          "straight = leaving straight ahead.", "",
          "## Per year", "", S.to_markdown(index=False), "", "## 2019 vs 2025", "", YC.to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(S[S["scope"] == "all passes"].to_string(index=False))
    print(YC.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
