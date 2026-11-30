"""Compute all behaviour metrics (items 1-5), per-ID exports and the 2019-vs-2025 comparison figures.

    python scripts/run_analysis.py --data-root /content/drive/MyDrive/FAU_Task_data

Outputs
  results/<clip>/metrics.json, counts_per_minute.csv, od_vehicles.csv, wait_episodes.csv, tracks_summary.csv
  results/figures/fig01..fig10*.png
  results/summary.csv, results/summary.md
  <data-root>/exports/<clip>/tracks_by_frame.csv, tracks_summary.csv, mot_<clip>.txt, README_columns.txt
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import DEFAULT_DATA_ROOT, REPO, resolve_scales, tracks_csv
from traffic import analysis as A
from traffic import viz
from traffic.config import load_clip, load_params
from traffic.export import export_all
from traffic.preprocess import load_tracks, prepare


def analyse_clip(clip, data_root, prm, res_dir, bg_cache, scale=None):
    exports_dir = Path(data_root) / "exports"
    c = load_clip(REPO / "configs" / f"{clip}.yaml")
    raw, meta = load_tracks(tracks_csv(data_root, clip))
    df, summ, info = prepare(raw, meta, c.zones, prm, scale)
    out = res_dir / clip
    out.mkdir(parents=True, exist_ok=True)

    m = {"clip": clip, "label": c.label, "info": {k: v for k, v in info.items() if not k.startswith("_")}}
    m["counts"] = A.counts(summ, info)
    cpm = A.counts_per_minute(summ)
    m["density"], ts = A.density(df, c.zones, info, prm)
    m["speeds"] = A.speeds(summ)
    od = A.vehicle_od(df, c.zones)
    m["crossing"], outside_pts, cross_per = A.crossing_behaviour(df, c.zones, info, prm)
    usage = A.crosswalk_usage(df, c.zones, info, prm)
    m["crosswalk_usage"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("grid", "bounds")} for k, v in usage.items()}
    m["waiting"], episodes, still_pts = A.waiting(df, c.zones, info, prm)

    cpm.to_csv(out / "counts_per_minute.csv")
    od.to_csv(out / "od_vehicles.csv")
    episodes.round(2).to_csv(out / "wait_episodes.csv", index=False)
    ts.iloc[:, :].round(2).to_csv(out / "density_timeseries.csv")
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=float))

    exp = export_all(clip, df, summ, c.zones, info, prm, cross_per, episodes, exports_dir / clip)
    (out / "tracks_summary.csv").write_bytes((exp / "tracks_summary.csv").read_bytes())

    video = Path(data_root) / c.video
    if clip not in bg_cache:
        bg_cache[clip] = viz.background_plate(video) if video.exists() else np.full((832, 832, 3), 128, np.uint8)
    print(f"[{clip}] scale {info['px_per_m']:.2f} px/m | peds {m['counts']['n_pedestrian']} | "
          f"vehicles {m['counts']['n_vehicle_moving']} | outside crosswalk {m['crossing']['pct_outside_crosswalk']}%")
    return dict(clip=clip, label=c.label, cfg=c, df=df, summ=summ, info=info, m=m, cpm=cpm, ts=ts, od=od,
                outside=outside_pts, usage=usage, episodes=episodes, still=still_pts, bg=bg_cache[clip])


def figures(R, prm, fig_dir):
    L = [r["label"] for r in R]
    hk = dict(cell_px=prm["heatmap"]["cell_px"], sigma_px=prm["heatmap"]["sigma_px"])

    # 0b. fixed objects removed by the static filter
    fig, ax = plt.subplots(1, len(R), figsize=(7 * len(R), 7))
    for a_, r in zip(np.atleast_1d(ax), R):
        a_.imshow(r["bg"])
        mk = r["info"].get("_hotspot_mask")
        if mk is not None and mk.any():
            big = cv2.resize(mk.astype(np.uint8), (832, 832), interpolation=cv2.INTER_NEAREST)
            a_.imshow(np.ma.masked_equal(big, 0), cmap="autumn", alpha=0.7)
        sf = r["info"]["static_filter"]
        a_.set_title(f"{r['label']}: fixed objects detected as pedestrians\n"
                     f"{sf['ped_rows_removed_pct']}% of pedestrian detections removed", fontsize=10)
        a_.axis("off")
    viz.save(fig, fig_dir / "fig00b_static_objects_removed.png")

    # 1. counts
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    viz.bar_compare(ax[0], L, [r["m"]["counts"]["pedestrian_per_min"] for r in R], "Pedestrians per minute", "unique IDs / min")
    viz.bar_compare(ax[1], L, [r["m"]["counts"]["vehicle_moving_per_min"] for r in R], "Moving vehicles per minute", "unique IDs / min")
    for r in R:
        for cat, ls in [("pedestrian", "-"), ("vehicle_moving", "--")]:
            if cat in r["cpm"]:
                ax[2].plot(r["cpm"].index, r["cpm"][cat], ls, marker="o", color=viz.COLORS.get(r["label"]),
                           label=f"{r['label']} {cat.replace('_', ' ')}")
    ax[2].set_title("New arrivals per minute", fontsize=10); ax[2].set_xlabel("minute"); ax[2].legend(fontsize=7)
    viz.save(fig, fig_dir / "fig01_counts.png")

    # 2. density
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    for i, (k, t) in enumerate([("ped_sidewalk", "Pedestrians on sidewalks"), ("ped_crosswalk", "Pedestrians on crosswalks"),
                                ("veh_road", "Vehicles on road (incl. parked)")]):
        viz.bar_compare(ax[i], L, [r["m"]["density"][k]["density_per_100m2"] for r in R], t, "objects per 100 m²", "{:.2f}")
    for r in R:
        s = r["ts"]["ped_total"].rolling(int(10 * r["info"]["fps_eff"]), min_periods=1).mean()
        ax[3].plot(r["ts"]["time_s"] / 60, s, color=viz.COLORS.get(r["label"]), label=r["label"])
    ax[3].set_title("Pedestrians in view (10 s average)", fontsize=10); ax[3].set_xlabel("minute"); ax[3].legend(fontsize=8)
    viz.save(fig, fig_dir / "fig02_density.png")

    # 3. speeds
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    viz.dist_compare(ax[0], {r["label"]: r["summ"].query("category=='pedestrian'")["median_moving_speed_mps"] for r in R},
                     "Pedestrian walking speed (per ID)", "m/s", rng=(0, 3))
    viz.dist_compare(ax[1], {r["label"]: r["summ"].query("category=='vehicle_moving'")["median_moving_speed_mps"] * 3.6 for r in R},
                     "Vehicle speed while moving (per ID, median)", "km/h", rng=(0, 60))
    viz.save(fig, fig_dir / "fig03_speeds.png")

    # 4. trajectories
    fig, ax = plt.subplots(1, len(R), figsize=(7 * len(R), 7))
    for a_, r in zip(np.atleast_1d(ax), R):
        viz.trajectories(a_, r["bg"], r["cfg"].zones, r["df"], f"{r['label']} trajectories")
    viz.save(fig, fig_dir / "fig04_trajectories.png")

    # 4a-c. clearer trajectory maps
    fig, ax = plt.subplots(1, len(R), figsize=(7 * len(R), 7))
    for a_, r in zip(np.atleast_1d(ax), R):
        viz.traj_by_heading(a_, r["bg"], r["cfg"].zones, r["df"], f"{r['label']} pedestrian paths by direction", r["info"]["px_per_m"])
    viz.save(fig, fig_dir / "fig04a_trajectories_pedestrians_direction.png")
    fig, ax = plt.subplots(1, len(R), figsize=(7.6 * len(R), 7))
    for a_, r in zip(np.atleast_1d(ax), R):
        viz.traj_by_speed(a_, r["bg"], r["cfg"].zones, r["df"], f"{r['label']} vehicle paths by speed", r["info"]["px_per_m"])
    viz.save(fig, fig_dir / "fig04b_trajectories_vehicles_speed.png")
    fig, ax = plt.subplots(2, len(R), figsize=(7 * len(R), 14))
    for j, r in enumerate(R):
        viz.flow_lines(ax[0, j], r["bg"], r["cfg"].zones, r["df"], f"{r['label']} main pedestrian flows (corner → corner)", "pedestrian", r["info"]["px_per_m"])
        viz.flow_lines(ax[1, j], r["bg"], r["cfg"].zones, r["df"], f"{r['label']} main vehicle flows (arm → arm)", "vehicle", r["info"]["px_per_m"])
    fig.tight_layout()
    viz.save(fig, fig_dir / "fig04c_main_flows.png")

    # 5-6. occupancy heatmaps
    clips = [(r["label"], r["bg"], r["cfg"].zones, r["df"]) for r in R]
    viz.pair_heatmaps(clips, lambda d: (d.query("category=='pedestrian'")["sx"], d.query("category=='pedestrian'")["sy"]),
                      "Pedestrian occupancy heatmap", fig_dir / "fig05_heatmap_pedestrians.png", **hk)
    viz.pair_heatmaps(clips, lambda d: (d.query("category=='vehicle_moving'")["sx"], d.query("category=='vehicle_moving'")["sy"]),
                      "Moving-vehicle occupancy heatmap", fig_dir / "fig06_heatmap_vehicles.png", cmap="viridis", **hk)

    # 7. outside crosswalks
    fig, ax = plt.subplots(1, len(R) + 1, figsize=(6.5 * len(R) + 4, 6))
    for a_, r in zip(ax[:-1], R):
        viz.heatmap(a_, r["bg"], r["cfg"].zones, r["outside"]["sx"], r["outside"]["sy"],
                    f"{r['label']}: pedestrians on road outside crosswalks", cmap="hot", **hk)
    viz.bar_compare(ax[-1], L, [r["m"]["crossing"]["pct_outside_crosswalk"] or 0 for r in R],
                    "% of crossing pedestrians\nwho walked outside crosswalks", "%")
    viz.save(fig, fig_dir / "fig07_outside_crosswalk.png")

    # 8. crosswalk usage
    viz.crosswalk_usage_fig([(r["label"], r["bg"], r["cfg"].zones, r["usage"]) for r in R], fig_dir / "fig08_crosswalk_usage.png")

    # 9. waiting
    fig, ax = plt.subplots(1, len(R) + 1, figsize=(6.5 * len(R) + 4, 6))
    for a_, r in zip(ax[:-1], R):
        viz.heatmap(a_, r["bg"], r["cfg"].zones, r["still"]["sx"], r["still"]["sy"],
                    f"{r['label']}: where pedestrians stand still", cmap="magma", **hk)
        e = r["episodes"]
        if len(e):
            e = e[e["then_crossed"]]
            a_.scatter(e["x"], e["y"], s=10, facecolors="none", edgecolors="cyan", lw=0.8, label="wait before crossing")
            a_.legend(loc="lower left", fontsize=7)
    data = [r["episodes"].query("then_crossed")["wait_s"].to_numpy() if len(r["episodes"]) else np.array([]) for r in R]
    ax[-1].boxplot(data, tick_labels=[f"{l}\n(n={len(d)})" for l, d in zip(L, data)], showfliers=True)
    ax[-1].set_title("Curb wait time before crossing", fontsize=10); ax[-1].set_ylabel("seconds")
    viz.save(fig, fig_dir / "fig09_waiting.png")

    # 10. OD
    fig, ax = plt.subplots(1, len(R), figsize=(5 * len(R), 4))
    for a_, r in zip(np.atleast_1d(ax), R):
        od = r["od"].reindex(index=list("NSEW"), columns=list("NSEW"), fill_value=0) if len(r["od"]) else pd.DataFrame(0, index=list("NSEW"), columns=list("NSEW"))
        a_.imshow(od.to_numpy(), cmap="Blues")
        for i in range(4):
            for j in range(4):
                a_.text(j, i, int(od.iat[i, j]), ha="center", va="center", fontsize=9)
        a_.set_xticks(range(4), od.columns); a_.set_yticks(range(4), od.index)
        a_.set_xlabel("exit arm"); a_.set_ylabel("entry arm"); a_.set_title(f"{r['label']} vehicle movements", fontsize=10)
    viz.save(fig, fig_dir / "fig10_vehicle_od.png")


def summary_table(R):
    rows = {}
    for r in R:
        m = r["m"]
        rows[r["label"]] = {
            "duration (min)": m["counts"]["duration_min"],
            "scale (px/m)": round(r["info"]["px_per_m"], 2),
            "broken tracks joined (ped / veh)": f"{r['info']['stitching'].get('merges_by_class', {}).get('pedestrian', 0)} / {r['info']['stitching'].get('merges_by_class', {}).get('vehicle', 0)}",
            "fixed objects removed (% of ped detections)": r["info"]["static_filter"]["ped_rows_removed_pct"],
            "pedestrians (unique IDs)": m["counts"]["n_pedestrian"],
            "pedestrians / min": m["counts"]["pedestrian_per_min"],
            "fast movers (likely cyclists)": m["counts"]["n_fast_mover"],
            "moving vehicles (unique IDs)": m["counts"]["n_vehicle_moving"],
            "moving vehicles / min": m["counts"]["vehicle_moving_per_min"],
            "parked/stopped vehicles": m["counts"]["n_vehicle_stationary"],
            "avg pedestrians in view": m["density"]["ped_total_mean"],
            "ped density sidewalks (/100 m2)": m["density"]["ped_sidewalk"]["density_per_100m2"],
            "ped density crosswalks (/100 m2)": m["density"]["ped_crosswalk"]["density_per_100m2"],
            "vehicle density road (/100 m2)": m["density"]["veh_road"]["density_per_100m2"],
            "median walking speed (m/s)": m["speeds"]["ped_walking_speed_mps"]["median"],
            "median vehicle speed (km/h)": m["speeds"]["veh_median_speed_kmh"],
            "crossing pedestrians": m["crossing"]["n_crossing_tracks"],
            "% crossing outside crosswalk": m["crossing"]["pct_outside_crosswalk"],
            "curb waits before crossing (n)": m["waiting"]["waits_then_crossed"]["n"],
            "median wait (s)": m["waiting"]["waits_then_crossed"]["median_s"],
            "p75 wait (s)": m["waiting"]["waits_then_crossed"]["p75_s"],
        }
        for k, v in m["crosswalk_usage"].items():
            rows[r["label"]][f"crosswalk {k}: peds / % cells unused"] = f"{v['n_tracks']} / {v['pct_cells_unused']}%"
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["clip2019", "clip2025"])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    a = ap.parse_args()
    prm = load_params()
    print("Writing results to", a.results)
    bg = {}
    scales, shared = resolve_scales(a.clips, a.data_root, prm)
    a.results.mkdir(parents=True, exist_ok=True)
    if shared:
        (a.results / "scale.json").write_text(json.dumps(shared, indent=2))
    R = [analyse_clip(c, a.data_root, prm, a.results, bg, scales[c]) for c in a.clips]
    figures(R, prm, a.results / "figures")
    t = summary_table(R)
    t.to_csv(a.results / "summary.csv")
    (a.results / "summary.md").write_text("# 2019 vs 2025 summary\n\n" + t.to_markdown() + "\n")
    print(t.to_string())


if __name__ == "__main__":
    main()
