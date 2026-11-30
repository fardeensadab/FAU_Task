"""Item 7: near-miss detection and accident anticipation.

    python scripts/run_accident.py --data-root /content/drive/MyDrive/FAU_Task_data

Needs tracks/<clip>_tracks.csv for every clip in configs/accident.yaml (run scripts/run_tracking.py first).
Writes everything to <data-root>/accident/:
  events.csv                 every near-miss (TTC / PET), with IDs, type, severity, location
  events_summary.csv/.md     counts per clip, type and minute
  segment.json, segment_scores.csv   the most conflict-prone 5 minutes and how it was chosen
  anticipation_results.csv/.md       recall, precision, lead time, false alarms/min for each predictor
  pr_curves.csv, test_samples.csv.gz
  figures/acc01..acc05*.png
  videos/prediction_<clip>_<start>-<end>s.mp4   predicted paths and contact points, real near-misses marked
  videos/near_miss_review.mp4 + review_sheet.csv    clips of the near-misses for manual checking
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _common import DEFAULT_DATA_ROOT, REPO, resolve_scales, tracks_csv
from traffic import conflicts as C
from traffic import viz
from traffic.config import load_clip, load_params
from traffic.preprocess import load_tracks, prepare

TYPE_STYLE = {"pedestrian-vehicle": ("#e0301e", "o"), "cyclist-vehicle": ("#2ca02c", "^"),
              "vehicle-vehicle following": ("#1f77b4", "s"), "vehicle-vehicle crossing/turning": ("#9467bd", "D")}
MODELS = [("score_cv", "constant velocity (line fit)"), ("score_kf", "Kalman filter"), ("score_ml", "learned (gradient boosting)")]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scale_for(clips, data_root, prm):
    sj = Path(data_root) / "results" / "scale.json"
    if sj.exists():
        s = json.loads(sj.read_text())
        log(f"scale from main analysis: {s['px_per_m']:.2f} px/m")
        return {c: s["px_per_m"] for c in clips}
    scales, _ = resolve_scales(clips, data_root, prm)
    return scales


def train_ml(samples, w_clip, w0, w1, H, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    buf = 2 * H
    test = (samples["clip"] == w_clip) & (samples["time_s"] >= w0 - H) & (samples["time_s"] <= w1)
    excl = (samples["clip"] == w_clip) & (samples["time_s"] >= w0 - buf) & (samples["time_s"] <= w1 + buf)
    tr = samples[~excl]
    info = {"train_samples": int(len(tr)), "train_positives": int(tr["y"].sum()),
            "test_samples": int(test.sum()), "test_positives": int(samples.loc[test, "y"].sum())}
    if tr["y"].sum() < 5:
        log("too few positive training samples for the learned model; skipping it")
        return np.full(len(samples), np.nan), info, None
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                       l2_regularization=1.0, class_weight="balanced", random_state=seed)
    m.fit(tr[C.FEATURES].to_numpy(float), tr["y"].to_numpy())
    p = m.predict_proba(samples[C.FEATURES].to_numpy(float))[:, 1]
    return p, info, m


def cv_predict(samples, H, n_folds=5, block_s=60, seed=0):
    """Time-blocked cross-validation for the learned model on all footage: 60 s blocks are split into folds; each fold
    is predicted by a model trained on the other folds, leaving a 2*horizon gap around the test blocks (no leakage)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    blk = (samples["time_s"] // block_s).astype(int)
    keys = samples["clip"].astype(str) + ":" + blk.astype(str)
    uniq = keys.drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.permutation(np.arange(len(uniq)) % n_folds)))
    fold = keys.map(fold_of).to_numpy()
    pred = np.full(len(samples), np.nan)
    for k in range(n_folds):
        test = fold == k
        if not test.any():
            continue
        near = np.zeros(len(samples), bool)
        for clip, g in samples[test].groupby("clip"):
            for b in np.unique((g["time_s"] // block_s).astype(int)):
                lo, hi = b * block_s - 2 * H, (b + 1) * block_s + 2 * H
                near |= ((samples["clip"] == clip) & samples["time_s"].between(lo, hi)).to_numpy()
        tr = ~test & ~near
        if samples.loc[tr, "y"].sum() < 5:
            continue
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, class_weight="balanced", random_state=seed)
        m.fit(samples.loc[tr, C.FEATURES].to_numpy(float), samples.loc[tr, "y"].to_numpy())
        pred[test] = m.predict_proba(samples.loc[test, C.FEATURES].to_numpy(float))[:, 1]
    return pred


def sample_auc(s, score):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if s["y"].nunique() < 2 or s[score].isna().all():
        return np.nan, np.nan
    return round(roc_auc_score(s["y"], s[score]), 3), round(average_precision_score(s["y"], s[score]), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clips", nargs="+", default=None, help="default: clips in configs/accident.yaml")
    ap.add_argument("--skip-videos", action="store_true")
    a = ap.parse_args()
    prm = load_params()
    cfg = yaml.safe_load(open(REPO / "configs" / "accident.yaml"))
    clips = a.clips or cfg["clips"]
    out = a.data_root / "accident"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    H, step = cfg["anticipation"]["horizon_s"], cfg["anticipation"]["step_s"]
    scales = scale_for(clips, a.data_root, prm)

    # ---------------------------------------------------------------- 1. near-misses + causal states per clip
    objs, infos, cfgs, dfs, evs, samples, durations = {}, {}, {}, {}, [], [], {}
    for clip in clips:
        t0 = time.time()
        c = load_clip(REPO / "configs" / f"{clip}.yaml")
        raw, meta = load_tracks(tracks_csv(a.data_root, clip))
        df, _, info = prepare(raw, meta, c.zones, prm, scales[clip])
        obj = C.object_table(df, c.zones, info, cfg)
        obj = C.kalman_states(obj, cfg["anticipation"]["kalman"])
        obj = C.cv_states(obj, info["fps_eff"], cfg["anticipation"]["history_s"], cfg["anticipation"]["min_history_pts"])
        ev = C.build_events(obj, C.ttc_conflicts(obj, cfg), C.pet_conflicts(obj, cfg), cfg, clip, info["fps"])
        smp = C.anticipation_samples(obj, cfg, info, clip)
        objs[clip], infos[clip], cfgs[clip], dfs[clip] = obj, info, c, df
        evs.append(ev); samples.append(smp)
        durations[clip] = info["duration_s"]
        log(f"{clip}: {len(ev)} near-misses, {len(smp)} pair samples ({time.time() - t0:.0f}s)")
    events = pd.concat([e for e in evs if len(e)], ignore_index=True) if any(len(e) for e in evs) else pd.DataFrame()
    samples = C.label_samples(pd.concat(samples, ignore_index=True), events, H)
    events.to_csv(out / "events.csv", index=False)

    # ---------------------------------------------------------------- 2. segment
    seg, seg_table = C.select_segment(events, durations, cfg["segment"]["length_s"], cfg["segment"]["step_s"],
                                      cfg["segment"]["ped_vehicle_weight"])
    seg_table.to_csv(out / "segment_scores.csv", index=False)
    w_clip, w0, w1 = seg["clip"], float(seg["start_s"]), float(seg["end_s"])
    (out / "segment.json").write_text(json.dumps(seg, indent=2, default=float))
    log(f"most conflict-prone 5 minutes: {w_clip} {w0:.0f}-{w1:.0f}s ({seg['n_ped_cyc_vehicle']} ped/cyclist-vehicle, "
        f"{seg['n_vehicle_vehicle']} vehicle-vehicle)")

    # ---------------------------------------------------------------- 3. learned model + evaluation
    samples["score_ml"], ml_info, model = train_ml(samples, w_clip, w0, w1, H)
    samples["score_ml_cv"] = cv_predict(samples, H)
    thr_phys = 1 + (H - cfg["anticipation"]["warn_ttc_s"]) / H
    thresholds = {"score_cv": thr_phys, "score_kf": thr_phys, "score_ml": cfg["anticipation"]["ml_threshold"]}
    ml = cfg["anticipation"]["min_lead_s"]
    test = samples[(samples["clip"] == w_clip)]
    rows, curves, lead_ev = [], [], {}
    for score, name in MODELS:
        if samples[score].isna().all():
            continue
        r = C.evaluate(test, events[events["clip"] == w_clip], score, thresholds[score], H, ml, w0, w1, step)
        lead_ev[name] = r.pop("_events")
        tt = test[(test["time_s"] >= w0 - H) & (test["time_s"] <= w1)]
        auc, apr = sample_auc(tt, score)
        rows.append({"evaluated_on": f"test segment {w_clip} {w0:.0f}-{w1:.0f}s", "model": name, **r,
                     "sample_ROC_AUC": auc, "sample_avg_precision": apr})
        pc = C.pr_curve(test, events[events["clip"] == w_clip], score, H, ml, w0, w1, step)
        pc["model"] = name
        curves.append(pc)
    # all daylight footage (more events, steadier numbers): physics models need no training; the learned model is
    # scored with time-blocked cross-validation so it is never tested on footage it was trained on
    thresholds["score_ml_cv"] = thresholds["score_ml"]
    for score, name in MODELS[:2] + [("score_ml_cv", "learned (gradient boosting, 5-fold time-blocked CV)")]:
        if samples[score].isna().all():
            continue
        agg = {"events": 0, "anticipated": 0, "alarm_episodes": 0, "true_alarms": 0, "leads": [], "minutes": 0}
        for clip in clips:
            r = C.evaluate(samples[samples["clip"] == clip], events[events["clip"] == clip] if len(events) else events,
                           score, thresholds[score], H, ml, 0, durations[clip], step)
            e = r.pop("_events")
            for k in ("events", "anticipated", "alarm_episodes", "true_alarms"):
                agg[k] += r[k]
            agg["leads"] += list(e["lead_s"].dropna())
            agg["minutes"] += durations[clip] / 60
        rows.append({"evaluated_on": "all daylight footage", "model": name, "score": score,
                     "threshold": round(thresholds[score], 3), "events": agg["events"], "anticipated": agg["anticipated"],
                     "recall": round(agg["anticipated"] / agg["events"], 3) if agg["events"] else np.nan,
                     "alarm_episodes": agg["alarm_episodes"], "true_alarms": agg["true_alarms"],
                     "precision": round(agg["true_alarms"] / agg["alarm_episodes"], 3) if agg["alarm_episodes"] else np.nan,
                     "false_alarms_per_min": round((agg["alarm_episodes"] - agg["true_alarms"]) / agg["minutes"], 2),
                     "median_lead_s": round(float(np.median(agg["leads"])), 2) if agg["leads"] else np.nan,
                     "mean_lead_s": round(float(np.mean(agg["leads"])), 2) if agg["leads"] else np.nan,
                     **dict(zip(["sample_ROC_AUC", "sample_avg_precision"],
                                sample_auc(samples.dropna(subset=[score]), score)))})
    res = pd.DataFrame(rows)
    res.to_csv(out / "anticipation_results.csv", index=False)
    curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    curves.to_csv(out / "pr_curves.csv", index=False)
    test.to_csv(out / "test_samples.csv.gz", index=False)
    (out / "ml_training.json").write_text(json.dumps(ml_info, indent=2))

    # ---------------------------------------------------------------- 4. summaries
    summ = []
    for clip in clips:
        e = events[events["clip"] == clip] if len(events) else events
        mins = durations[clip] / 60
        row = {"clip": clip, "minutes": round(mins, 1), "near_misses": len(e),
               "per_minute": round(len(e) / mins, 2), "serious": int((e["severity"] == "serious").sum()) if len(e) else 0}
        for st in TYPE_STYLE:
            row[st] = int((e["subtype"] == st).sum()) if len(e) else 0
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "events_summary.csv", index=False)
    md = ["# Near-misses and anticipation", "", "## Near-misses per clip", "", summ.to_markdown(index=False), "",
          f"## Most conflict-prone 5 minutes: {w_clip} {w0:.0f}-{w1:.0f} s", "",
          "## Anticipation (warn when predicted TTC <= "
          f"{cfg['anticipation']['warn_ttc_s']} s for physics models, probability >= {cfg['anticipation']['ml_threshold']} "
          "for the learned model)", "", res.drop(columns=["score"]).to_markdown(index=False), "",
          f"Learned model training: {ml_info}"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(summ.to_string(index=False))
    print(res.drop(columns=["score", "threshold"]).to_string(index=False))

    # ---------------------------------------------------------------- 5. figures
    fig_dir = out / "figures"
    bgs = {clip: viz.background_plate(a.data_root / cfgs[clip].video) if (a.data_root / cfgs[clip].video).exists()
           else np.full((832, 832, 3), 128, np.uint8) for clip in clips}
    fig, ax = plt.subplots(1, len(clips), figsize=(7 * len(clips), 7))
    for a_, clip in zip(np.atleast_1d(ax), clips):
        a_.imshow(viz._faded(bgs[clip], 0.5))
        e = events[events["clip"] == clip] if len(events) else events
        ppm = infos[clip]["px_per_m"]
        for st, (col, mk) in TYPE_STYLE.items():
            sub = e[e["subtype"] == st] if len(e) else e
            if len(sub):
                ser = sub["severity"] == "serious"
                a_.scatter(sub.loc[ser, "x"] * ppm, sub.loc[ser, "y"] * ppm, c=col, marker=mk, s=90, edgecolors="k",
                           label=f"{st} (serious)")
                a_.scatter(sub.loc[~ser, "x"] * ppm, sub.loc[~ser, "y"] * ppm, facecolors="none", edgecolors=col,
                           marker=mk, s=90, linewidths=2, label=f"{st}")
        viz._outline(a_, cfgs[clip].zones, road=False)
        a_.set_xlim(0, 832); a_.set_ylim(832, 0); a_.axis("off")
        a_.set_title(f"{cfgs[clip].label}: {len(e)} near-misses in {durations[clip] / 60:.1f} min", fontsize=10)
        a_.legend(loc="lower right", fontsize=6.5, framealpha=0.85)
    viz.save(fig, fig_dir / "acc01_near_miss_map.png")

    fig, ax = plt.subplots(len(clips), 1, figsize=(12, 2.6 * len(clips)), squeeze=False)
    for a_, clip in zip(ax[:, 0], clips):
        e = events[events["clip"] == clip] if len(events) else events
        for st, (col, mk) in TYPE_STYLE.items():
            sub = e[e["subtype"] == st] if len(e) else e
            a_.scatter(sub["time_s"] / 60 if len(sub) else [], np.full(len(sub), list(TYPE_STYLE).index(st)), c=col,
                       marker=mk, s=60, label=st)
        if clip == w_clip:
            a_.axvspan(w0 / 60, w1 / 60, color="gold", alpha=0.3, label="selected 5 minutes")
        a_.set_yticks(range(len(TYPE_STYLE)), [s.replace("vehicle-vehicle ", "veh-veh ") for s in TYPE_STYLE], fontsize=7)
        a_.set_xlim(0, durations[clip] / 60); a_.set_xlabel("minute"); a_.set_title(cfgs[clip].label, fontsize=10)
    ax[0, 0].legend(fontsize=7, loc="upper right", ncol=3)
    fig.tight_layout()
    viz.save(fig, fig_dir / "acc02_timeline_and_segment.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if len(events):
        for st, (col, _) in TYPE_STYLE.items():
            sub = events[events["subtype"] == st]
            ax[0].hist(sub["min_ttc_s"].dropna(), bins=np.arange(0, 1.6, 0.1), alpha=0.6, color=col, label=st)
            ax[1].hist(sub["pet_s"].dropna(), bins=np.arange(0, 1.6, 0.1), alpha=0.6, color=col, label=st)
    ax[0].set_title("Minimum time-to-collision (TTC)"); ax[0].set_xlabel("s")
    ax[1].set_title("Post-encroachment time (PET)"); ax[1].set_xlabel("s")
    ax[0].legend(fontsize=7)
    viz.save(fig, fig_dir / "acc03_ttc_pet.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for (score, name), col in zip(MODELS, ["#7f7f7f", "#1f77b4", "#d62728"]):
        pc = curves[curves["model"] == name] if len(curves) else curves
        if len(pc):
            ax[0].plot(pc["recall"], pc["precision"], marker=".", color=col, label=name)
        r = res[(res["model"] == name) & res["evaluated_on"].str.startswith("test")]
        if len(r):
            ax[0].scatter(r["recall"], r["precision"], s=120, color=col, edgecolors="k", zorder=5)
        if name in lead_ev:
            ax[1].hist(lead_ev[name]["lead_s"].dropna(), bins=np.arange(0, H + 0.25, 0.25), alpha=0.5, color=col, label=name)
    ax[0].set_xlabel("recall (share of near-misses warned in time)"); ax[0].set_ylabel("precision (share of warnings that were right)")
    ax[0].set_xlim(0, 1.02); ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=8)
    ax[0].set_title("Anticipation on the selected 5 minutes (big dot = default threshold)", fontsize=10)
    ax[1].set_title("Warning lead time before the near-miss", fontsize=10); ax[1].set_xlabel("seconds")
    ax[1].set_ylabel("near-misses"); ax[1].legend(fontsize=8)
    viz.save(fig, fig_dir / "acc04_anticipation.png")

    if model is not None:
        from sklearn.inspection import permutation_importance
        tt = test[(test["time_s"] >= w0 - H) & (test["time_s"] <= w1)]
        if tt["y"].nunique() == 2:
            pi = permutation_importance(model, tt[C.FEATURES].to_numpy(float), tt["y"].to_numpy(), n_repeats=5,
                                        random_state=0, scoring="average_precision")
            imp = pd.Series(pi.importances_mean, index=C.FEATURES).sort_values()
            fig, ax = plt.subplots(figsize=(6, 5))
            imp.plot.barh(ax=ax, color="#d62728")
            ax.set_title("Learned model: which features matter (permutation importance)", fontsize=10)
            viz.save(fig, fig_dir / "acc05_feature_importance.png")

    # ---------------------------------------------------------------- 6. videos
    if not a.skip_videos:
        from traffic.conflict_render import render_prediction_video, render_review_video
        if cfg["video"].get("model", "auto") == "auto":   # draw predictions with the better physics model
            tr = res[res["evaluated_on"].str.startswith("test")].set_index("model")["recall"]
            best = "cv" if tr.get(MODELS[0][1], 0) >= tr.get(MODELS[1][1], 0) else "kalman"
            cfg["video"]["model"] = best
            log(f"prediction video uses the {'constant-velocity' if best == 'cv' else 'Kalman'} model")
        fps = infos[w_clip]["fps"]
        vid = render_prediction_video(a.data_root / cfgs[w_clip].video, objs[w_clip], dfs[w_clip],
                                      events[events["clip"] == w_clip], cfg, infos[w_clip], int(w0 * fps), int(w1 * fps),
                                      out / "videos" / f"prediction_{w_clip}_{w0:.0f}-{w1:.0f}s.mp4",
                                      title=f"{cfgs[w_clip].label}")
        log(f"prediction video -> {vid}")
        if len(events):
            rv = render_review_video({c: a.data_root / cfgs[c].video for c in clips}, objs, events, infos, cfg,
                                     out / "videos" / "near_miss_review.mp4", out / "review_sheet.csv")
            log(f"review video -> {rv}")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
