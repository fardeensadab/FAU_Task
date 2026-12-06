"""Step 3, the predictive twin: forecast the intersection's state and every road user's next seconds.

    python scripts/run_forecast.py --data-root /content/drive/MyDrive/FAU_Task_data --clip full2025

Needs results/intelligence/<clip>/ from scripts/run_intelligence.py and tracks/<clip>_tracks.csv. CPU only, a few
minutes. Writes <data-root>/results/forecast/<clip>/:
  state_metrics.csv            error of every forecaster, target and horizon (main split and the 3 period folds)
  state_skill.csv              the same per group, with skill against persistence (1 - MAE / MAE of persistence)
  state_forecasts.csv          forecasts for every second, each made by a model that never saw that period
  blend_weights.csv            how much the twin forecast leans on the current value, per target and horizon
  ghost_metrics.csv            position error 1-5 s ahead: constant velocity vs signal-aware
  ghost_params.json, ghost_calibration.csv    signal-aware settings, fitted on minutes 0-20 only
  summary.md, summary.json, figures/fig_f01..fig_f04*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import DEFAULT_DATA_ROOT, REPO, tracks_csv
from traffic import forecast as F
from traffic import intelligence as I
from traffic.config import load_clip, load_params, params_for
from traffic.preprocess import load_tracks, prepare

METHOD_COL = {"persistence": "#9a9a9a", "cycle profile": "#e0b43a", "twin forecast": "#3b6fc4",
              "gradient boosting": "#9467bd", "constant velocity": "#9a9a9a", "signal-aware": "#3b6fc4"}
GROUP_TITLE = {"queue": "Vehicles waiting at a stop line (per approach)", "arrivals": "Vehicles arriving (per approach)",
               "waiting": "People waiting at a corner", "crossings": "Crossings starting (all crosswalks)"}


def log(m):
    print(m, flush=True)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--horizons", nargs="+", type=int, default=[10, 30, 60])
    ap.add_argument("--test-start", type=float, default=1200, help="main split: train before, test after (s)")
    ap.add_argument("--plate", type=Path, default=None, help="empty-street image for the ghost example figure")
    a = ap.parse_args()
    c = load_clip(REPO / "configs" / f"{a.clip}.yaml")
    prm = params_for(c.raw, load_params())
    periods = c.raw.get("periods") or {}
    src = a.data_root / "results" / "intelligence" / a.clip
    out = a.data_root / "results" / "forecast" / a.clip
    (out / "figures").mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(src / "state_per_second.csv")
    sig = json.loads((src / "signal.json").read_text())
    T = len(st)

    # ---------------------------------------------------------------- state forecasts
    res, pred, w = F.evaluate_split(st, sig, a.horizons, [[0, a.test_start]], [[a.test_start, T]],
                                    f"train 0-{a.test_start / 60:.0f} min, test {a.test_start / 60:.0f}-{T / 60:.0f} min")
    folds = [(k, [[p0, p1] for kk, (p0, p1) in periods.items() if kk != k], [[q0, q1]]) for k, (q0, q1) in periods.items()]
    cv_res, cv_pred = [], []
    for name, trw, tew in folds:
        r, p, _ = F.evaluate_split(st, sig, a.horizons, trw, tew, f"test on {name}, train on the others")
        cv_res.append(r); cv_pred.append(p)
    allres = pd.concat([res] + cv_res, ignore_index=True)
    allres.round(4).to_csv(out / "state_metrics.csv", index=False)
    skill = F.skill_table(allres)
    skill.round(4).to_csv(out / "state_skill.csv", index=False)
    w.to_csv(out / "blend_weights.csv", index=False)
    if cv_pred:
        pd.concat(cv_pred, ignore_index=True).to_csv(out / "state_forecasts.csv", index=False)
    log("state forecasts done")

    # ---------------------------------------------------------------- ghost futures
    raw, meta = load_tracks(tracks_csv(a.data_root, a.clip))
    df, _, info = prepare(raw, meta, c.zones, prm, c.scale_px_per_m)
    gres, gparams, gcal, gst = F.ghost_eval(df, info["px_per_m"], sig, c.zones, horizons=(1, 2, 3, 4, 5),
                                           periods=periods, test_start_s=a.test_start)
    gres.to_csv(out / "ghost_metrics.csv", index=False)
    gcal.round(4).to_csv(out / "ghost_calibration.csv", index=False)
    (out / "ghost_params.json").write_text(json.dumps(gparams, indent=2))
    log(f"ghost futures done, signal-aware settings {gparams}")

    summary = write_summary(out, skill, gres, gparams, w, a)
    figures(out / "figures", st, sig, skill, cv_pred, gres, df, info, gst, gparams, c, a)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"done -> {out}")


def write_summary(out, skill, gres, gparams, w, a):
    main = skill[skill["split"].str.startswith("train")]
    cv = skill[skill["split"].str.startswith("test on")].groupby(["group", "horizon_s"]).mean(numeric_only=True).reset_index()
    L = ["# Predictive twin: forecasts", "",
         "## The intersection's state, 10 to 60 s ahead",
         "Error is the mean absolute error; skill is 1 - error / error of persistence (\"same as now\"), so 0.30 means "
         "30% less error than assuming nothing changes. The twin forecast = the signal-cycle profile scaled by how busy "
         "the last 5 minutes were, blended with the current value.", "",
         f"Main split ({main['split'].iloc[0]}):", "",
         "| what | horizon | persistence | cycle profile | twin forecast | gradient boosting | twin skill |",
         "|---|---|---|---|---|---|---|"]
    for _, r in main.iterrows():
        L.append(f"| {r['group']} | {r['horizon_s']} s | {r['persistence']:.2f} | {r['cycle profile']:.2f} | "
                 f"{r['twin forecast']:.2f} | {r['gradient boosting']:.2f} | {r['skill_twin forecast']:.2f} |")
    L += ["", "Average skill over the three lighting periods (each one predicted by a model trained on the other two):", "",
          "| what | horizon | cycle profile | twin forecast | gradient boosting |", "|---|---|---|---|---|"]
    for _, r in cv.iterrows():
        L.append(f"| {r['group']} | {r['horizon_s']} s | {r['skill_cycle profile']:.2f} | {r['skill_twin forecast']:.2f} | "
                 f"{r['skill_gradient boosting']:.2f} |")
    t = gres[gres["split"].str.startswith("test")]
    piv = t.pivot_table(index=["group", "horizon_s"], columns="method", values="mean_error_m")
    L += ["", "## Ghost futures: every road user's position 1 to 5 s ahead (test minutes only)",
          f"Signal-aware settings fitted on minutes 0-{a.test_start / 60:.0f}: reaction {gparams['react_s']} s, "
          f"start-up acceleration {gparams['accel']} m/s^2 (effective: many queued vehicles turn and wait for people "
          f"crossing), {gparams['headway_s']} s per car in the queue, a vehicle still standing "
          f"{gparams['launch_window_s']} s into its green is treated as blocked.", "",
          "| who | horizon | constant velocity (m) | signal-aware (m) |", "|---|---|---|---|"]
    for (g, h), r in piv.iterrows():
        sa = r.get("signal-aware", np.nan)
        L.append(f"| {g} | {h} s | {r['constant velocity']:.2f} | {'' if pd.isna(sa) else f'{sa:.2f}'} |")
    (out / "summary.md").write_text("\n".join(L))
    near = piv.loc["vehicles approaching a stop line"]
    return {"state_main": main.round(4).to_dict(orient="records"), "state_cv_mean": cv.round(4).to_dict(orient="records"),
            "ghost_params": gparams,
            "ghost_gain_vehicles_at_stop_line_pct": {int(h): round(100 * (1 - r["signal-aware"] / r["constant velocity"]), 1)
                                                     for h, r in near.iterrows()}}


def shade(ax, sig, t0, t1):
    ts = np.arange(t0, t1, 0.5)
    ph, _, _ = I.phase_at(ts, sig)
    col = {"NS": "#3b6fc4", "EW": "#d9822b", "change": "#cccccc"}
    s = 0
    for i in range(1, len(ts) + 1):
        if i == len(ts) or ph[i] != ph[s]:
            ax.axvspan(ts[s], ts[min(i, len(ts) - 1)], color=col[ph[s]], alpha=0.12, lw=0)
            s = i


def figures(fd, st, sig, skill, cv_pred, gres, df, info, gst, gparams, c, a):
    # f01: error by horizon per group (main split)
    main = skill[skill["split"].str.startswith("train")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for a_, g in zip(ax, ["queue", "arrivals", "waiting", "crossings"]):
        d = main[main["group"] == g]
        for m in ["persistence", "cycle profile", "gradient boosting", "twin forecast"]:
            a_.plot(d["horizon_s"], d[m], marker="o", color=METHOD_COL[m], lw=2.4 if m == "twin forecast" else 1.4, label=m)
        a_.set_title(GROUP_TITLE[g], fontsize=9.5); a_.set_xlabel("seconds ahead"); a_.set_xticks(d["horizon_s"])
    ax[0].set_ylabel("mean absolute error"); ax[0].legend(fontsize=8)
    fig.suptitle(f"Forecast error on the test minutes ({main['split'].iloc[0]}); lower is better", fontsize=11)
    save(fig, fd / "fig_f01_state_forecast_error.png")

    # f02: a forecast playing out, 30 s ahead, out-of-period predictions
    if cv_pred:
        p = pd.concat(cv_pred, ignore_index=True)
        t0 = int(a.test_start) + 120
        t1 = t0 + 300
        fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
        for a_, tgt, ttl in [(ax[0], "queue_S", "Vehicles waiting at the south stop line, forecast 30 s earlier"),
                             (ax[1], "crossings", "Crossings starting in the next 30 s")]:
            d = p[(p["target"] == tgt) & (p["horizon_s"] == 30)].sort_values("t")
            d = d[(d["t"] >= t0) & (d["t"] < t1)]
            shade(a_, sig, t0, t1)
            x = d["t"] + (30 if tgt.startswith("queue") else 0)
            a_.plot(x, d["actual"], color="#222", lw=1.6, label="what happened")
            a_.plot(x, d["persistence"], color=METHOD_COL["persistence"], lw=1, label="persistence")
            a_.plot(x, d["twin forecast"], color=METHOD_COL["twin forecast"], lw=2, label="twin forecast")
            a_.set_title(ttl, fontsize=10); a_.legend(fontsize=8, loc="upper right")
        ax[1].set_xlabel("time in video (s); shading = signal (blue north-south, orange east-west)")
        save(fig, fd / "fig_f02_forecast_example.png")

    # f03: ghost futures accuracy
    t = gres[gres["split"].str.startswith("test")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for a_, g in zip(ax, ["vehicles approaching a stop line", "all moving vehicles", "pedestrians"]):
        d = t[t["group"] == g]
        for m in ["constant velocity", "signal-aware"]:
            dm = d[d["method"] == m]
            if len(dm):
                a_.plot(dm["horizon_s"], dm["mean_error_m"], marker="o", color=METHOD_COL[m], lw=2.2 if m == "signal-aware" else 1.4, label=m)
        a_.set_title(g, fontsize=10); a_.set_xlabel("seconds ahead"); a_.legend(fontsize=8)
    ax[0].set_ylabel("mean position error (m)")
    fig.suptitle("Ghost futures on the test minutes: where each road user will be", fontsize=11)
    save(fig, fd / "fig_f03_ghost_accuracy.png")

    # f04: one moment, drawn on the empty street
    plate = None
    if a.plate and Path(a.plate).exists():
        plate = plt.imread(str(a.plate))
    else:                                    # an empty-street image from the daylight part of the video
        import cv2
        video = a.data_root / c.video
        if video.exists():
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            t1 = (c.raw.get("periods") or {}).get("day", [0, 600])[1]
            frames = []
            for t in np.linspace(5, t1 - 5, 60):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, f = cap.read()
                if ok:
                    frames.append(f)
            cap.release()
            if frames:
                plate = cv2.cvtColor(np.median(np.stack(frames), axis=0).astype(np.uint8), cv2.COLOR_BGR2RGB)
    if plate is not None:
        ppm = info["px_per_m"]
        geo_m = F.geometry_m(c.zones, ppm)
        h = 5
        # an illustrative daylight moment (matches the empty-street image): the most vehicles on approaches that
        # are about to stop at a red or to move off at a green
        day_end = (c.raw.get("periods") or {}).get("day", [0, 600])[1]
        cand = gst[(gst["category"] == "vehicle_moving") & (gst["t"] < day_end - h)].reset_index(drop=True)
        app, dist, vin = F.approach_of(cand, geo_m)
        on = app != None                                                    # noqa: E711
        phase = np.array([I.PHASE_OF.get(x, "") if x else "" for x in app])
        wait = np.full(len(cand), np.nan)
        wait[on] = F.green_wait(cand["t"].to_numpy()[on], phase[on], sig)
        busy = on & (((wait > 0.5) & (wait < h - 1)) | ((vin > 1.5) & (wait > h)))
        score = pd.Series(busy.astype(int)).groupby(cand["t"]).sum()
        tt = float(score.idxmax()) if len(score) else float(gst["t"].iloc[0])
        now = gst[(gst["t"] == tt)].reset_index(drop=True)
        pr = F.ghost_predict(now, h, sig, geo_m, gparams)
        tr = F.truth_at(df, ppm, now, h)
        fig, a_ = plt.subplots(figsize=(7.5, 7.5))
        a_.imshow(plate, extent=[0, 832 / ppm, 832 / ppm, 0])
        for i in range(len(now)):
            cat = now["category"].iloc[i]
            col = "#4f86e8" if cat == "vehicle_moving" else "#e0301e"
            if cat != "vehicle_moving":
                a_.plot(now["x"].iloc[i], now["y"].iloc[i], "o", color=col, ms=4, mec="white", alpha=0.7)
                continue
            a_.plot(now["x"].iloc[i], now["y"].iloc[i], "o", color=col, ms=8, mec="white")
            for key, mk, cc in [("constant velocity", "x", "#bbbbbb"), ("signal-aware", "D", "#ffd21f")]:
                if key == "signal-aware" and cat != "vehicle_moving":
                    continue
                a_.plot([now["x"].iloc[i], pr[key][i, 0]], [now["y"].iloc[i], pr[key][i, 1]], color=cc, lw=1)
                a_.plot(pr[key][i, 0], pr[key][i, 1], mk, color=cc, ms=7)
            if not np.isnan(tr[i, 0]):
                a_.plot(tr[i, 0], tr[i, 1], "s", mfc="none", mec="#3aff7a", ms=9, mew=1.6)
        a_.set_xlim(0, 832 / ppm); a_.set_ylim(832 / ppm, 0); a_.axis("off")
        ph = {"NS": "north-south green", "EW": "east-west green", "change": "change"}[str(I.phase_at(tt, sig)[0])]
        a_.set_title(f"Vehicles at t = {tt:.0f} s ({ph}) and {h} s later. Blue dot: now. Grey x: constant velocity.\n"
                     "Yellow diamond: signal-aware. Green square: where it really was. Red dots: pedestrians", fontsize=9)
        save(fig, fd / "fig_f04_ghost_example.png")


if __name__ == "__main__":
    main()
