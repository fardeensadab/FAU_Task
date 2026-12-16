/* Replay twin: replays the cleaned tracks on the empty intersection, as a 2D map or in 3D,
   in sync with the video. */
(function () {
  "use strict";
  const root = document.querySelector("[data-twin]");
  if (!root) return;

  // data folder; on the website it sits under the media base set in config.js
  const mediaBase = (window.SITE_CONFIG || {}).mediaBase;
  let base = root.dataset.base || "twin/";
  if (mediaBase && base.startsWith("assets/")) base = mediaBase + base.slice("assets/".length);
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const box3d = root.querySelector(".twin__3d");
  const label3d = root.querySelector(".twin__label3d");
  const bar3d = root.querySelector(".twin__3dbar");
  const video = root.querySelector("video");
  const screens = root.querySelector(".twin__screens");
  const videoFig = root.querySelector(".twin__video");
  const tip = root.querySelector(".twin__tip");
  const scrub = root.querySelector(".scrub");
  const ticks = root.querySelector(".twin__ticks");
  const ticksLabel = root.querySelector(".twin__ticks-label");
  const timeEl = root.querySelector("[data-time]");
  const nowEl = root.querySelector("[data-now]");
  const selCard = document.querySelector("[data-selected]");
  const eventsEl = document.querySelector("[data-events]");
  const eventsTitle = document.querySelector("[data-events-title]");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const css = getComputedStyle(document.documentElement);
  const C = {
    p: css.getPropertyValue("--ped").trim() || "#e0301e",
    f: css.getPropertyValue("--fast").trim() || "#2ca02c",
    v: css.getPropertyValue("--veh").trim() || "#4f86e8",
    s: css.getPropertyValue("--park").trim() || "#8a8f95",
    zone: css.getPropertyValue("--zone").trim() || "#e7c235",
  };
  const NAME = { p: "Pedestrian", f: "Fast mover", v: "Moving vehicle", s: "Parked vehicle" };

  const S = {
    meta: null, year: "2019", data: {}, t: 0, playing: false, rate: 1, mode: "2d",
    layers: { trails: true, zones: true, heat: false, video: true, ghosts: true }, blur: true, relief: true, models: true,
    fh: 30, lastSec: -1,
    sel: null, hover: null, activeEvent: null, follow: false,
  };

  /* ---------------------------------------------------------------- helpers */
  const fmt = (t) => { t = Math.max(0, t); const m = Math.floor(t / 60), s = Math.floor(t % 60); return m + ":" + String(s).padStart(2, "0"); };
  const kmh = (mps) => (mps * 3.6).toFixed(1) + " km/h";
  const yearMeta = () => S.meta.years[S.year];
  const D = () => S.data[S.year];
  const isCar = (tr) => tr.c === "v" || tr.c === "s";

  function pos(tr, t) {
    const f = t * S.meta.hz - tr.k, n = tr.x.length;
    if (f < 0 || f > n - 1) return null;
    const i = Math.min(Math.floor(f), Math.max(0, n - 2)), a = n === 1 ? 0 : f - i;
    const j = Math.min(i + 1, n - 1);
    return {
      x: (tr.x[i] + (tr.x[j] - tr.x[i]) * a) / 10,
      y: (tr.y[i] + (tr.y[j] - tr.y[i]) * a) / 10,
      s: (tr.s[i] + (tr.s[j] - tr.s[i]) * a) / 10,
      h: (a < 0.5 ? tr.h[i] : tr.h[j]) * Math.PI / 180,
    };
  }
  const img = (src) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });

  /* ---------------------------------------------------------------- loading */
  async function loadYear(year) {
    if (S.data[year]) return S.data[year];
    const ym = S.meta.years[year];
    const pf = Object.entries(ym.plates || {});
    const [json, plate, fc, ...pl] = await Promise.all([
      fetch(base + "tracks_" + year + ".json").then((r) => r.json()), img(base + "plate_" + year + ".jpg"),
      ym.forecast ? fetch(base + ym.forecast).then((r) => r.json()) : Promise.resolve(null),
      ...pf.map(([, f]) => img(base + f))]);
    const plates = {};
    pf.forEach(([k], i) => (plates[k] = pl[i]));
    S.data[year] = { tracks: json.tracks, duration: json.duration, plate, plates, forecast: fc,
                     heat: buildHeat(json.tracks, ym) };
    return S.data[year];
  }

  function buildHeat(tracks, ym) {
    const R = 2; // cells per meter
    const W = Math.ceil(ym.width_m * R), H = Math.ceil(ym.height_m * R);
    const grid = new Float32Array(W * H);
    for (const tr of tracks) {
      if (tr.c !== "p") continue;
      for (let i = 0; i < tr.x.length; i++) {
        const gx = Math.floor(tr.x[i] / 10 * R), gy = Math.floor(tr.y[i] / 10 * R);
        if (gx >= 0 && gy >= 0 && gx < W && gy < H) grid[gy * W + gx]++;
      }
    }
    // scale to the 90th percentile of visited cells, so a few busy waiting spots do not wash out the rest
    const visited = Array.from(grid).filter((v) => v > 0).sort((x, y) => x - y);
    const full = visited.length ? visited[Math.floor(visited.length * 0.9)] : 1;
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const o = off.getContext("2d"), im = o.createImageData(W, H);
    for (let i = 0; i < grid.length; i++) {
      const a = Math.min(1, grid[i] / full);
      if (a < 0.04) continue;
      im.data[i * 4] = 255; im.data[i * 4 + 1] = 92; im.data[i * 4 + 2] = 70;
      im.data[i * 4 + 3] = Math.round(230 * Math.pow(a, 0.6));
    }
    o.putImageData(im, 0, 0);
    off.cellsPerMeter = R;
    return off;
  }

  /* ---------------------------------------------------------------- frame: shared by both views */
  function draw() {
    const d = D(); if (!d || !S.meta) return;
    const active = [];
    for (const tr of d.tracks) { const p = pos(tr, S.t); if (p) active.push([tr, p]); }
    S.activeEvent = yearMeta().near_misses.find((e) => S.t - e.t >= -2 && S.t - e.t <= 2) || null;
    if (S.mode === "3d") { if (T && T.year === S.year) render3D(active); } else draw2D(active);
    markEvent();
    const n = { p: 0, f: 0, v: 0, s: 0 };
    active.forEach(([tr]) => n[tr.c]++);
    const txt = "In view: " + n.p + " pedestrians, " + n.f + " fast movers, " + n.v + " moving and " + n.s + " parked vehicles";
    if (nowEl.textContent !== txt) nowEl.textContent = txt;
    if (S.sel) updateSelected(false);
    updateForecast(false);
  }

  /* ---------------------------------------------------------------- 2D map */
  let scale = 1, cssW = 1;
  function resize() {
    const r = canvas.getBoundingClientRect();
    if (!r.width) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cssW = r.width;
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
    if (S.meta) scale = canvas.width / yearMeta().width_m;
    draw();
  }
  new ResizeObserver(resize).observe(canvas);

  function draw2D(active) {
    const d = D(), ym = yearMeta(), k = scale, dpr = canvas.width / cssW, t = S.t;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(plateAt(t), 0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(6, 16, 31, 0.38)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (S.layers.heat) {
      const hk = k / d.heat.cellsPerMeter;
      ctx.imageSmoothingEnabled = true;
      ctx.filter = "blur(" + Math.round(0.3 * k) + "px)";
      ctx.globalAlpha = 0.85;
      ctx.drawImage(d.heat, 0, 0, d.heat.width * hk, d.heat.height * hk);
      ctx.globalAlpha = 1; ctx.filter = "none";
    }

    if (S.layers.zones) {
      ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([6 * dpr, 5 * dpr]);
      ctx.strokeStyle = C.zone; ctx.fillStyle = "rgba(231, 194, 53, 0.08)";
      for (const poly of Object.values(ym.zones)) {
        ctx.beginPath();
        poly.forEach((p, i) => (i ? ctx.lineTo(p[0] * k, p[1] * k) : ctx.moveTo(p[0] * k, p[1] * k)));
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    const sg = ym.signal;
    if (sg) {
      const SL = stopLines();
      for (const a of ["N", "S", "W", "E"]) {
        const l = SL[a], col = LAMP[lightFor(a, t, sg)];
        ctx.lineCap = "round";
        ctx.strokeStyle = "rgba(0,0,0,0.75)"; ctx.lineWidth = 7 * dpr; segLine(l, k);
        ctx.strokeStyle = col; ctx.lineWidth = 4 * dpr; segLine(l, k);
      }
      for (const [name, poly] of Object.entries(ym.zones)) {
        const c = centroid(poly), on = walkOn(name, t, sg);
        ctx.beginPath(); ctx.arc(c[0] * k, c[1] * k, 9 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0,0,0,0.75)"; ctx.fill();
        ctx.lineWidth = 2 * dpr; ctx.strokeStyle = on ? "#ffffff" : LAMP.red; ctx.stroke();
        if (on) { ctx.fillStyle = "#fff"; ctx.font = "700 " + 10 * dpr + "px Inter, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("W", c[0] * k, c[1] * k + 0.5 * dpr); ctx.textAlign = "start"; }
      }
    }
    if (sg && S.layers.ghosts) {
      ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.lineWidth = 1.5 * dpr;
      for (const [tr, p] of active) {
        if (tr.c === "s") continue;
        const g = ghostFor(tr, p, t);
        ctx.strokeStyle = C[tr.c]; ctx.globalAlpha = 0.9;
        ctx.beginPath(); ctx.moveTo(p.x * k, p.y * k); ctx.lineTo(g[0] * k, g[1] * k); ctx.stroke();
        ctx.beginPath(); ctx.arc(g[0] * k, g[1] * k, (isCar(tr) ? 1.1 : 0.45) * k, 0, Math.PI * 2);
        ctx.setLineDash([]); ctx.strokeStyle = "#fff"; ctx.globalAlpha = 0.85; ctx.stroke(); ctx.setLineDash([3 * dpr, 3 * dpr]);
      }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }

    if (S.sel) {
      const tr = S.sel;
      ctx.strokeStyle = "rgba(255,255,255,0.7)"; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([4 * dpr, 4 * dpr]);
      ctx.beginPath();
      for (let i = 0; i < tr.x.length; i++) { const x = tr.x[i] / 10 * k, y = tr.y[i] / 10 * k; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
    }

    if (S.layers.trails) {
      ctx.lineWidth = 2 * dpr; ctx.lineCap = "round"; ctx.lineJoin = "round";
      for (const [tr] of active) {
        if (tr.c === "s") continue;
        const f = t * S.meta.hz - tr.k, j1 = Math.floor(f), j0 = Math.max(0, j1 - 5 * S.meta.hz);
        if (j1 - j0 < 1) continue;
        ctx.strokeStyle = C[tr.c]; ctx.globalAlpha = 0.55;
        ctx.beginPath();
        for (let j = j0; j <= j1; j++) { const x = tr.x[j] / 10 * k, y = tr.y[j] / 10 * k; j === j0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    const order = { s: 0, v: 1, f: 2, p: 3 };   // parked first, people on top
    for (const [tr, p] of active.slice().sort((a, b) => order[a[0].c] - order[b[0].c])) {
      const x = p.x * k, y = p.y * k;
      if (isCar(tr)) {
        ctx.save(); ctx.translate(x, y); ctx.rotate(p.h);
        const L = tr.L * k, W = tr.W * k;
        ctx.fillStyle = tr.c === "v" ? "rgba(79, 134, 232, 0.38)" : "rgba(138, 143, 149, 0.35)";
        ctx.strokeStyle = C[tr.c]; ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); roundRect(-L / 2, -W / 2, L, W, 3 * dpr); ctx.fill(); ctx.stroke();
        if (tr.c === "v") { ctx.fillStyle = C.v; ctx.fillRect(L / 2 - 0.5 * k, -W / 2 + 2 * dpr, 0.5 * k, W - 4 * dpr); }
        ctx.restore();
      } else {
        ctx.beginPath(); ctx.arc(x, y, Math.max(4 * dpr, 0.35 * k), 0, Math.PI * 2);
        ctx.fillStyle = C[tr.c]; ctx.fill();
        ctx.lineWidth = 1.5 * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
      }
      if (tr === S.sel || tr === S.hover) {
        const rr = isCar(tr) ? Math.max(tr.L, 3) * 0.75 * k : Math.max(10 * dpr, 0.9 * k);
        ctx.beginPath(); ctx.arc(x, y, rr, 0, Math.PI * 2);
        ctx.lineWidth = (tr === S.sel ? 2.5 : 1.5) * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
      }
    }

    const e = S.activeEvent;
    if (e) {
      const pulse = reduced ? 0 : (Math.sin(performance.now() / 160) + 1) / 2;
      const r = (3.2 + 0.6 * pulse) * k;
      ctx.beginPath(); ctx.arc(e.x * k, e.y * k, r, 0, Math.PI * 2);
      ctx.lineWidth = (e.sev === "serious" ? 4 : 2.5) * dpr; ctx.strokeStyle = "#fff"; ctx.stroke();
      label(eventText(e), e.x * k, e.y * k - r - 8 * dpr, dpr);
    }
  }
  const eventText = (e) => (e.sev === "serious" ? "Serious near-miss, " : "Near-miss, ") + e.measure + " " + e.value.toFixed(1) + " s";

  function roundRect(x, y, w, h, r) {
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function label(text, x, y, dpr) {
    ctx.font = "600 " + 13 * dpr + "px Inter, system-ui, sans-serif";
    const w = ctx.measureText(text).width + 16 * dpr, h = 24 * dpr;
    x = Math.min(Math.max(x - w / 2, 6 * dpr), canvas.width - w - 6 * dpr);
    y = Math.max(y - h, 6 * dpr);
    ctx.fillStyle = "rgba(5, 13, 26, 0.92)"; ctx.beginPath(); roundRect(x, y, w, h, 5 * dpr); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(text, x + 8 * dpr, y + h / 2);
  }

  /* ---------------------------------------------------------------- signal, predicted positions, forecasts */
  const LABEL = { "2019": "2019", "2025": "2025", "2025full": "2025, 30 min",
                  sim: "simulated, today's signal", sim_no_head_start: "simulated, no head start",
                  sim_longer_head_start: "simulated, 7 s head start", sim_scramble: "simulated, scramble phase",
                  sim_demand_plus_30: "simulated, 30% more demand" };
  // tabs: which datasets each holds, and a line under the sub-tabs (simulation: 10-run averages from Step 4)
  const TABS = { replay: ["2019", "2025"], predict: ["2025full"],
                 sim: ["sim", "sim_no_head_start", "sim_longer_head_start", "sim_scramble", "sim_demand_plus_30"] };
  const SUBNOTE = {
    sim: "One 30-minute run of today's signal. Averaged over 10 runs: 31 pedestrian and cyclist near-misses, 30 s vehicle delay, 14 s pedestrian delay.",
    sim_no_head_start: "Walk signal with the vehicle green. Against today, over 10 runs: near-misses +17%, vehicle delay \u22129%.",
    sim_longer_head_start: "Walk signal 7 s before the vehicle green. Against today, over 10 runs: vehicle delay +15%, near-misses about the same.",
    sim_scramble: "A 16 s phase where every crosswalk walks and all vehicles stop. Against today, over 10 runs: near-misses \u221217%, pedestrian delay doubles.",
    sim_demand_plus_30: "30% more vehicles, cyclists and people. Against today, over 10 runs: near-misses +74%, vehicle delay doubles.",
  };
  const tabOf = (y) => Object.keys(TABS).find((k) => TABS[k].includes(y));
  const lastOf = { replay: "2019", predict: "2025full", sim: "sim" };
  const LAMP = { green: "#3ddc6f", amber: "#f2b134", red: "#ff4a3d" };
  const PHASE_OF = { N: "NS", S: "NS", W: "EW", E: "EW" };
  const CW_PHASE = { west: "NS", east: "NS", north: "EW", south: "EW" };
  const hasVideo = () => yearMeta().video !== false;
  const ghostsBtn = root.querySelector('[data-layer="ghosts"]');
  const fcCard = document.querySelector("[data-forecast]");
  const GH = 3;   // seconds ahead for predicted positions

  function plateAt(t) {
    const d = D(), ym = yearMeta();
    if (!ym.periods || !d.plates) return d.plate;
    for (const [k, [a, b]] of Object.entries(ym.periods)) if (t >= a && t < b && d.plates[k]) return d.plates[k];
    return d.plate;
  }

  function phaseAt(t, sg) {
    const C = sg.cycle_s, u = (((t - sg.offset_s) % C) + C) % C, ns = sg.ns_green_s, cl = sg.clearance_s, ew = sg.ew_green_s;
    if (u < ns) return { ph: "NS", into: u, left: ns - u };
    if (u < ns + cl) return { ph: "change", after: "NS", into: u - ns, left: ns + cl - u };
    if (u < ns + cl + ew) return { ph: "EW", into: u - ns - cl, left: ns + cl + ew - u };
    if (u < ns + 2 * cl + ew || !sg.scramble_s) return { ph: "change", after: "EW", into: u - ns - cl - ew, left: Math.min(C, ns + 2 * cl + ew) - u };
    return { ph: "scramble", into: u - ns - 2 * cl - ew, left: C - u };    // all vehicles red, everyone walks
  }
  function lightFor(app, t, sg) {
    const p = phaseAt(t, sg), own = PHASE_OF[app];
    return p.ph === own ? "green" : p.ph === "change" && p.after === own ? "amber" : "red";
  }
  function walkOn(cw, t, sg) {
    const C = sg.cycle_s;
    if (sg.scramble_s) {
      // simulated scramble phase: every crosswalk at once, just before the north-south green
      const end = sg.offset_s - (sg.startup_s || 0);
      return ((((t - end + sg.scramble_s) % C) + C) % C) < sg.scramble_s;
    }
    const own = CW_PHASE[cw], lead = sg.walk_lead_s || 0;
    const start = own === "NS" ? sg.offset_s : sg.offset_s + sg.ns_green_s + sg.clearance_s;
    const len = own === "NS" ? sg.ns_green_s : sg.ew_green_s;
    return ((((t - start + lead) % C) + C) % C) < len + lead;
  }
  function untilGreen(t, own, sg) {
    for (let kk = 0; kk < 120; kk += 0.25) if (phaseAt(t + kk, sg).ph === own) return kk;
    return 120;
  }
  const bbox = (poly) => [Math.min(...poly.map((q) => q[0])), Math.min(...poly.map((q) => q[1])),
                          Math.max(...poly.map((q) => q[0])), Math.max(...poly.map((q) => q[1]))];
  const centroid = (poly) => { const b = bbox(poly); return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; };
  let SLcache = null;
  function stopLines() {
    if (SLcache) return SLcache;
    const z = yearMeta().zones, n = bbox(z.north), s = bbox(z.south), w = bbox(z.west), e = bbox(z.east);
    SLcache = { N: { axis: "y", thr: n[1], sgn: 1, a: n[0], b: n[2] }, S: { axis: "y", thr: s[3], sgn: -1, a: s[0], b: s[2] },
                W: { axis: "x", thr: w[0], sgn: 1, a: w[1], b: w[3] }, E: { axis: "x", thr: e[2], sgn: -1, a: e[1], b: e[3] } };
    return SLcache;
  }
  function segLine(l, k) {
    ctx.beginPath();
    if (l.axis === "y") { ctx.moveTo(l.a * k, l.thr * k); ctx.lineTo(l.b * k, l.thr * k); }
    else { ctx.moveTo(l.thr * k, l.a * k); ctx.lineTo(l.thr * k, l.b * k); }
    ctx.stroke();
  }

  /* Predicted position GH seconds ahead. People and cyclists: constant velocity. Vehicles on an approach use the
     signal, with the settings fitted on the first 20 minutes (same rules as src/traffic/forecast.py). */
  function ghostFor(tr, p, t) {
    const t0 = Math.max(t - 1, tr.k / S.meta.hz), q0 = pos(tr, t0), dt = t - t0;
    const vx = q0 && dt > 0.3 ? (p.x - q0.x) / dt : 0, vy = q0 && dt > 0.3 ? (p.y - q0.y) / dt : 0;
    let gx = p.x + vx * GH, gy = p.y + vy * GH;
    const sg = yearMeta().signal;
    if (tr.c !== "v" || !sg) return [gx, gy];
    const P = Object.assign({ react_s: 1.5, accel: 2, headway_s: 1.2, launch_window_s: 8, vmax: 11 }, yearMeta().ghost_params || {});
    let best = null;
    for (const [a, l] of Object.entries(stopLines())) {
      const ps = l.axis === "y" ? p.y : p.x, vel = l.axis === "y" ? vy : vx, lat = l.axis === "y" ? p.x : p.y;
      const d = (l.thr - ps) * l.sgn;
      if (d > -0.5 && d < 40 && lat >= l.a && lat <= l.b && vel * l.sgn > -0.3 && (!best || d < best.d)) best = { a, l, d, vin: Math.max(0, vel * l.sgn) };
    }
    if (!best) return [gx, gy];
    const own = PHASE_OF[best.a], wait = untilGreen(t, own, sg), now = phaseAt(t, sg);
    const elapsed = now.ph === own ? now.into : Infinity;
    const v = best.vin, d = Math.max(0, best.d - 0.5), q = Math.min(5, Math.max(0, d / 6));
    const stopped = v <= 0.3;
    const arrive = v > 0.3 ? d / v : Infinity;
    const willStop = !stopped && phaseAt(t + Math.min(arrive, 1e6), sg).ph !== own && wait > 0;
    const go = (tau) => { tau = Math.max(0, tau); return tau * P.accel > P.vmax ? P.vmax * tau - P.vmax * P.vmax / (2 * P.accel) : 0.5 * P.accel * tau * tau; };
    const start = wait > 0 ? wait + P.react_s + P.headway_s * q : elapsed <= P.launch_window_s ? Math.max(0, P.react_s + P.headway_s * q - elapsed) : Infinity;
    let travel = v * GH;
    if (stopped) travel = go(GH - start);
    else if (willStop) travel = Math.min(v * GH, d) + go(GH - Math.max(2 * d / Math.max(v, 0.3), wait + P.react_s));
    const hold = stopped || willStop, l = best.l;
    if (l.axis === "y") { gx = p.x + (hold ? 0 : vx * GH); gy = p.y + l.sgn * travel; }
    else { gx = p.x + l.sgn * travel; gy = p.y + (hold ? 0 : vy * GH); }
    return [gx, gy];
  }

  function applyDataset() {
    const ym = yearMeta(), avail = hasVideo();
    videoFig.hidden = !(avail && S.layers.video);
    blurBtn.hidden = !(avail && S.layers.video);
    screens.classList.toggle("is-pair", avail && S.layers.video);
    if (!avail) video.pause();
    ghostsBtn.hidden = !ym.signal;
    fcCard.hidden = !D().forecast;              // the forecast panel belongs to the predicted twin
    screens.classList.toggle("has-side", !fcCard.hidden);
    S.lastSec = -1;
  }

  const ROWS = [["sep", "Vehicles waiting at the stop line"], ["N_waiting", "from the north", "queue_N"], ["S_waiting", "from the south", "queue_S"],
                ["W_waiting", "from the west", "queue_W"], ["E_waiting", "from the east", "queue_E"],
                ["sep", "People waiting at the corner"], ["NW_waiting", "northwest", "waiting_NW"], ["NE_waiting", "northeast", "waiting_NE"],
                ["SW_waiting", "southwest", "waiting_SW"], ["SE_waiting", "southeast", "waiting_SE"]];
  function updateForecast(force) {
    const sec = Math.floor(S.t);
    if (fcCard.hidden || (!force && sec === S.lastSec)) return;
    S.lastSec = sec;
    const ym = yearMeta(), sg = ym.signal, fc = D().forecast, h = S.fh;
    const sigEl = fcCard.querySelector("[data-signal-text]");
    if (sg) {
      const p = phaseAt(S.t, sg);
      const lamp = (a) => '<span class="twin__lamp"><i style="background:' + LAMP[lightFor(a, S.t, sg)] + '"></i>' + NAMES_SHORT[a] + "</span>";
      const walks = Object.keys(ym.zones).filter((c) => walkOn(c, S.t, sg));
      const ph = p.ph === "NS" ? "North-south green" : p.ph === "EW" ? "East-west green" :
        p.ph === "scramble" ? "Pedestrian scramble" : "Change interval";
      sigEl.innerHTML = "<b>" + ph + ", " + Math.ceil(p.left) + " s left</b>" + ["N", "S", "W", "E"].map(lamp).join("") +
        '<span class="twin__lamp">walk: ' + (walks.length ? walks.join(" and ") + " crosswalks" : "none") + "</span>";
    }
    const tb = fcCard.querySelector("[data-ftable]");
    if (!fc) { tb.innerHTML = ""; return; }
    const at = (arr, i) => (i >= 0 && i < arr.length && arr[i] !== null ? arr[i] : null);
    const f1 = (v) => (v === null || v === undefined ? "–" : (Math.round(v * 10) / 10).toFixed(1));
    let html = "<thead><tr><th></th><th>now</th><th>forecast for " + h + " s from now</th><th>forecast made " + h + " s ago, for now</th></tr></thead><tbody>";
    for (const r of ROWS) {
      if (r[0] === "sep") { html += '<tr class="sep"><td colspan="4">' + r[1] + "</td></tr>"; continue; }
      const now = at(fc.state[r[0]] || [], sec), fut = at((fc.forecast[r[2]] || {})[h] || [], sec), past = at((fc.forecast[r[2]] || {})[h] || [], sec - h);
      html += "<tr><td>" + r[1] + "</td><td>" + (now === null ? "–" : now) + '</td><td class="fc">' + f1(fut) + "</td><td>" + f1(past) + "</td></tr>";
    }
    const cs = fc.state.crossings_started || [];
    let lastH = 0;
    for (let i = Math.max(0, sec - h + 1); i <= sec && i < cs.length; i++) lastH += cs[i];
    const cf = (fc.forecast.crossings || {})[h] || [];
    html += '<tr class="sep"><td colspan="4">Pedestrian crossings</td></tr><tr><td>starting in the last / next ' + h + " s</td><td>" + lastH +
      '</td><td class="fc">' + f1(at(cf, sec)) + "</td><td>" + f1(at(cf, sec - h)) + "</td></tr></tbody>";
    tb.innerHTML = html;
  }
  const NAMES_SHORT = { N: "north", S: "south", W: "west", E: "east" };
  fcCard.querySelectorAll("[data-fh]").forEach((b) => (b.onclick = () => {
    S.fh = +b.dataset.fh;
    fcCard.querySelectorAll("[data-fh]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    updateForecast(true);
  }));

  /* ---------------------------------------------------------------- 3D view */
  let T = null;
  // three.js r128 (MIT): self-hosted in js/vendor/three/ when the page sets data-three, otherwise from the CDN
  const CDN = "https://cdn.jsdelivr.net/npm/three@0.128.0/";
  const LIB = root.dataset.three ? {
    three: root.dataset.three + "three.min.js", orbit: root.dataset.three + "OrbitControls.js",
    gltf: root.dataset.three + "GLTFLoader.js", skel: root.dataset.three + "SkeletonUtils.js",
  } : {
    three: CDN + "build/three.min.js", orbit: CDN + "examples/js/controls/OrbitControls.js",
    gltf: CDN + "examples/js/loaders/GLTFLoader.js", skel: CDN + "examples/js/utils/SkeletonUtils.js",
  };
  function script(src) { return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); }); }
  async function load3D() {
    if (!window.THREE) await script(LIB.three);
    if (!THREE.OrbitControls) await script(LIB.orbit);
  }

  /* 3D models. Vehicles: Rgsdev's Free Low Poly Vehicles Pack (CC0); people: Kenney's Mini Characters (CC0); traffic
     light: Kenney's City Kit (Roads) (CC0); bicycle: Clint Bellanger on OpenGameArt (CC-BY 3.0). Vehicles are turned
     to face +x, centered, set on the ground, and later stretched to the length measured for that vehicle. */
  const MODELS = {
    sedan: { file: "veh-sedan", face: "+z", H: 1.45, W: 1.85, L: [3.8, 5.3] },
    hatchback: { file: "veh-hatchback", face: "+z", H: 1.45, W: 1.8, L: [3.6, 4.8] },
    suv: { file: "veh-suv", face: "+z", H: 1.75, W: 1.95, L: [4.2, 5.3] },
    pickup: { file: "veh-pickup", face: "+z", H: 1.8, W: 2.0, L: [4.8, 5.8] },
    taxi: { file: "veh-taxi", face: "+z", H: 1.55, W: 1.85, L: [4.4, 5.3], keepPaint: true },
    van: { file: "veh-van", face: "+z", H: 2.2, W: 2.0, L: [5.0, 6.3] },
    truck: { file: "veh-truck", face: "+z", H: 3.0, W: 2.4, L: [6.0, 9.0] },
    bus: { file: "veh-bus", face: "+z", H: 3.1, W: 2.55, L: [9.0, 18.5], keepPaint: true },
  };
  const PEOPLE = ["female-a", "female-b", "female-c", "female-d", "female-e", "female-f",
                  "male-a", "male-b", "male-c", "male-d", "male-e", "male-f", "male-g"].map((n) => "person-" + n);
  // about one car in three on this Manhattan street is a yellow cab
  const modelFor = (tr) => tr.kind === "bus" ? "bus" : tr.kind === "truck" ? "truck" : tr.kind === "van" ? "van" :
    (tr.id * 7) % 10 < 3 ? "taxi" : ["sedan", "hatchback", "suv", "pickup"][tr.id % 4];
  const PAINT = [0xe9eaec, 0xb9bdc3, 0x6e737a, 0x26282c, 0x2d4f86, 0x9e2a2b, 0xc8b69a, 0x3f6b5a];
  const KIND = { car: "Car", van: "Van", truck: "Truck", bus: "Bus" };
  const PERSON_H = 1.6;                           // the cartoon people are scaled to an adult's height

  async function loadModels() {
    if (!THREE.GLTFLoader) await script(LIB.gltf);
    if (!THREE.SkeletonUtils) await script(LIB.skel);
    // the website loads models/<name>.glb; the single-file preview packs them as base64 in models/models.js
    const packed = root.dataset.models === "packed";
    if (packed) await script(base + "models/models.js");
    const loader = new THREE.GLTFLoader();
    const out = { people: [], bike: null, light: null };
    const bytes = (key) => packed
      ? Promise.resolve(Uint8Array.from(atob(window.TWIN_MODELS[key]), (ch) => ch.charCodeAt(0)).buffer)
      : fetch(base + "models/" + key + ".glb").then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(r.status)));
    const parse = (key) => bytes(key).then((b) => new Promise((res) => loader.parse(b, base + "models/", res, () => res(null))), () => null);
    const people = PEOPLE.map(async (key) => {
      const g = await parse(key); if (!g) return;
      const box = new THREE.Box3().setFromObject(g.scene), size = box.getSize(new THREE.Vector3());
      out.people.push({ scene: g.scene, clips: g.animations, size });
    });
    const bike = parse("bicycle").then((g) => {
      if (!g) return;
      g.scene.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshLambertMaterial({ color: 0x2b2f36 }); });
      const box = new THREE.Box3().setFromObject(g.scene);
      out.bike = { scene: g.scene, clips: g.animations, size: box.getSize(new THREE.Vector3()) };
    });
    const light = parse("traffic-light").then((g) => {
      if (!g) return;
      const box = new THREE.Box3().setFromObject(g.scene);
      out.light = { scene: g.scene, size: box.getSize(new THREE.Vector3()) };
    });
    await Promise.all([...people, bike, light]);
    await Promise.all(Object.entries(MODELS).map(([name, def]) => parse(def.file).then((g) => {
      if (!g) return;
      const inner = g.scene;
      inner.rotation.y = def.face === "+z" ? Math.PI / 2 : def.face === "-x" ? Math.PI : 0;
      const holder = new THREE.Group(); holder.add(inner); holder.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(holder), size = box.getSize(new THREE.Vector3()), c = box.getCenter(new THREE.Vector3());
      inner.position.set(-c.x, -box.min.y, -c.z);
      const tpl = new THREE.Group(); tpl.add(holder);
      out[name] = { tpl, size, def };
    })));
    return out;
  }
  function repaint(obj, color) {
    // the main body colour of each model is a material called "body <colour>" (not black or white)
    obj.traverse((o) => {
      if (!o.isMesh) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      o.material = mats.map((mt) => {
        const n = mt.name || "";
        if (!n.startsWith("body ") || n === "body black" || n === "body white") return mt;
        const c = mt.clone(); c.color = new THREE.Color(color); return c;
      });
      if (o.material.length === 1) o.material = o.material[0];
    });
    return obj;
  }
  function parkedCopy(obj) {
    // parked vehicles: same model in muted grey, so moving traffic stands out
    obj.traverse((o) => {
      if (!o.isMesh) return;
      const grey = (mt) => { const c = mt.clone(); c.color = new THREE.Color(0x9aa0a8); return c; };
      o.material = Array.isArray(o.material) ? o.material.map(grey) : grey(o.material);
    });
    return obj;
  }

  function init3D() {
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    box3d.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x06101f);
    scene.fog = new THREE.Fog(0x06101f, 90, 180);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 400);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.dampingFactor = 0.1;
    controls.maxPolarAngle = Math.PI * 0.49; controls.minDistance = 2; controls.maxDistance = 120;
    controls.autoRotateSpeed = 0.6;
    controls.addEventListener("start", () => {
      camTween = null;
      if (S.follow) setFollow(false);
      if (controls.autoRotate) { controls.autoRotate = false; markCam(null); }
    });
    scene.add(new THREE.HemisphereLight(0xe6eeff, 0x2a3242, 0.95));
    const sun = new THREE.DirectionalLight(0xffffff, 0.65); sun.position.set(-30, 60, 20); scene.add(sun);
    const under = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshBasicMaterial({ color: 0x0d1d38 }));
    under.rotation.x = -Math.PI / 2; under.position.y = -0.05; scene.add(under);

    const agents = new THREE.Group(); scene.add(agents);
    const MAXSEG = 12000;
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXSEG * 6), 3));
    tg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAXSEG * 6), 3));
    const trails = new THREE.LineSegments(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.8 }));
    trails.frustumCulled = false; scene.add(trails);
    const ringGeo = new THREE.TorusGeometry(1, 0.06, 6, 40); ringGeo.rotateX(Math.PI / 2);
    const selRing = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0xffffff })); selRing.visible = false; scene.add(selRing);
    const hovRing = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 })); hovRing.visible = false; scene.add(hovRing);
    const nmGeo = new THREE.TorusGeometry(3.2, 0.14, 8, 48); nmGeo.rotateX(Math.PI / 2);
    const nmRing = new THREE.Mesh(nmGeo, new THREE.MeshBasicMaterial({ color: 0xffffff })); nmRing.visible = false; scene.add(nmRing);
    const mat = {
      p: new THREE.MeshLambertMaterial({ color: C.p }), f: new THREE.MeshLambertMaterial({ color: C.f }),
      v: new THREE.MeshLambertMaterial({ color: C.v }), s: new THREE.MeshLambertMaterial({ color: C.s }),
      vTop: new THREE.MeshLambertMaterial({ color: 0x2f5fb8 }), sTop: new THREE.MeshLambertMaterial({ color: 0x6b7078 }),
      head: new THREE.MeshLambertMaterial({ color: 0xf2f4f8 }),
    };
    const geo = {
      body: new THREE.CylinderGeometry(0.24, 0.28, 1.3, 12).translate(0, 0.65, 0),
      head: new THREE.SphereGeometry(0.2, 12, 10).translate(0, 1.52, 0),
      box: new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0),
    };
    T = { renderer, scene, camera, controls, agents, trails, selRing, hovRing, nmRing, mat, geo, meshes: new Map(), year: null, ground: null, zones: null, MAXSEG, col: new THREE.Color(), models: null };
    loadModels().then((models) => { T.models = models; resetMeshes(); }).catch(() => {});
    new ResizeObserver(size3D).observe(box3d);
    size3D();
  }

  function size3D() {
    if (!T) return;
    const w = box3d.clientWidth, h = box3d.clientHeight;
    if (!w || !h) return;
    T.renderer.setSize(w, h, false);
    T.camera.aspect = w / h; T.camera.updateProjectionMatrix();
  }

  const wx = (x) => x - yearMeta().width_m / 2, wz = (y) => y - yearMeta().height_m / 2;

  async function build3DYear() {
    if (T.year === S.year) return;
    const year = S.year, ym = yearMeta(), d = D();
    T.meshes.forEach((m) => T.agents.remove(m)); T.meshes.clear();
    if (T.ground) { T.scene.remove(T.ground); T.ground.geometry.dispose(); T.ground.material.map.dispose(); T.ground.material.dispose(); T.ground = null; }
    if (T.zones) { T.scene.remove(T.zones); T.zones = null; }
    if (T.sig3) { T.scene.remove(T.sig3.group); T.sig3 = null; }

    const hm = ym.height; let hdata = null, gx = 207, gy = 207;
    if (hm) {
      const im = await img(base + hm.file);
      const c = document.createElement("canvas"); c.width = im.width; c.height = im.height;
      const o = c.getContext("2d"); o.drawImage(im, 0, 0);
      hdata = o.getImageData(0, 0, im.width, im.height).data; gx = im.width - 1; gy = im.height - 1;
    }
    if (S.year !== year) return;    // the year changed while loading
    const g = new THREE.PlaneGeometry(ym.width_m, ym.height_m, gx, gy);
    g.rotateX(-Math.PI / 2);
    if (hdata) {
      const p = g.attributes.position;
      for (let i = 0; i < p.count; i++) p.setY(i, hdata[i * 4] / 255 * hm.max_m);
      g.computeVertexNormals();
    }
    const gc = document.createElement("canvas"); T.groundPlate = plateAt(S.t); paintGround(gc, d, T.groundPlate);
    const tex = new THREE.CanvasTexture(gc); tex.anisotropy = 4;
    T.groundCanvas = gc; T.groundTex = tex;
    const ground = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, color: 0xc9d1de }));
    ground.scale.y = S.relief ? 1 : 0.001;
    T.scene.add(ground); T.ground = ground;

    const zones = new THREE.Group();
    const zm = new THREE.LineDashedMaterial({ color: C.zone, dashSize: 0.6, gapSize: 0.45 });
    for (const poly of Object.values(ym.zones)) {
      const pts = poly.concat([poly[0]]).map((q) => new THREE.Vector3(wx(q[0]), 0.08, wz(q[1])));
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), zm);
      line.computeLineDistances(); zones.add(line);
    }
    zones.visible = S.layers.zones;
    T.scene.add(zones); T.zones = zones;
    T.year = year;
  }

  // the photo on the 3D ground, with the walking heatmap painted on when that layer is on
  function paintGround(c, d, im) {
    im = im || d.plate;
    c.width = im.width; c.height = im.height;
    const o = c.getContext("2d");
    o.drawImage(im, 0, 0);
    if (!S.layers.heat) return;
    const k = c.width / yearMeta().width_m, hk = k / d.heat.cellsPerMeter;
    o.filter = "blur(" + Math.round(0.3 * k) + "px)"; o.globalAlpha = 0.85;
    o.drawImage(d.heat, 0, 0, d.heat.width * hk, d.heat.height * hk);
    o.globalAlpha = 1; o.filter = "none";
  }

  function resetMeshes() {
    if (!T) return;
    T.meshes.forEach((m) => T.agents.remove(m)); T.meshes.clear();
    if (T.sig3) { T.scene.remove(T.sig3.group); T.sig3 = null; }      // rebuilt with (or without) the signal poles
    draw();
  }

  function meshFor(tr) {
    let m = T.meshes.get(tr);
    if (m) return m;
    m = new THREE.Group();
    const M = isCar(tr) && S.models && T.models && T.models[modelFor(tr)];
    const P = !isCar(tr) && S.models && T.models && T.models.people.length ? T.models : null;
    if (M) {
      const def = M.def, L = Math.min(Math.max(tr.L, def.L[0]), def.L[1]);
      const o = M.tpl.clone(true);
      o.scale.set(L / M.size.x, def.H / M.size.y, def.W / M.size.z);
      if (tr.c === "s") parkedCopy(o);
      else if (!def.keepPaint) repaint(o, PAINT[(tr.id * 5 + 3) % PAINT.length]);
      m.add(o);
    } else if (P) {
      const ch = P.people[tr.id % P.people.length];
      const body = THREE.SkeletonUtils.clone(ch.scene);
      const k = PERSON_H / ch.size.y;
      body.scale.set(k * 0.72, k, k * 0.72);        // a little slimmer than the cartoon build
      body.rotation.y = Math.PI / 2;                   // the models face +z; the twin's heading 0 is +x
      const mixer = new THREE.AnimationMixer(body);
      const clip = (n) => ch.clips.find((c) => c.name === n);
      const anim = { mixer, walk: mixer.clipAction(clip("walk")), idle: mixer.clipAction(clip("idle")), now: null };
      if (tr.c === "f" && P.bike) {
        const bk = THREE.SkeletonUtils.clone(P.bike.scene), kb = 1.75 / P.bike.size.z;
        bk.scale.setScalar(kb); bk.rotation.y = Math.PI / 2;
        const bm = new THREE.AnimationMixer(bk);
        anim.bike = bm.clipAction(P.bike.clips[0]); anim.bike.play(); anim.bikeMixer = bm;
        anim.ride = mixer.clipAction(clip("drive") || clip("sit")); anim.ride.play(); anim.now = anim.ride;
        body.position.set(-0.18, 0.62, 0); body.scale.multiplyScalar(0.92);   // on the saddle, hands on the bars
        m.add(bk);
      } else { anim.idle.play(); anim.now = anim.idle; }
      m.add(body); m.userData.anim = anim;
    } else if (isCar(tr)) {
      const body = new THREE.Mesh(T.geo.box, T.mat[tr.c]); body.scale.set(tr.L, 1.0, tr.W);
      const top = new THREE.Mesh(T.geo.box, T.mat[tr.c + "Top"]); top.scale.set(tr.L * 0.5, 0.55, tr.W * 0.88); top.position.set(-tr.L * 0.06, 1.0, 0);
      m.add(body, top);
    } else {
      m.add(new THREE.Mesh(T.geo.body, T.mat[tr.c]), new THREE.Mesh(T.geo.head, T.mat.head));
      if (tr.c === "f") m.scale.set(1.15, 1, 1.15);
    }
    T.agents.add(m); T.meshes.set(tr, m);
    return m;
  }

  function render3D(active) {
    const t = S.t, seen = new Set();
    const pim = plateAt(t);
    if (T.ground && pim !== T.groundPlate) { T.groundPlate = pim; paintGround(T.groundCanvas, D(), pim); T.groundTex.needsUpdate = true; }
    signal3D(t, active);
    const dtA = S.playing ? Math.min(0.1, Math.max(0, t - (T.lastT ?? t))) : 0;
    T.lastT = t;
    for (const [tr, p] of active) {
      const m = meshFor(tr); seen.add(m);
      m.visible = true; m.position.set(wx(p.x), 0, wz(p.y)); m.rotation.y = -p.h;
      const A = m.userData.anim;
      if (A) {
        if (A.bike) {                                     // pedal in step with the speed
          A.bike.timeScale = Math.min(2.5, p.s / 4); A.bikeMixer.update(dtA);
        } else {
          const want = p.s > 0.35 ? A.walk : A.idle;
          if (A.now !== want) { want.reset().play(); A.now.crossFadeTo(want, 0.2, false); A.now = want; }
          if (want === A.walk) A.walk.timeScale = Math.min(1.8, Math.max(0.6, p.s / 1.3));
        }
        A.mixer.update(dtA);
      }
    }
    T.meshes.forEach((m) => { if (!seen.has(m)) m.visible = false; });

    // trails: last 5 s of everything that moves
    const pa = T.trails.geometry.attributes.position, ca = T.trails.geometry.attributes.color, col = T.col;
    let n = 0;
    if (S.layers.trails) {
      for (const [tr] of active) {
        if (tr.c === "s") continue;
        col.set(C[tr.c]);
        const f = t * S.meta.hz - tr.k, j1 = Math.floor(f), j0 = Math.max(0, j1 - 5 * S.meta.hz);
        for (let j = j0; j < j1 && n < T.MAXSEG; j++, n++) {
          pa.setXYZ(n * 2, wx(tr.x[j] / 10), 0.06, wz(tr.y[j] / 10));
          pa.setXYZ(n * 2 + 1, wx(tr.x[j + 1] / 10), 0.06, wz(tr.y[j + 1] / 10));
          ca.setXYZ(n * 2, col.r, col.g, col.b); ca.setXYZ(n * 2 + 1, col.r, col.g, col.b);
        }
      }
    }
    T.trails.geometry.setDrawRange(0, n * 2);
    pa.needsUpdate = true; ca.needsUpdate = true;

    ring(T.selRing, S.sel); ring(T.hovRing, S.hover !== S.sel ? S.hover : null);
    if (S.follow && S.sel) followCam();
    stepTween();
    T.controls.update();

    const e = S.activeEvent;
    T.nmRing.visible = !!e;
    if (e) {
      const pulse = reduced ? 0 : (Math.sin(performance.now() / 160) + 1) / 2;
      T.nmRing.position.set(wx(e.x), 0.15, wz(e.y)); T.nmRing.scale.setScalar(1 + 0.18 * pulse);
      const v = new THREE.Vector3(wx(e.x), 3.6, wz(e.y)).project(T.camera);
      const inView = v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
      label3d.hidden = !inView;
      if (inView) {
        label3d.textContent = eventText(e);
        label3d.style.left = ((v.x + 1) / 2 * box3d.clientWidth) + "px";
        label3d.style.top = ((1 - v.y) / 2 * box3d.clientHeight) + "px";
      }
    } else label3d.hidden = true;

    T.renderer.render(T.scene, T.camera);
  }

  /* stop-line lights, walk signals and predicted positions in 3D */
  function signal3D(t, active) {
    const ym = yearMeta(), sg = ym.signal;
    if (!T.sig3) {
      const group = new THREE.Group(), bars = {}, walks = {}, lamps = {};
      if (sg) {
        for (const [a, l] of Object.entries(stopLines())) {
          const len = l.b - l.a, m = new THREE.Mesh(new THREE.BoxGeometry(l.axis === "y" ? len : 0.35, 0.3, l.axis === "y" ? 0.35 : len),
            new THREE.MeshBasicMaterial({ color: 0xff0000 }));
          const mid = (l.a + l.b) / 2;
          if (l.axis === "y") m.position.set(wx(mid), 0.15, wz(l.thr)); else m.position.set(wx(l.thr), 0.15, wz(mid));
          group.add(m); bars[a] = m;
        }
        // a signal pole at the right-hand corner of each approach, with a lamp on top in the signal's colour
        const LM = T.models && T.models.light;
        if (LM && S.models) {
          const k = 4.2 / LM.size.y, lampGeo = new THREE.SphereGeometry(0.34, 16, 12);
          for (const [a, l] of Object.entries(stopLines())) {
            const right = (l.axis === "y") === (l.sgn > 0) ? l.a : l.b, out = right === l.a ? -1 : 1;
            const lat = right + out * 0.9, along = l.thr - l.sgn * 0.6;
            const x = l.axis === "y" ? lat : along, y = l.axis === "y" ? along : lat;
            const pole = LM.scene.clone(true); pole.scale.setScalar(k);
            const dx = l.axis === "y" ? -out : 0, dz = l.axis === "y" ? 0 : -out;      // the head leans over the road
            pole.rotation.y = Math.atan2(dz, -dx);
            pole.position.set(wx(x), 0, wz(y));
            const lamp = new THREE.Mesh(lampGeo, new THREE.MeshBasicMaterial({ color: 0xff0000 }));
            lamp.position.set(wx(x), 4.2 * 1.06 + 0.3, wz(y));
            group.add(pole, lamp); lamps[a] = lamp;
          }
        }
        for (const [name, poly] of Object.entries(ym.zones)) {
          const c = centroid(poly), m = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.55, 0.12, 20), new THREE.MeshBasicMaterial({ color: 0xffffff }));
          m.position.set(wx(c[0]), 0.08, wz(c[1])); group.add(m); walks[name] = m;
        }
      }
      const lg = new THREE.BufferGeometry();
      lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(600 * 6), 3));
      const links = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 }));
      links.frustumCulled = false; group.add(links);
      T.sig3 = { group, bars, walks, lamps, links, pool: [], boxGeo: new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0),
                 cylGeo: new THREE.CylinderGeometry(0.3, 0.3, 1.6, 12).translate(0, 0.8, 0),
                 mat: { v: new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.28, depthWrite: false }),
                        p: new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35, depthWrite: false }) } };
      T.scene.add(group);
    }
    const G = T.sig3;
    if (sg) {
      for (const [a, m] of Object.entries(G.bars)) m.material.color.set(LAMP[lightFor(a, t, sg)]);
      for (const [a, m] of Object.entries(G.lamps)) m.material.color.set(LAMP[lightFor(a, t, sg)]);
      for (const [name, m] of Object.entries(G.walks)) m.material.color.set(walkOn(name, t, sg) ? "#ffffff" : LAMP.red);
    }
    let used = 0, nl = 0;
    const pa = G.links.geometry.attributes.position;
    if (sg && S.layers.ghosts) {
      for (const [tr, p] of active) {
        if (tr.c === "s") continue;
        const g = ghostFor(tr, p, t), car = isCar(tr);
        let m = G.pool[used];
        if (!m) { m = new THREE.Mesh(G.boxGeo, G.mat.v); G.group.add(m); G.pool.push(m); }
        m.geometry = car ? G.boxGeo : G.cylGeo; m.material = car ? G.mat.v : G.mat.p;
        if (car) m.scale.set(tr.L, 1.2, tr.W); else m.scale.set(1, 1, 1);
        m.position.set(wx(g[0]), 0, wz(g[1])); m.rotation.y = -p.h; m.visible = true;
        used++;
        if (nl < 600) { pa.setXYZ(nl * 2, wx(p.x), 0.25, wz(p.y)); pa.setXYZ(nl * 2 + 1, wx(g[0]), 0.25, wz(g[1])); nl++; }
      }
    }
    for (let i = used; i < G.pool.length; i++) G.pool[i].visible = false;
    G.links.geometry.setDrawRange(0, nl * 2); pa.needsUpdate = true;
  }

  function ring(r, tr) {
    const p = tr && pos(tr, S.t);
    r.visible = !!p;
    if (!p) return;
    r.position.set(wx(p.x), 0.1, wz(p.y));
    r.scale.setScalar(isCar(tr) ? Math.max(tr.L, 3) * 0.7 : 0.9);
  }

  /* camera presets, eased moves and following an object */
  const CAMS = {
    top: () => [[0, 52, 0.01], [0, 0, 0]],
    angled: () => [[-24, 30, 36], [0, 0, 2]],
    street: () => [[wx(1.0), 1.6, wz(29.0)], [wx(28), 1.2, wz(21)]],   // eye height, on the southwest sidewalk, beside the signal pole
    orbit: () => [[-24, 30, 36], [0, 0, 2]],
  };
  let camTween = null;
  function setCam(name) {
    if (!T) return;
    setFollow(false);
    const [p, t] = CAMS[name]();
    T.controls.autoRotate = name === "orbit" && !reduced;
    markCam(name);
    const to = { p: new THREE.Vector3(...p), t: new THREE.Vector3(...t) };
    if (reduced) { T.camera.position.copy(to.p); T.controls.target.copy(to.t); return; }
    camTween = { fp: T.camera.position.clone(), ft: T.controls.target.clone(), to, t0: performance.now() };
  }
  function stepTween() {
    if (!camTween) return;
    const a = Math.min(1, (performance.now() - camTween.t0) / 900), e = a < 0.5 ? 2 * a * a : 1 - Math.pow(-2 * a + 2, 2) / 2;
    T.camera.position.lerpVectors(camTween.fp, camTween.to.p, e);
    T.controls.target.lerpVectors(camTween.ft, camTween.to.t, e);
    if (a >= 1) camTween = null;
  }
  function markCam(name) { root.querySelectorAll("[data-cam]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.cam === name))); }
  root.querySelectorAll("[data-cam]").forEach((b) => (b.onclick = () => setCam(b.dataset.cam)));

  function followCam() {
    const p = pos(S.sel, S.t); if (!p) return;
    const car = isCar(S.sel), back = car ? 11 : 5, up = car ? 5 : 2.4;
    const at = new THREE.Vector3(wx(p.x), car ? 1 : 1.2, wz(p.y));
    const from = new THREE.Vector3(at.x - Math.cos(p.h) * back, up, at.z - Math.sin(p.h) * back);
    T.controls.target.lerp(at, 0.12); T.camera.position.lerp(from, 0.06);
  }
  function setFollow(on) {
    S.follow = on && !!S.sel;
    const b = selCard.querySelector("[data-follow]");
    if (b) b.setAttribute("aria-pressed", String(S.follow));
    if (S.follow && T) { T.controls.autoRotate = false; markCam(null); camTween = null; }
  }

  root.querySelector("[data-models]").onclick = (ev) => {
    S.models = !S.models;
    ev.currentTarget.setAttribute("aria-checked", String(S.models));
    resetMeshes();
  };

  root.querySelector("[data-relief]").onclick = (ev) => {
    S.relief = !S.relief;
    ev.currentTarget.setAttribute("aria-checked", String(S.relief));
    if (T && T.ground) T.ground.scale.y = S.relief ? 1 : 0.001;
    draw();
  };

  let started3D = false;
  async function setMode(mode, auto = false) {
    S.mode = mode;
    root.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    const is3d = mode === "3d";
    bar3d.hidden = !is3d; box3d.hidden = !is3d; canvas.hidden = is3d;
    label3d.hidden = true; tip.hidden = true; S.hover = null;
    if (is3d) {
      try {
        if (!T) {
          box3d.innerHTML = '<div class="twin__3d-msg">Loading the 3D view…</div>';
          await load3D(); box3d.innerHTML = ""; init3D();
        }
        await build3DYear();
        if (!started3D) { started3D = true; const [p, t] = CAMS.angled(); T.camera.position.set(...p); T.controls.target.set(...t); }
        size3D();
      } catch (err) {
        T = null;
        if (auto) { box3d.innerHTML = ""; return setMode("2d"); }
        box3d.innerHTML = '<div class="twin__3d-msg">The 3D view could not start in this browser. The 2D map still works.</div>';
        return;
      }
    } else requestAnimationFrame(resize);
    draw();
  }
  root.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));

  /* ---------------------------------------------------------------- picking (both views) */
  function screenPos(tr, p, r) {
    if (S.mode === "3d") {
      const v = new THREE.Vector3(wx(p.x), isCar(tr) ? 0.8 : 1, wz(p.y)).project(T.camera);
      if (v.z > 1) return null;
      return [(v.x + 1) / 2 * r.width, (1 - v.y) / 2 * r.height];
    }
    return [p.x / yearMeta().width_m * r.width, p.y / yearMeta().height_m * r.height];
  }
  function pick(evt, el) {
    if (!D() || (S.mode === "3d" && !T)) return null;
    const r = el.getBoundingClientRect(), mx = evt.clientX - r.left, my = evt.clientY - r.top;
    let best = null, bd = Infinity;
    for (const tr of D().tracks) {
      const p = pos(tr, S.t); if (!p) continue;
      const s = screenPos(tr, p, r); if (!s) continue;
      let dd = Math.hypot(s[0] - mx, s[1] - my);
      dd -= isCar(tr) ? 10 : 4;     // larger targets for vehicles, people win ties
      if (dd < bd) { bd = dd; best = tr; }
    }
    return bd <= 16 ? { tr: best, x: mx, y: my } : null;
  }
  function onMove(e) {
    if (e.pointerType === "touch" || e.buttons) return;
    const h = pick(e, e.currentTarget);
    S.hover = h ? h.tr : null;
    e.currentTarget.classList.toggle("is-pointer", !!h);
    if (h) {
      const p = pos(h.tr, S.t);
      tip.innerHTML = "<b>" + NAME[h.tr.c] + "</b> #" + h.tr.id + (h.tr.kind ? " (" + h.tr.kind + ")" : "") + ", " + kmh(p.s);
      tip.style.left = h.x + "px"; tip.style.top = h.y + "px"; tip.hidden = false;
    } else tip.hidden = true;
    if (!S.playing) draw();
  }
  function onLeave() { S.hover = null; tip.hidden = true; if (!S.playing) draw(); }
  let down = null;
  function onDown(e) { down = [e.clientX, e.clientY]; }
  function onClick(e) {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;   // a drag, not a click
    const h = pick(e, e.currentTarget);
    S.sel = h ? h.tr : null;
    if (!S.sel) setFollow(false);
    updateSelected(true);
    draw();
  }
  for (const el of [canvas, box3d]) {
    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerleave", onLeave);
    el.addEventListener("pointerdown", onDown);
    el.addEventListener("click", onClick);
  }

  function updateSelected(full) {
    const tr = S.sel;
    if (!tr) {
      if (full) selCard.innerHTML = "<h3>Selected</h3><p>Click a person or vehicle in the twin to see its speed, how long it was in view and which crosswalks it used.</p>";
      return;
    }
    const p = pos(tr, S.t);
    const now = p ? kmh(p.s) : "not in view now";
    if (!full) { const el = selCard.querySelector("[data-speed-now]"); if (el && el.textContent !== now) el.textContent = now; return; }
    const key = { p: "ped", f: "fast", v: "veh", s: "park" }[tr.c];
    const typical = tr.c === "p" ? "Typical walking speed" : tr.c === "f" ? "Typical speed" : "Typical driving speed";
    const cw = tr.info.cw.length ? tr.info.cw.join(", ") : "none";
    const t0 = tr.k / S.meta.hz, t1 = (tr.k + tr.x.length - 1) / S.meta.hz;
    selCard.innerHTML =
      '<h3><span class="twin__key twin__key--' + key + '"></span>' + NAME[tr.c] + ' <span class="num">#' + tr.id + "</span></h3>" +
      '<dl class="twin__facts">' +
      (tr.kind ? "<dt>Type</dt><dd>" + KIND[tr.kind] + ', <span class="num">' + tr.L.toFixed(1) + " m</span> long (guessed from its length)</dd>" : "") +
      '<dt>Speed now</dt><dd class="num" data-speed-now>' + now + "</dd>" +
      (tr.c === "s" ? "" : "<dt>" + typical + '</dt><dd class="num">' + (tr.info.med ? kmh(tr.info.med) : "did not move") + "</dd>") +
      '<dt>In view</dt><dd class="num">' + fmt(t0) + " to " + fmt(t1) + " (" + tr.info.dur.toFixed(0) + " s)</dd>" +
      '<dt>Distance traveled</dt><dd class="num">' + tr.info.path.toFixed(0) + " m</dd>" +
      "<dt>Crosswalks used</dt><dd>" + cw + "</dd>" +
      "</dl>" +
      '<button type="button" class="twin__clear" data-jump>Go to its start</button> ' +
      '<button type="button" class="twin__clear twin__follow" data-follow aria-pressed="' + S.follow + '">Follow in 3D</button> ' +
      '<button type="button" class="twin__clear" data-clear>Clear</button>';
    selCard.querySelector("[data-clear]").onclick = () => { S.sel = null; setFollow(false); updateSelected(true); draw(); };
    selCard.querySelector("[data-jump]").onclick = () => seek(t0);
    selCard.querySelector("[data-follow]").onclick = async () => {
      const on = !S.follow;
      if (on && S.mode !== "3d") await setMode("3d");
      if (on && !pos(tr, S.t)) seek(t0);
      setFollow(on);
    };
  }

  /* ---------------------------------------------------------------- near-miss list and ticks */
  function buildEvents() {
    const ym = yearMeta();
    ticks.innerHTML = ""; eventsEl.innerHTML = ""; ticksLabel.textContent = "";
    ticks.hidden = ticksLabel.hidden = !ym.near_misses.length;
    if (!ym.near_misses.length) {
      eventsTitle.textContent = "Near-misses";
      eventsEl.innerHTML = "<li><p>Near-misses were analyzed for 2019 only. Switch to 2019 to see them on the timeline.</p></li>";
      return;
    }
    eventsTitle.textContent = ym.near_misses.length + " near-misses in this clip";
    ticksLabel.textContent = "Marks under the timeline are near-misses. Click one to jump there.";
    ym.near_misses.forEach((e, i) => {
      const pair = e.pair.replace("pedestrian-vehicle", "Pedestrian and vehicle").replace("cyclist-vehicle", "Cyclist and vehicle").replace("vehicle-vehicle", "Two vehicles");
      const b = document.createElement("button");
      b.type = "button"; b.className = "twin__tick" + (e.sev === "serious" ? " twin__tick--serious" : "");
      b.style.left = (e.t / D().duration * 100) + "%";
      b.setAttribute("aria-label", fmt(e.t) + ", " + pair + ", " + e.sev);
      b.title = fmt(e.t) + "  " + pair;
      b.onclick = () => jumpTo(e);
      ticks.appendChild(b);
      const li = document.createElement("li");
      li.innerHTML = '<button type="button"><span class="num">' + fmt(e.t) + "</span><span>" + pair + '</span><span class="sev' +
        (e.sev === "serious" ? " sev--serious" : "") + '">' + (e.sev === "serious" ? "Serious" : "Near-miss") + ", " + e.measure + " " + e.value.toFixed(1) + " s</span></button>";
      li.firstChild.onclick = () => jumpTo(e);
      li.firstChild.dataset.i = i;
      eventsEl.appendChild(li);
    });
  }
  function jumpTo(e) {
    seek(Math.max(0, e.t - 3));
    if (S.mode === "3d" && T) {
      setFollow(false); T.controls.autoRotate = false; markCam(null);
      const at = new THREE.Vector3(wx(e.x), 0, wz(e.y));
      camTween = { fp: T.camera.position.clone(), ft: T.controls.target.clone(), to: { p: at.clone().add(new THREE.Vector3(-9, 13, 14)), t: at }, t0: performance.now() };
    }
    if (!S.playing) play();
  }
  let lastMarked;
  function markEvent() {
    const i = S.activeEvent ? yearMeta().near_misses.indexOf(S.activeEvent) : -1;
    if (i === lastMarked) return; lastMarked = i;
    eventsEl.querySelectorAll("button").forEach((b) => b.setAttribute("aria-current", String(+b.dataset.i === i)));
  }

  /* ---------------------------------------------------------------- playback */
  const videoOn = () => S.layers.video && !videoFig.hidden && hasVideo();
  function setPlaying(v) {
    S.playing = v;
    root.classList.toggle("is-playing", v);
    root.querySelector("[data-play]").setAttribute("aria-label", v ? "Pause" : "Play");
  }
  function play() {
    if (S.t >= D().duration - 0.05) seek(0);
    setPlaying(true);
    if (videoOn()) { video.playbackRate = S.rate; video.play().catch(() => {}); }
  }
  function pause() { setPlaying(false); video.pause(); }
  function seek(t) {
    S.t = Math.max(0, Math.min(t, D().duration));
    if (videoOn() && video.readyState >= 1) video.currentTime = S.t;
    draw(); updateTime();
  }
  function updateTime() {
    timeEl.textContent = fmt(S.t) + " / " + fmt(Math.round(D().duration));
    if (document.activeElement !== scrub) scrub.value = S.t.toFixed(1);
  }

  root.querySelector("[data-play]").onclick = () => (S.playing ? pause() : play());
  scrub.addEventListener("input", () => seek(+scrub.value));
  root.querySelectorAll("[data-rate]").forEach((b) => (b.onclick = () => {
    S.rate = +b.dataset.rate; video.playbackRate = S.rate;
    root.querySelectorAll("[data-rate]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  }));
  root.querySelectorAll("[data-layer]").forEach((b) => (b.onclick = () => {
    const on = b.getAttribute("aria-checked") !== "true";
    b.setAttribute("aria-checked", String(on));
    S.layers[b.dataset.layer] = on;
    if (b.dataset.layer === "video") setVideo(on);
    if (b.dataset.layer === "zones" && T && T.zones) T.zones.visible = on;
    if (b.dataset.layer === "heat" && T && T.ground) { paintGround(T.groundCanvas, D(), T.groundPlate); T.groundTex.needsUpdate = true; }
    draw();
  }));
  root.querySelectorAll("[data-year]").forEach((b) => (b.onclick = () => setYear(b.dataset.year)));
  const PREDICT_START = 300;   // the forecasts use the last 5 minutes, so the predicted twin opens at 5:00
  root.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = async () => {
    const tab = b.dataset.tab, from = tabOf(S.year);
    if (tab === from) return;
    if (tab === "predict" && S.t < PREDICT_START) S.t = PREDICT_START;
    await setYear(lastOf[tab]);
    if (T && S.mode === "3d") setCam("angled");
  }));
  root.addEventListener("keydown", (e) => {
    if (e.target.matches("input, button") && e.key === " ") return;
    if (e.key === " ") { e.preventDefault(); S.playing ? pause() : play(); }
    if (e.key === "ArrowRight") { e.preventDefault(); seek(S.t + 5); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(S.t - 5); }
  });

  const blurBtn = root.querySelector("[data-blur]");
  const videoSrc = () => base + "twin_" + S.year + (S.blur ? "" : "_clear") + ".mp4";
  const videoTag = () => "Video " + LABEL[S.year] + (S.blur ? "" : ", not blurred");
  blurBtn.onclick = () => {
    S.blur = !S.blur;
    blurBtn.setAttribute("aria-checked", String(S.blur));
    root.querySelector("[data-tag-video]").textContent = videoTag();
    video.src = videoSrc();          // loadedmetadata puts it back at the same moment
  };

  function setVideo(on) {
    on = on && hasVideo();
    videoFig.hidden = !on;
    blurBtn.hidden = !on;
    screens.classList.toggle("is-pair", on);
    if (on) { video.currentTime = S.t; video.playbackRate = S.rate; if (S.playing) video.play().catch(() => {}); }
    else video.pause();
    requestAnimationFrame(() => { resize(); size3D(); });
  }

  video.addEventListener("loadedmetadata", () => { video.currentTime = S.t; video.playbackRate = S.rate; if (S.playing && videoOn()) video.play().catch(() => {}); });
  video.addEventListener("ended", pause);

  async function setYear(year) {
    S.year = year; S.sel = null; S.hover = null; tip.hidden = true; setFollow(false);
    root.querySelectorAll("[data-year]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.year === year)));
    const tab = tabOf(year); lastOf[tab] = year;
    root.querySelectorAll("[data-tab]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.tab === tab)));
    root.querySelectorAll("[data-sub]").forEach((x) => (x.hidden = x.dataset.sub !== tab));
    const note = root.querySelector("[data-subnote]");
    note.textContent = SUBNOTE[year] || ""; note.hidden = !SUBNOTE[year];
    root.querySelector(".twin__subbar").hidden = tab !== "replay";
    screens.classList.toggle("has-rail", tab === "sim");
    root.querySelector("[data-tag-twin]").textContent = "Twin " + LABEL[year];
    root.querySelector("[data-tag-video]").textContent = videoTag();
    const wasPlaying = S.playing; pause();
    await loadYear(year);
    SLcache = null;
    applyDataset();
    if (T && S.mode === "3d") await build3DYear();
    resize();
    if (hasVideo()) video.src = videoSrc(); else { video.removeAttribute("src"); video.load(); }
    scrub.max = D().duration;
    buildEvents(); updateSelected(true);
    seek(S.t);
    if (wasPlaying) play();
  }

  /* ---------------------------------------------------------------- loop */
  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (D()) {
      if (S.playing) {
        if (videoOn() && !video.paused && video.readyState >= 2) S.t = video.currentTime;
        else if (!videoOn()) S.t += dt * S.rate;
        if (S.t >= D().duration) { S.t = D().duration; pause(); }
        updateTime();
      }
      if (S.playing || S.activeEvent || S.hover || S.sel || S.mode === "3d") draw();
    }
    requestAnimationFrame(loop);
  }

  fetch(base + "meta.json").then((r) => r.json()).then(async (m) => {
    S.meta = m;
    await setYear("2019");
    requestAnimationFrame(loop);
    setMode("3d", true);        // opens in the 3D view, angled camera
  });
})();
