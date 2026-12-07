"""Step 4, the simulation twin: a SUMO model of the intersection, built and driven from the measurements.

  build_network()   the junction from configs/sim_<clip>.yaml (lanes where vehicles were measured to drive)
  tls_program()     the reconstructed fixed-time signal as a SUMO program, plus scenario changes
  write_demand()    vehicles, cyclists and pedestrians per lighting period, from the measured counts
  run()             one simulation; trajectories written at 10 Hz
  fcd_to_tracks()   simulated trajectories -> the same table as the real tracks (camera pixels, boxes, speeds),
                    so the real pipeline (signal fit, passes, crossings, near-misses) runs on them unchanged

Coordinates: the network is drawn in "design" meters with y pointing up; camera coordinates are meters from
the top-left of the frame with y pointing down, so y_camera = frame_size_m - y_design.
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

LEGS = ["N", "S", "W", "E"]
# exit edge for (approach, movement); image north is up, right-hand traffic
EXIT = {("N", "through"): "S_out", ("N", "left"): "E_out", ("N", "right"): "W_out",
        ("S", "through"): "N_out", ("S", "left"): "W_out", ("S", "right"): "E_out",
        ("W", "through"): "E_out", ("W", "left"): "N_out", ("W", "right"): "S_out",
        ("E", "through"): "W_out", ("E", "left"): "S_out", ("E", "right"): "N_out"}
# crosswalk -> walk from (edge, at junction end?) to (edge, at junction end?)
CROSSWALK_WALK = {"north": ("N_in", "N_out"), "south": ("S_in", "S_out"), "west": ("W_in", "W_out"), "east": ("E_in", "E_out")}
VTYPES = {  # length, width (m), SUMO vClass, guiShape
    "car": (4.6, 1.85, "passenger"), "van": (5.8, 2.0, "delivery"), "truck": (8.0, 2.4, "truck"),
    "bus": (12.0, 2.55, "bus"), "bike": (1.8, 0.6, "bicycle")}


def sumo_home() -> Path:
    h = os.environ.get("SUMO_HOME")
    if not h:
        import sumo                                    # pip install eclipse-sumo
        h = sumo.SUMO_HOME
    return Path(h)


def sumo_bin(name: str) -> str:
    return str(sumo_home() / "bin" / name)


# ---------------------------------------------------------------- network
def build_network(cfg: dict, frame_m: float, out: Path, turn_accel: float | None = None) -> Path:
    """turn_accel: lateral acceleration (m/s^2) that limits turning speeds (netconvert --junctions.limit-turn-speed)."""
    n = cfg["network"]
    cx, cy = n["center"]
    yd, L = frame_m - cy, n["leg_length_m"]
    out.mkdir(parents=True, exist_ok=True)
    nodes = {"C": (cx, yd), "Nn": (cx, yd + L), "Sn": (cx, yd - L), "Wn": (cx - L, yd), "En": (cx + L, yd)}
    with open(out / "net.nod.xml", "w") as f:
        f.write("<nodes>\n")
        for k, (x, y) in nodes.items():
            typ = 'type="traffic_light" tlType="static"' if k == "C" else 'type="priority"'
            f.write(f'  <node id="{k}" x="{x:.2f}" y="{y:.2f}" {typ}/>\n')
        f.write("</nodes>\n")
    ns, ew_w, ew_e = n["north_south_lanes"], n["east_west_lanes_in_west"], n["east_west_lanes_in_east"]
    ns_e = n.get("north_south_lanes_in_east", ns)                    # S_in and N_out (east side)
    edges = [("N_in", "Nn", "C", ns, 2), ("N_out", "C", "Nn", ns_e, 2), ("S_in", "Sn", "C", ns_e, 2), ("S_out", "C", "Sn", ns, 2),
             ("W_in", "Wn", "C", ew_w, 1), ("E_out", "C", "En", ew_w, 1), ("E_in", "En", "C", ew_e, 1), ("W_out", "C", "Wn", ew_e, 1)]
    with open(out / "net.edg.xml", "w") as f:
        f.write("<edges>\n")
        for eid, a, b, lanes, prio in edges:
            f.write(f'  <edge id="{eid}" from="{a}" to="{b}" priority="{prio}" numLanes="{len(lanes)}" '
                    f'speed="{n["speed_limit_mps"]}" sidewalkWidth="{n["sidewalk_width_m"]}">\n')
            for i, ln in enumerate(lanes):
                # traffic lanes: everything but pedestrians (cyclists also use them, e.g. to turn left)
                acc = f'allow="{ln["allow"]}"' if "allow" in ln else 'disallow="pedestrian"'
                f.write(f'    <lane index="{i}" width="{ln["width"]}" {acc}/>\n')
            f.write("  </edge>\n")
        f.write("</edges>\n")
    net = out / "net.net.xml"
    subprocess.run([sumo_bin("netconvert"), "-n", str(out / "net.nod.xml"), "-e", str(out / "net.edg.xml"),
                    "--crossings.guess", "--walkingareas", "--tls.default-type", "static", "--no-turnarounds", "true",
                    "--offset.disable-normalization", "true", "--default.crossing-width", str(n.get("crossing_width_m", 4.0)),
                    "--no-warnings", "-o", str(net)]
                   + (["--junctions.limit-turn-speed", str(turn_accel)] if turn_accel else []),
                   check=True, stdout=subprocess.DEVNULL)
    return net


# ---------------------------------------------------------------- signal
def link_groups(net: Path) -> dict:
    """Per signal link: the vehicle approach group ('NS' / 'EW') or the crosswalk name, and netconvert's own
    green character for it ('G' priority, 'g' yield, e.g. a left turn)."""
    import sumolib
    nt = sumolib.net.readNet(str(net), withPrograms=True, withPedestrianConnections=True)
    tl = nt.getTLS("C")
    root = ET.parse(net).getroot()
    crossing_of = {}
    for e in root.iter("edge"):
        if e.get("function") == "crossing":
            first = e.get("crossingEdges").split()[0][0]       # N_out -> 'N'
            crossing_of[e.get("id")] = {"N": "north", "S": "south", "W": "west", "E": "east"}[first]
    group, crossing = {}, {}
    for inl, outl, idx in tl.getConnections():
        oe = outl.getEdge().getID()
        if oe in crossing_of:
            crossing[idx] = crossing_of[oe]
        else:
            ie = inl.getEdge().getID()[0]
            group[idx] = "NS" if ie in "NS" else "EW"
    prog = list(tl.getPrograms().values())[0]
    char = {}
    for ph in prog.getPhases():
        for idx, g in group.items():
            if ph.state[idx] in "Gg" and idx not in char:
                char[idx] = ph.state[idx]
    n_links = len(prog.getPhases()[0].state)
    return {"group": group, "crossing": crossing, "char": char, "n": n_links}


CROSSWALK_PHASE = {"west": "NS", "east": "NS", "north": "EW", "south": "EW"}


def tls_program(links: dict, sig: dict, scfg: dict, scen: dict, warmup: float, out: Path) -> Path:
    """The reconstructed signal as a SUMO program (sim time = video time + warmup)."""
    C = sig["cycle_s"]
    lead = scen.get("walk_lead_s", scfg["walk_lead_s"])
    Y, AR, startup = scfg["yellow_s"], scfg["all_red_s"], scfg["startup_s"]
    scramble = scen.get("scramble_s", 0)
    gn_eff, ge_eff = sig["ns_green_s"], sig["ew_green_s"]
    avail = C - 2 * (Y + AR) - (scramble if scramble else 2 * lead)
    gN, gE = avail * gn_eff / (gn_eff + ge_eff), avail * ge_eff / (gn_eff + ge_eff)

    def state(veh_group=None, yellow=False, walk=()):
        s = []
        for i in range(links["n"]):
            if i in links["group"]:
                s.append(("y" if yellow else links["char"].get(i, "G")) if links["group"][i] == veh_group else "r")
            elif i in links["crossing"]:
                s.append("G" if links["crossing"][i] in walk else "r")
            else:
                s.append("r")
        return "".join(s)

    walk_ns = () if scramble else tuple(k for k, v in CROSSWALK_PHASE.items() if v == "NS")
    walk_ew = () if scramble else tuple(k for k, v in CROSSWALK_PHASE.items() if v == "EW")
    phases = []
    if scramble:
        phases.append((scramble, state(walk=tuple(CROSSWALK_PHASE))))
    # SUMO pedestrians step off the instant the walk signal shows; real people take a moment. The measured walk
    # start is when people actually start, so the simulated walk signal shows `ped_reaction_s` into the lead.
    react = min(scfg.get("ped_reaction_s", 0.0), lead) if lead > 0 else 0.0

    def lead_phases(walk):
        return ([(react, state())] if react > 0 else []) + [(lead - react, state(walk=walk))]

    if lead > 0:
        phases += lead_phases(walk_ns)
    phases += [(gN, state("NS", walk=walk_ns)), (Y, state("NS", yellow=True)), (AR, state())]
    if lead > 0:
        phases += lead_phases(walk_ew)
    phases += [(gE, state("EW", walk=walk_ew)), (Y, state("EW", yellow=True)), (AR, state())]
    # The north-south vehicle green should start where the real one does: `startup` seconds before the first
    # vehicle was measured crossing the stop line.
    ns_green_video = sig["offset_s"] - startup
    before = (scramble or 0) + (lead if lead > 0 else 0)            # phases before the north-south green
    start_of_cycle_sim = ns_green_video - before + warmup
    offset = start_of_cycle_sim % C                                   # SUMO: phase 0 starts at time offset (mod C)
    with open(out, "w") as f:
        f.write('<additional>\n  <tlLogic id="C" type="static" programID="measured" offset="%.2f">\n' % offset)
        for d, s in phases:
            if d <= 0:
                continue
            f.write(f'    <phase duration="{d:.2f}" state="{s}"/>\n')
        f.write("  </tlLogic>\n</additional>\n")
    return out


# ---------------------------------------------------------------- demand
def rates(passes: pd.DataFrame, periods: dict, movement_col="movement") -> dict:
    """Per period and approach: arrivals per second, and shares of through / left / right (from known exits)."""
    out = {}
    for p, (a, b) in periods.items():
        dur = b - a
        q = passes[(passes["t_in"] >= a) & (passes["t_in"] < b)]
        for app in LEGS:
            qa = q[q["approach"] == app]
            known = qa[qa[movement_col].isin(["through", "left", "right"])]
            sh = known[movement_col].value_counts(normalize=True).to_dict() if len(known) else {"through": 1.0}
            out[(p, app)] = (len(qa) / dur, sh)
    return out


def write_demand(path: Path, cfg: dict, veh_passes: pd.DataFrame, bike_passes: pd.DataFrame, cross: pd.DataFrame,
                 periods: dict, warmup: float, scen: dict, calib: dict, frame_m: float) -> Path:
    L = cfg["network"]["leg_length_m"]
    k = scen.get("demand_factor", 1.0)
    pc = cfg["pedestrians"]
    mix = cfg["vehicles"]["mix"]
    sim_periods = {p: (a + warmup, b + warmup) for p, (a, b) in periods.items()}
    first = next(iter(periods))
    sim_periods_w = {"warmup": (0, warmup), **sim_periods}
    src = {"warmup": first, **{p: p for p in periods}}
    vr, br = rates(veh_passes, periods), rates(bike_passes, periods)
    lines = ["<routes>"]
    acc, tau, sf = calib.get("accel", 2.6), calib.get("tau", 1.0), calib.get("speed_factor", 0.9)
    dec = calib.get("decel", 4.5)                 # braking drivers plan with (SUMO default 4.5 m/s^2)
    sd = calib.get("startup_delay_s", 0.0)        # pause before moving off from a stop (SUMO default 0)
    # how drivers treat pedestrians and oncoming traffic when turning (SUMO junction model)
    gap, imp, tg = calib.get("crossing_gap_m", 10.0), calib.get("impatience", 0.0), calib.get("timegap_minor_s", 1.0)
    jm = f'jmCrossingGap="{gap}" impatience="{imp}" jmTimegapMinor="{tg}"'
    lines.append('  <vTypeDistribution id="veh">')
    for name in ("car", "van", "truck", "bus"):
        Lv, Wv, vc = VTYPES[name]
        a = acc if name in ("car", "van") else min(acc, 1.2)
        lines.append(f'    <vType id="{name}" vClass="{vc}" length="{Lv}" width="{Wv}" accel="{a}" decel="{dec}" tau="{tau}" startupDelay="{sd}" '
                     f'sigma="0.5" speedFactor="normc({sf},0.1,0.5,1.3)" probability="{mix[name]}" {jm}/>')
    lines.append("  </vTypeDistribution>")
    lines.append('  <vType id="bike" vClass="bicycle" length="1.8" width="0.6" speedFactor="normc(0.9,0.15,0.4,1.4)"/>')
    sp, sd = pc["speed_mps"] * calib.get("ped_speed_scale", 1.0), pc["speed_sd"]
    top = sp + 2 * sd
    walk = f'maxSpeed="{top:.2f}" desiredMaxSpeed="{top:.2f}" speedFactor="normc({sp / top:.3f},{sd / top:.3f},0.3,1.0)"'
    lines.append(f'  <vType id="ped" vClass="pedestrian" {walk}/>')
    lines.append(f'  <vType id="ped_red" vClass="pedestrian" {walk} jmDriveAfterRedTime="1000"/>')
    for app in LEGS:
        for mv in ("through", "left", "right"):
            lines.append(f'  <route id="{app}_{mv}" edges="{app}_in {EXIT[(app, mv)]}"/>')
    n = 0
    for p, (a, b) in sim_periods_w.items():
        sp_ = src[p]
        for app in LEGS:
            rate, sh = vr[(sp_, app)]
            for mv, s in sh.items():
                r = k * rate * s
                if r > 0:
                    lines.append(f'  <flow id="v{n}_{p}_{app}_{mv}" type="veh" route="{app}_{mv}" begin="{a}" end="{b}" '
                                 f'probability="{r:.5f}" departLane="best" departSpeed="max"/>'); n += 1
            rate, sh = br[(sp_, app)]
            for mv, s in sh.items():
                r = k * rate * s
                if r > 0:
                    lines.append(f'  <flow id="b{n}_{p}_{app}_{mv}" type="bike" route="{app}_{mv}" begin="{a}" end="{b}" '
                                 f'probability="{r:.5f}" departLane="best" departSpeed="max"/>'); n += 1
        # pedestrians: each crosswalk, both directions, compliant and against-signal walkers
        dur_real = periods[sp_][1] - periods[sp_][0]
        against = pc["against_signal"].get(sp_, 0.1) * calib.get("against_factor", 1.0)
        for cw, (e_in, e_out) in CROSSWALK_WALK.items():
            cnt = ((cross["crosswalk"] == cw) & (cross["period"] == sp_)).sum()
            r = k * cnt / dur_real / 2
            for d, (fe, fp, te, tp) in enumerate([(e_in, L - 2, e_out, 2), (e_out, 2, e_in, L - 2)]):
                for typ, share in (("ped", 1 - against), ("ped_red", against)):
                    if r * share <= 0:
                        continue
                    lines.append(f'  <personFlow id="p{n}_{p}_{cw}_{d}_{typ}" type="{typ}" begin="{a}" end="{b}" '
                                 f'probability="{r * share:.5f}" departPos="{fp}">'
                                 f'<walk from="{fe}" to="{te}" arrivalPos="{tp}"/></personFlow>'); n += 1
    # flows must be sorted by begin time
    head, body = [l for l in lines if not l.strip().startswith(("<flow", "<personFlow"))], \
                 [l for l in lines if l.strip().startswith(("<flow", "<personFlow"))]
    body.sort(key=lambda l: float(l.split('begin="')[1].split('"')[0]))
    path.write_text("\n".join(head + body) + "\n</routes>\n")
    return path


# ---------------------------------------------------------------- run and convert
def run(net: Path, routes: Path, tls: Path, out: Path, end_s: float, seed: int, warmup: float, step=0.1, hz=10) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fcd, trip, stats = out / "fcd.xml", out / "tripinfo.xml", out / "stats.xml"
    cmd = [sumo_bin("sumo"), "-n", str(net), "-r", str(routes), "-a", str(tls), "--begin", "0", "--end", str(end_s),
           "--step-length", str(step), "--seed", str(seed), "--pedestrian.model", "striping",
           "--fcd-output", str(fcd), "--device.fcd.period", str(1 / hz), "--device.fcd.begin", str(warmup - 2),
           "--tripinfo-output", str(trip), "--tripinfo-output.write-unfinished", "--statistic-output", str(stats),
           # a vehicle stuck in the junction for 20 s is ignored by the others, and one stuck for 120 s is removed
           # (counted as a teleport), so a rare deadlock between turning vehicles and walkers does not freeze a run
           "--ignore-junction-blocker", "20", "--time-to-teleport", "120",
           "--collision.action", "warn", "--no-step-log", "--duration-log.disable", "--no-warnings"]
    subprocess.run(cmd, check=True)
    st = ET.parse(stats).getroot().find("teleports")
    return {"fcd": fcd, "tripinfo": trip, "teleports": int(st.get("total", 0)) if st is not None else 0}


def fcd_to_tracks(fcd: Path, frame_m: float, ppm: float, warmup: float, margin_m=3.0) -> pd.DataFrame:
    """Simulated trajectories as the pipeline's track table: camera pixels, axis-aligned boxes, speeds."""
    rows = []
    ids = {}
    for ev, el in ET.iterparse(fcd, events=("end",)):
        if el.tag != "timestep":
            continue
        t = float(el.get("time")) - warmup
        if t < 0:
            el.clear(); continue
        for o in el:
            x, y = float(o.get("x")), float(o.get("y"))
            a = math.radians(float(o.get("angle")))
            hx, hy = math.sin(a), math.cos(a)                  # heading, design coordinates
            spd = float(o.get("speed"))
            if o.tag == "person":
                Lb, Wb, cat = 0.7, 0.7, "pedestrian"
                cxd, cyd = x, y
            else:
                typ = o.get("type")
                Lv, Wv, _ = VTYPES.get(typ, VTYPES["car"])
                cat = "fast_mover" if typ == "bike" else "vehicle_moving"
                cxd, cyd = x - Lv / 2 * hx, y - Lv / 2 * hy    # SUMO reports the front bumper
                Lb, Wb = Lv, Wv
            xi, yi = cxd, frame_m - cyd
            if not (-margin_m < xi < frame_m + margin_m and -margin_m < yi < frame_m + margin_m):
                continue
            hxi, hyi = hx, -hy
            ex = abs(hxi) * Lb / 2 + abs(hyi) * Wb / 2
            ey = abs(hyi) * Lb / 2 + abs(hxi) * Wb / 2
            key = o.get("id")
            tid = ids.setdefault(key, len(ids) + 1)
            rows.append((t, tid, cat, xi, yi, ex, ey, spd * hxi, spd * hyi, spd, key))
        el.clear()
    d = pd.DataFrame(rows, columns=["time_s", "track_id", "category", "xm", "ym", "ex", "ey", "vx", "vy", "speed_mps", "sumo_id"])
    d["frame"] = np.round(d["time_s"] * 10).astype(int)
    d["cx"], d["cy"] = d["xm"] * ppm, d["ym"] * ppm
    d["sx"], d["sy"] = d["cx"], d["cy"]
    d["x1"], d["x2"] = (d["xm"] - d["ex"]) * ppm, (d["xm"] + d["ex"]) * ppm
    d["y1"], d["y2"] = (d["ym"] - d["ey"]) * ppm, (d["ym"] + d["ey"]) * ppm
    d["cls"] = d["category"].map({"pedestrian": "pedestrian", "fast_mover": "bicycle", "vehicle_moving": "car"})
    d["conf"] = 1.0
    return d.drop(columns=["xm", "ym", "ex", "ey"])


def tripinfo(path: Path, warmup: float, t0: float, t1: float) -> dict:
    """Vehicle time loss and pedestrian waiting for trips that started inside [t0, t1) video seconds."""
    veh, ped = [], []
    for ev, el in ET.iterparse(path, events=("end",)):
        if el.tag == "tripinfo":
            dep = float(el.get("depart")) - warmup
            if t0 <= dep < t1 and el.get("vType") != "bike":
                veh.append(float(el.get("timeLoss")))
            el.clear()
        elif el.tag == "personinfo":
            dep = float(el.get("depart")) - warmup
            if t0 <= dep < t1:
                w = el.find("walk")
                if w is not None:
                    ped.append(float(w.get("timeLoss", 0)))
            el.clear()
    return {"vehicle_delay_s": float(np.mean(veh)) if veh else np.nan, "n_vehicles": len(veh),
            "pedestrian_delay_s": float(np.mean(ped)) if ped else np.nan, "n_pedestrians": len(ped)}
