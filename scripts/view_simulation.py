"""Open the calibrated simulation in SUMO's own viewer (sumo-gui), on your computer.

    pip install eclipse-sumo sumolib pyyaml pandas numpy shapely
    python scripts/view_simulation.py                                   # today's signal
    python scripts/view_simulation.py --scenario pedestrian_scramble    # or no_head_start, longer_head_start, demand_plus_30

Works from a clone of the repository alone: it reads the Step 2 results and the calibration kept in results/, so no
video, tracks or Drive folder are needed. It writes the run's files to results/simulation/<clip>/gui/<scenario>/
and opens sumo-gui with the street image from the video underneath. Press the green play button; the delay box
sets the speed (100 ms per step = real time).

The first 5 minutes (sim time 0-300 s) fill the street; sim time 300 s = minute 0 of the video. --begin starts
later (in video seconds), and --no-gui only writes the files.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO                                    # noqa: E402
from run_simulation import Ctx                              # noqa: E402
from traffic import simulation as Sm                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=REPO, help="folder holding results/ (default: this repository)")
    ap.add_argument("--clip", default="full2025")
    ap.add_argument("--scenario", default="baseline")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--begin", type=float, default=0, help="start at this second of the video (0-1800)")
    ap.add_argument("--no-gui", action="store_true", help="only write the files")
    a = ap.parse_args()

    ctx = Ctx(a.data_root, a.clip)
    scen = {} if a.scenario == "baseline" else ctx.cfg["scenarios"].get(a.scenario)
    if scen is None:
        raise SystemExit(f"unknown scenario {a.scenario}; choose baseline or one of {', '.join(ctx.cfg['scenarios'])}")
    calib = json.loads((ctx.out / "calibrated.json").read_text())["fitted"]
    out = ctx.out / "gui" / a.scenario
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    net = Sm.build_network(ctx.cfg, ctx.H, out / "net", calib.get("turn_accel"))
    tls = Sm.tls_program(Sm.link_groups(net), ctx.sig, ctx.cfg["signal"], scen or {}, ctx.W, out / "tls.add.xml")
    routes = Sm.write_demand(out / "routes.rou.xml", ctx.cfg, ctx.vp, pd.read_csv(ctx.out / "bike_passes.csv"), ctx.cross,
                             ctx.periods, ctx.W, scen or {}, calib, ctx.H)

    # the empty street from the video, laid over the drawn roads (vehicles, people and signal colours stay on top):
    # the camera frame is H x H metres, and the network uses the camera's coordinates with y flipped, so the image
    # is centred on (H/2, H/2)
    H = ctx.H
    plate = ctx.out / "street_day.jpg"
    decal = (f'    <decal file="{plate.resolve().as_posix()}" centerX="{H / 2:.2f}" centerY="{H / 2:.2f}" '
             f'width="{H:.2f}" height="{H:.2f}" layer="100"/>\n') if plate.exists() else ""
    cx, cy = ctx.cfg["network"]["center"]
    (out / "view.xml").write_text(
        "<viewsettings>\n"
        '    <scheme name="real world"/>\n'
        '    <delay value="100"/>\n'
        f'    <viewport zoom="600" x="{cx:.2f}" y="{H - cy:.2f}"/>\n'
        f"{decal}"
        "</viewsettings>\n")
    end = ctx.W + 1800
    begin = 0 if a.begin <= 0 else ctx.W + a.begin - 60        # a minute early, so the street is not empty
    (out / "run.sumocfg").write_text(f"""<configuration>
    <input>
        <net-file value="net/net.net.xml"/>
        <route-files value="routes.rou.xml"/>
        <additional-files value="tls.add.xml"/>
    </input>
    <time>
        <begin value="{begin:.0f}"/>
        <end value="{end:.0f}"/>
        <step-length value="0.1"/>
    </time>
    <processing>
        <pedestrian.model value="striping"/>
        <ignore-junction-blocker value="20"/>
        <time-to-teleport value="120"/>
        <collision.action value="warn"/>
    </processing>
    <random_number>
        <seed value="{a.seed}"/>
    </random_number>
    <gui_only>
        <gui-settings-file value="view.xml"/>
    </gui_only>
</configuration>
""")
    print(f"files written to {out}")
    if a.no_gui:
        print(f"open it yourself with:  sumo-gui -c \"{out / 'run.sumocfg'}\"")
        return
    subprocess.run([Sm.sumo_bin("sumo-gui"), "-c", str(out / "run.sumocfg")], cwd=out)


if __name__ == "__main__":
    main()
