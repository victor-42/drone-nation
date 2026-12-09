"""Probe a running demo for flight-quality issues (yaw toilet-bowling, landing detection), via the web API.

    $DN_PY -m tools.demo_probe yaw|land [--rate 0.5]
"""
from __future__ import annotations

import argparse
import json
import math
import time

from tools.demo_check import Sticks, get, post, wait_for


def gt_pos():
    s = get("/api/state")
    g = s["gcs"]
    return s, (s.get("gt") or {}).get("p"), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["yaw", "land", "takeoff"])
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--secs", type=float, default=6.0)
    a = ap.parse_args()
    sticks = Sticks()
    if a.what == "takeoff":
        post("/api/gcs/mode", {"mode": "Position"})
        time.sleep(1)
        post("/api/gcs/arm_takeoff", {"alt": 1.3})
        ok, row = wait_for(lambda s, r: r["armed"] and r["pos"] and r["pos"][2] > 1.15, 120)
        print("takeoff", ok, row["pos"], row["mode"], flush=True)
    if a.what == "yaw":
        post("/api/gcs/mode", {"mode": "Position"})
        time.sleep(1)
        s, p0, g0 = gt_pos()
        t0 = time.time()
        while time.time() - t0 < a.secs + 8:
            sticks.value = {"x": 0, "y": 0, "z": 0.5, "r": a.rate if time.time() - t0 < a.secs else 0.0}
            s, p, g = gt_pos()
            d = math.hypot(p[0] - p0[0], p[1] - p0[1]) if p and p0 else float("nan")
            print(f"{time.time() - t0:5.1f} r={sticks.value['r']:.1f} gt_dev={d:.2f} m yaw={g['yaw_enu']:.2f} "
                  f"v={[round(v, 2) for v in g['velocity_enu']]}", flush=True)
            time.sleep(0.25)
    if a.what == "land":
        post("/api/gcs/land")
        t0 = time.time()
        while time.time() - t0 < 120:
            s, p, g = gt_pos()
            insp = get("/api/gcs/inspector")
            thr = (insp.get("ATTITUDE_TARGET") or {}).get("thrust")
            srv = insp.get("SERVO_OUTPUT_RAW") or insp.get("ACTUATOR_OUTPUT_STATUS") or {}
            print(f"{time.time() - t0:5.1f} armed={g['armed']} landed={g['landed_state']} z={g['position_enu'][2]:.3f} "
                  f"gt_z={p and p[2]} thrust_sp={thr} outputs={json.dumps(srv)[:160]}", flush=True)
            if not g["armed"]:
                break
            time.sleep(2)
    sticks.stop.set()


if __name__ == "__main__":
    main()
