"""Scripted end-to-end check of a RUNNING demo (tools/demo.sh), driven only through the web GCS API - i.e.
exactly the buttons/sticks a pilot uses. Writes a timeline + verdicts to $DN_RUNS_DIR/demo/checks/.

    $DN_PY -m tools.demo_check [--url http://127.0.0.1:8080] [--steps all|takeoff,manual,offboard,...]

Steps (in order; each waits for observable effects in the telemetry and records pass/fail):
  takeoff   Arm + take off (PX4 Takeoff mode) to 1.3 m
  manual    Position mode, virtual sticks forward then yaw (MANUAL_CONTROL); the drone must move/turn
  offboard  pilot switches to Offboard -> executive MISSION; autonomy holds
  goto      autonomy go-to a free point ~3 m away (VFH+ layer); must approach it
  switch    switch the avoidance layer at runtime (straight_shield, then policy:latest if one exists)
  takeover  pilot switches to Position mid-flight -> autonomy hands over at once (executive STANDBY)
  search    Offboard again + classical search behaviour for a while (known area must grow)
  land      Land mode, wait for disarm
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--steps", default="takeoff,manual,offboard,goto,switch,takeover,search,land")
ap.add_argument("--goal", default=None, help="x,y in the PX4 local frame for the goto step (default: auto)")
ap.add_argument("--timeout-scale", type=float, default=1.0,
                help="multiply every wait timeout (sim slower than real time, e.g. a CPU-starved PC)")
args, _unknown = ap.parse_known_args()
URL = args.url
T0 = time.time()
timeline: list[dict] = []
results: list[dict] = []


def get(path):
    with urllib.request.urlopen(URL + path, timeout=10) as r:
        return json.loads(r.read())


def post(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def state():
    s = get("/api/state")
    g = s.get("gcs") or {}
    au = (s.get("autonomy") or {}).get("autonomy") or {}
    ex = (s.get("autonomy") or {}).get("executive") or {}
    row = {"t": round(time.time() - T0, 2), "mode": g.get("mode"), "armed": g.get("armed"),
           "pos": g.get("position_enu"), "vel": g.get("velocity_enu"), "yaw": g.get("yaw_enu"),
           "landed": g.get("landed_state"), "exec": ex.get("mode"), "beh": au.get("behaviour"),
           "avoid": au.get("avoidance"), "avoid_err": au.get("avoidance_error"), "goal": au.get("goal"),
           "known": au.get("known_area_m2"), "gt": (s.get("gt") or {}).get("p"), "sticks": g.get("sticks")}
    timeline.append(row)
    return s, row


def wait_for(cond, timeout, period=0.3):
    t_end = time.time() + timeout * args.timeout_scale
    while time.time() < t_end:
        s, row = state()
        if cond(s, row):
            return True, row
        time.sleep(period)
    return False, state()[1]


def record(step, ok, **info):
    results.append({"step": step, "ok": bool(ok), "t": round(time.time() - T0, 1), **info})
    print(f"[demo_check] {step}: {'PASS' if ok else 'FAIL'} {json.dumps(info, default=str)[:300]}", flush=True)


class Sticks:
    """Streams stick values over the websocket at 20 Hz (like the browser does)."""

    def __init__(self):
        self.value = {"x": 0.0, "y": 0.0, "z": 0.5, "r": 0.0}
        self.stop = threading.Event()
        threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True).start()

    async def _run(self):
        import websockets
        async with websockets.connect(URL.replace("http", "ws") + "/ws", max_size=None) as ws:
            while not self.stop.is_set():
                await ws.send(json.dumps({"type": "sticks", **self.value}))
                try:
                    await asyncio.wait_for(ws.recv(), 0.05)
                except asyncio.TimeoutError:
                    pass


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))


def pick_goal(s):
    """A free point ~3 m from the drone in the scene (operator knowledge from the map), as local coords."""
    from dn_core.planning.distance import DistanceField, nearest_free_cell
    from dn_core.planning.envelope import FlightEnvelope
    from dn_sim.scenes.indoor import IndoorSceneGenerator
    sess = s["session"]
    sc = IndoorSceneGenerator().generate(int(sess["seed"]), sess["split"])
    free = FlightEnvelope().free_mask(sc.height, sc.spec.resolution)
    o = np.asarray(sess["spawn"])
    p = np.asarray(s["gcs"]["position_enu"]) + o
    st = nearest_free_cell(free, sc.spec.world_to_cell(p[:2]), 10)
    f = DistanceField(free, sc.spec, st)
    d = np.where(np.isfinite(f.dist), np.abs(f.dist - 3.5), np.inf)
    ij = np.unravel_index(np.argmin(d), d.shape)
    xy = sc.spec.cell_to_world(np.array([ij]))[0]
    return [float(xy[0] - o[0]), float(xy[1] - o[1])]


def free_heading(s) -> float:
    """ENU yaw of the most open straight line from the drone (scene ground truth; the pilot can see it)."""
    from dn_sim.scenes.indoor import IndoorSceneGenerator
    sess = s["session"]
    sc = IndoorSceneGenerator().generate(int(sess["seed"]), sess["split"])
    p = np.asarray(s["gt"]["p"])
    best, best_d = 0.0, -1.0
    for yaw in np.linspace(-math.pi, math.pi, 72, endpoint=False):
        d = 0.0
        while d < 4.0:
            q = p[:2] + (d + 0.05) * np.array([math.cos(yaw), math.sin(yaw)])
            ij = sc.spec.world_to_cell(q[None])[0]
            if not sc.spec.in_bounds(ij):
                break
            near = sc.height[max(0, ij[0] - 10):ij[0] + 11, max(0, ij[1] - 10):ij[1] + 11]   # 0.5 m margin
            if (near > p[2] - 0.4).any():
                break
            d += 0.05
        if d > best_d:
            best, best_d = float(yaw), d
    return best


def clearance_by_mode(session) -> dict:
    """Ground-truth horizontal clearance of the drone centre to anything reaching up to its altitude
    (minus 0.15 m), per flight mode / autonomy layer. Evaluation only (uses the scene)."""
    from scipy.ndimage import distance_transform_edt

    from dn_sim.scenes.indoor import IndoorSceneGenerator
    sc = IndoorSceneGenerator().generate(int(session["seed"]), session["split"])
    out: dict[str, list[float]] = {}
    for r in timeline:
        if not r["gt"] or r["gt"][2] < 0.3:
            continue
        p = np.asarray(r["gt"])
        edt = distance_transform_edt(~(sc.height > p[2] - 0.15)) * sc.spec.resolution
        ij = sc.spec.clip(sc.spec.world_to_cell(p[None, :2]))[0]
        key = r["mode"] if r["mode"] != "Offboard" else f"Offboard/{r['avoid']}/{r['beh']}"
        out.setdefault(key, []).append(float(edt[ij[0], ij[1]]))
    return {k: {"min": min(v), "n": len(v)} for k, v in out.items()}


def main():
    steps = args.steps.split(",")
    sticks = Sticks()
    ok, row = wait_for(lambda s, r: bool(s["gcs"] and s["gcs"]["connected"]), 15)   # first heartbeat may lag
    record("connected", ok, mode=row["mode"], exec=row["exec"])
    if "takeoff" in steps:
        post("/api/gcs/mode", {"mode": "Position"})
        time.sleep(1)
        # PX4 answers TEMPORARILY_REJECTED until its estimator is ready (late on a slow sim): retry like a pilot
        t_arm = time.time() + 60 * args.timeout_scale
        while True:
            post("/api/gcs/arm_takeoff", {"alt": 1.3})
            armed, row = wait_for(lambda s, r: r["armed"], 8)
            if armed or time.time() > t_arm:
                break
        ok, row = wait_for(lambda s, r: r["armed"] and r["pos"] and r["pos"][2] > 1.1, 90)
        time.sleep(3)
        record("takeoff", ok, z=row["pos"] and row["pos"][2], mode=row["mode"])
    if "manual" in steps:
        post("/api/gcs/mode", {"mode": "Position"})
        wait_for(lambda s, r: r["mode"] == "Position", 10)
        s, r0 = state()
        target = free_heading(s)                     # like a pilot: turn towards open space, then fly
        t_end = time.time() + 20
        while time.time() < t_end:
            s, r = state()
            err = math.atan2(math.sin(target - r["yaw"]), math.cos(target - r["yaw"]))
            if abs(err) < 0.08:
                break
            sticks.value = {"x": 0.0, "y": 0.0, "z": 0.5, "r": float(np.clip(-1.2 * err, -0.6, 0.6))}
            time.sleep(0.1)
        sticks.value = {"x": 1.0, "y": 0.0, "z": 0.5, "r": 0.0}
        time.sleep(3.0)
        sticks.value = {"x": 0.0, "y": 0.0, "z": 0.5, "r": 0.0}
        ok, r1 = wait_for(lambda s, r: r["vel"] and math.hypot(*r["vel"][:2]) < 0.15, 20)
        moved = dist(r0["pos"], r1["pos"])
        turned = abs(math.atan2(math.sin(r1["yaw"] - r0["yaw"]), math.cos(r1["yaw"] - r0["yaw"])))
        record("manual", moved > 0.8, moved_m=round(moved, 2), turned_rad=round(turned, 2),
               z=r1["pos"][2], mode=r1["mode"])
    if "offboard" in steps:
        post("/api/autonomy", {"op": "engage"})
        post("/api/autonomy", {"op": "set_behaviour", "name": "hold"})
        time.sleep(1.0)
        post("/api/gcs/mode", {"mode": "Offboard"})
        ok, row = wait_for(lambda s, r: r["mode"] == "Offboard" and r["exec"] == "mission", 20)
        time.sleep(3)
        s, r2 = state()
        record("offboard", ok and r2["mode"] == "Offboard", exec=r2["exec"], beh=r2["beh"], z=r2["pos"][2])
    if "goto" in steps:
        s, r0 = state()
        goal = [float(v) for v in args.goal.split(",")] if args.goal else pick_goal(s)
        post("/api/autonomy", {"op": "set_avoidance", "id": "vfh"})
        post("/api/autonomy", {"op": "goto", "x": goal[0], "y": goal[1]})
        ok, row = wait_for(lambda s, r: r["pos"] and dist(r["pos"], goal) < 0.5, 90)
        record("goto", ok, goal=goal, final=row["pos"], dist=round(dist(row["pos"], goal), 2), beh=row["beh"],
               mode=row["mode"])
    if "switch" in steps:
        post("/api/autonomy", {"op": "set_avoidance", "id": "straight_shield"})
        ok, row = wait_for(lambda s, r: r["avoid"] == "straight_shield", 15)
        record("switch_straight_shield", ok, avoid=row["avoid"])
        mods = ((get("/api/state")["autonomy"] or {}).get("autonomy") or {}).get("modules") or []
        if any(m["kind"] == "policy" and m.get("path") for m in mods):
            post("/api/autonomy", {"op": "set_avoidance", "id": "policy:latest"})
            ok, row = wait_for(lambda s, r: r["avoid"] == "policy:latest" or (r["avoid_err"] or "").startswith("policy:latest"), 120)
            record("switch_policy_latest", row["avoid"] == "policy:latest", avoid=row["avoid"], error=row["avoid_err"])
            if row["avoid"] == "policy:latest":                 # fly a short leg with the learned policy
                s, r0 = state()
                goal = pick_goal(s)
                post("/api/autonomy", {"op": "goto", "x": goal[0], "y": goal[1]})
                ok, row = wait_for(lambda s, r: r["pos"] and dist(r["pos"], goal) < 0.5, 60)
                record("goto_policy", ok, goal=goal, final=row["pos"], dist=round(dist(row["pos"], goal), 2))
        post("/api/autonomy", {"op": "set_avoidance", "id": "vfh"})
        wait_for(lambda s, r: r["avoid"] == "vfh", 15)
    if "takeover" in steps:
        s, r0 = state()
        goal = pick_goal(s)
        post("/api/autonomy", {"op": "goto", "x": goal[0], "y": goal[1]})
        wait_for(lambda s, r: r["vel"] and math.hypot(*r["vel"][:2]) > 0.4, 20)
        t_sw = time.time()
        post("/api/gcs/mode", {"mode": "Position"})
        ok, row = wait_for(lambda s, r: r["mode"] == "Position" and r["exec"] == "standby", 10, period=0.1)
        dt_handover = time.time() - t_sw
        ok2, row2 = wait_for(lambda s, r: r["vel"] and math.hypot(*r["vel"][:2]) < 0.2, 15)
        record("takeover", ok and ok2, handover_s=round(dt_handover, 2), exec=row["exec"], mode=row["mode"],
               stopped=ok2)
    if "search" in steps:
        post("/api/autonomy", {"op": "set_behaviour", "name": "search"})
        post("/api/gcs/mode", {"mode": "Offboard"})
        wait_for(lambda s, r: r["exec"] == "mission", 15)
        s, r0 = state()
        a0 = r0["known"] or 0
        wait_for(lambda s, r: False, 75, period=0.5)          # sample the timeline while searching
        s, r1 = state()
        ev = [e["text"] for e in (s["autonomy"]["autonomy"] or {}).get("events", [])]
        record("search", (r1["known"] or 0) > a0 + 5, known_before=a0, known_after=r1["known"],
               viewpoints=sum("reached" in e for e in ev), last_events=ev[-4:])
        post("/api/autonomy", {"op": "set_behaviour", "name": "hold"})
    if "land" in steps:
        post("/api/gcs/land")
        ok, row = wait_for(lambda s, r: not r["armed"], 45)
        record("land_px4_autodisarm", ok, landed=row["landed"], z=row["pos"] and row["pos"][2])
        if not ok:              # known sim issue: PX4's land detector stays in LANDING (docs/DEMO.md)
            ok, row = wait_for(lambda s, r: r["pos"] and r["pos"][2] < 0.15 and math.hypot(*r["vel"]) < 0.15, 30)
            try:
                post("/api/gcs/touchdown_disarm")
            except urllib.error.HTTPError as err:   # 409 = not resting on the ground: record, do not crash
                print(f"[demo_check] touchdown_disarm refused: {err}", flush=True)
            ok, row = wait_for(lambda s, r: not r["armed"], 15)
            record("land_touchdown_disarm", ok, landed=row["landed"], z=row["pos"] and row["pos"][2],
                   vel=row["vel"], mode=row["mode"])
    sticks.stop.set()
    clearance = clearance_by_mode(get("/api/state")["session"])
    for k, v in clearance.items():
        print(f"[demo_check] clearance {k}: min {v['min']:.2f} m over {v['n']} samples", flush=True)
    rep = {"results": results, "timeline": timeline, "url": URL, "clearance": clearance}
    out = Path(os.environ.get("DN_RUNS_DIR", "runs")) / "demo" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"check_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rep, default=str))
    print(f"[demo_check] {sum(r['ok'] for r in results)}/{len(results)} passed -> {path}", flush=True)


if __name__ == "__main__":
    main()
