"""Room-to-room navigation test of the desktop GCS (docs/GCS.md "Room test").

Picks a start/target pair from the generated scene (GROUND TRUTH - used only to choose and to evaluate, never
sent to the drone), flies it with `dn-gcs-cli goto` (the same core code path as a click on the GCS map:
autonomy go-to over the ROS link, optionally a waypoint sequence through the door) and evaluates the
simulator ground-truth trajectory the CLI recorded from /simctl/v1/state.

    # on the PC, with the SIH demo running (ROS_DOMAIN_ID=42 tools/demo.sh --sim sih --instance 2 ... --no-gcs)
    $DN_PY -m tools.gcs_room_test --profile sih                     # pick, fly, evaluate
    $DN_PY -m tools.gcs_room_test --pick-only                       # just print the chosen start/target
    $DN_PY -m tools.gcs_room_test --report <cli report.json>        # evaluate an existing CLI report

Writes ~/dn_runs/gcs/room_test/<timestamp>/{result.json, cli_report.json, cli.log}.
Metrics (all from the simulator ground truth, scene frame):
  success          final position in the target room and within --tol (0.5 m) of the target, and the flight
                   (GCS report) completed: landed and disarmed in the target room
  min_clearance_m  min over samples of (distance from the drone centre to the nearest cell that is occupied at
                   cruise height in the GT height map) - robot radius 0.24 m; must be >= 0
  time_s, path_length_m, final_error_m
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROBOT_RADIUS = 0.24   # AOS 7 EVO footprint (FlightEnvelope.robot_radius, ADR 0008)
CRUISE_Z = 1.3


# ------------------------------------------------------------------------------------------------ geometry
@dataclass
class Plan:
    start: tuple[float, float]
    start_room: int
    target: tuple[float, float]
    target_room: int
    path_length_m: float           # shortest inflated-grid path (GT, for reference)
    target_clearance_m: float      # clearance of the target (centre distance - robot radius)
    door: dict                     # door crossed by the reference path
    waypoints: list[tuple[float, float]]   # in front of the door, door centre, behind the door, target

    def as_dict(self) -> dict:
        return {"start": list(self.start), "start_room": self.start_room, "target": list(self.target),
                "target_room": self.target_room, "path_length_m": round(self.path_length_m, 3),
                "target_clearance_m": round(self.target_clearance_m, 3), "door": self.door,
                "waypoints": [[round(a, 3), round(b, 3)] for a, b in self.waypoints]}


def blocking_at_cruise(height: np.ndarray, cruise_z: float = CRUISE_Z) -> np.ndarray:
    """Cells that are occupied at cruise height (FlightEnvelope.blocking: top above cruise_z - 0.35 m)."""
    from dn_core.planning.envelope import FlightEnvelope
    return FlightEnvelope(cruise_z=cruise_z).blocking(height)


def centre_distance_map(height: np.ndarray, resolution: float, cruise_z: float = CRUISE_Z) -> np.ndarray:
    """Distance (m) from every cell centre to the nearest cell centre occupied at cruise height."""
    from dn_core.planning.distance import clearance_map
    return clearance_map(blocking_at_cruise(height, cruise_z), resolution)


def sample_clearance(dist_map: np.ndarray, spec, xy: np.ndarray, robot_radius: float = ROBOT_RADIUS) -> np.ndarray:
    """Clearance (m) of the drone body at the points xy (N,2): centre distance - robot radius. Points outside
    the map get -robot_radius (outside the building = collision)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    ij = spec.world_to_cell(xy)
    inb = spec.in_bounds(ij)
    out = np.full(len(xy), 0.0)
    c = spec.clip(ij)
    out[inb] = dist_map[c[inb, 0], c[inb, 1]]
    return out - robot_radius


def path_length(xy) -> float:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def door_waypoints(door: dict, start_xy, target_xy, offset: float = 0.8) -> list[tuple[float, float]]:
    """In front of the door (start side), door centre, behind the door (target side), each on the door
    normal through the centre of the opening."""
    mid = 0.5 * (door["lo"] + door["hi"])
    c = door["coord"]
    if door["axis"] == "x":            # wall at x = coord, opening along y
        side = 1.0 if start_xy[0] > c else -1.0
        pts = [(c + side * offset, mid), (c, mid), (c - side * offset, mid)]
    else:                              # wall at y = coord, opening along x
        side = 1.0 if start_xy[1] > c else -1.0
        pts = [(mid, c + side * offset), (mid, c), (mid, c - side * offset)]
    return [*pts, (float(target_xy[0]), float(target_xy[1]))]


def crossed_door(scene, path_xy) -> dict | None:
    """The door whose opening the polyline crosses (first one)."""
    for d in scene.doors:
        for a, b in zip(path_xy[:-1], path_xy[1:]):
            k = 0 if d.axis == "x" else 1
            if (a[k] - d.coord) * (b[k] - d.coord) <= 0 and a[k] != b[k]:
                t = (d.coord - a[k]) / (b[k] - a[k])
                q = a[1 - k] + t * (b[1 - k] - a[1 - k])
                if d.lo <= q <= d.hi:
                    return {"axis": d.axis, "coord": float(d.coord), "lo": float(d.lo), "hi": float(d.hi),
                            "rooms": [int(r) for r in d.rooms]}
    return None


def pick_plan(scene, start_xy, *, min_clear: float = 0.8, path_range=(3.0, 7.0), prefer: float = 5.0,
              cruise_z: float = CRUISE_Z) -> Plan:
    """Target in a different room than the start, reachable through a door, with >= min_clear body
    clearance and a reference path length in path_range (closest to `prefer`)."""
    from dn_core.planning.distance import DistanceField, nearest_free_cell
    from dn_core.planning.envelope import FlightEnvelope

    spec = scene.spec
    env = FlightEnvelope(cruise_z=cruise_z)
    free = env.free_mask(scene.height, spec.resolution)
    dist = centre_distance_map(scene.height, spec.resolution, cruise_z)
    s_ij = nearest_free_cell(free, spec.world_to_cell(np.asarray(start_xy)), 10)
    if s_ij is None:
        raise RuntimeError("start is not in free space")
    field = DistanceField(free, spec, s_ij)
    start_room = scene.room_at(start_xy)
    ok = free & (dist - env.robot_radius >= min_clear) & (scene.room_id >= 0) & (scene.room_id != start_room)
    ok &= np.isfinite(field.dist) & (field.dist >= path_range[0]) & (field.dist <= path_range[1])
    ij = np.argwhere(ok)
    if len(ij) == 0:
        raise RuntimeError("no target satisfies the constraints")
    # closest to the preferred path length, then most clearance
    score = np.abs(field.dist[ij[:, 0], ij[:, 1]] - prefer) - 0.2 * dist[ij[:, 0], ij[:, 1]]
    k = int(np.argmin(score))
    t_ij = ij[k]
    target = spec.cell_to_world(t_ij)
    cells = field.path_to(t_ij)
    path = spec.cell_to_world(np.asarray(cells))
    door = crossed_door(scene, path) or {}
    wps = door_waypoints(door, start_xy, target) if door else [tuple(target)]
    return Plan(start=(float(start_xy[0]), float(start_xy[1])), start_room=int(start_room),
                target=(round(float(target[0]), 3), round(float(target[1]), 3)),
                target_room=int(scene.room_at(target)), path_length_m=float(field.dist[tuple(t_ij)]),
                target_clearance_m=float(dist[tuple(t_ij)] - env.robot_radius), door=door,
                waypoints=[(round(a, 3), round(b, 3)) for a, b in wps])


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(scene, gt: list[dict], target, target_room: int, *, tol: float = 0.5, cruise_z: float = CRUISE_Z,
             robot_radius: float = ROBOT_RADIUS, airborne_z: float = 0.3, flight_ok: bool | None = None,
             landed: bool | None = None, disarmed: bool | None = None) -> dict:
    """Metrics of a GT trajectory (list of {"t", "p": [x, y, z]} in the scene frame)."""
    if not gt:
        return {"success": False, "error": "no ground-truth samples"}
    t = np.array([s["t"] for s in gt], dtype=float)
    p = np.array([s["p"][:3] for s in gt], dtype=float)
    air = p[:, 2] > airborne_z
    dist = centre_distance_map(scene.height, scene.spec.resolution, cruise_z)
    clr = sample_clearance(dist, scene.spec, p[:, :2], robot_radius)
    k_min = int(np.argmin(clr))
    if air.any():
        i0, i1 = int(np.argmax(air)), len(air) - 1 - int(np.argmax(air[::-1]))
        flight_time = float(t[i1] - t[i0])
        flight_len = path_length(p[i0:i1 + 1, :2])
    else:
        flight_time, flight_len = 0.0, 0.0
    final = p[-1]
    final_err = float(np.hypot(final[0] - target[0], final[1] - target[1]))
    final_room = int(scene.room_at(final[:2]))
    in_room = final_room == int(target_room)
    landed_ok = (final[2] < 0.15) if landed is None else (bool(landed) and final[2] < 0.15)
    disarmed_ok = True if disarmed is None else bool(disarmed)
    success = bool(in_room and final_err <= tol and clr[k_min] >= 0.0 and landed_ok and disarmed_ok
                   and (flight_ok is None or flight_ok))
    return {
        "success": success,
        "final_position": [round(float(v), 3) for v in final],
        "final_room": final_room, "target_room": int(target_room),
        "final_error_m": round(final_err, 3),
        "min_clearance_m": round(float(clr[k_min]), 3),
        "min_clearance_at": [round(float(v), 3) for v in p[k_min]],
        "time_s": round(flight_time, 2),
        "path_length_m": round(flight_len, 3),
        "max_height_m": round(float(p[:, 2].max()), 3),
        "landed_disarmed_in_target_room": bool(in_room and landed_ok and disarmed_ok),
        "n_samples": int(len(gt)), "sample_rate_hz": round(float((len(t) - 1) / max(t[-1] - t[0], 1e-9)), 1),
        "rooms_visited": sorted({int(scene.room_at(q)) for q in p[:, :2]}),
    }


# ------------------------------------------------------------------------------------------------ main
def _scene(seed: int, split: str):
    from dn_sim.scenes.indoor import IndoorSceneGenerator
    return IndoorSceneGenerator().generate(seed, split)


def _spawn(scene):
    from dn_sim.scenes.spawn import takeoff_position
    return takeoff_position(scene)


def reset_scene(url: str, seed: int, split: str, timeout: float = 120.0) -> dict:
    """Restart the simulator on the scene (POST /simctl/v1/scene): the vehicle is back on the spawn."""
    import urllib.request

    def get(path):
        with urllib.request.urlopen(f"{url}/simctl/v1/{path}", timeout=5) as r:
            return json.loads(r.read())
    old = (get("state").get("session") or {}).get("session")
    req = urllib.request.Request(f"{url}/simctl/v1/scene", data=json.dumps({"seed": seed, "split": split}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=10).read()
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2.0)
        try:
            st = get("state")
        except OSError:
            continue
        s = st.get("session") or {}
        procs = (st.get("launcher") or {}).get("procs") or {}
        if (s.get("session") != old and s.get("ready") and st.get("gt")
                and all(p.get("running") for p in procs.values())):
            time.sleep(15.0)          # EKF2 convergence / GPS fix before the GCS connects
            return s
    raise RuntimeError("scene restart timed out")


def run_cli(args, plan: Plan, out_dir: Path) -> dict:
    pts = plan.waypoints if args.method == "waypoints" else [plan.target]
    cmd = [args.cli, "--profile", args.profile]
    if args.zenoh:
        cmd += ["--zenoh", args.zenoh]
    cmd += ["goto", "--frame", "scene", "--avoidance", args.avoidance,
            "--alt", str(args.alt), "--timeout", str(args.timeout), "--out", str(out_dir / "cli_report.json")]
    for x, y in pts:
        cmd += ["--to", f"{x:.3f},{y:.3f}"]
    print("[room_test] " + " ".join(cmd), flush=True)
    with open(out_dir / "cli.log", "w") as log:
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=log)
    rep = out_dir / "cli_report.json"
    if not rep.exists():
        raise RuntimeError(f"CLI wrote no report (exit {rc}), see {out_dir / 'cli.log'}")
    r = json.loads(rep.read_text())
    r["_exit_code"] = rc
    return r


def evaluate_report(scene, plan: Plan, report: dict, tol: float) -> dict:
    land = next((s for s in report.get("steps", []) if s.get("step") == "land"), {})
    det = land.get("detail", {})
    m = evaluate(scene, report.get("gt", []), plan.target, plan.target_room, tol=tol,
                 flight_ok=bool(report.get("ok")), landed=det.get("landed"), disarmed=det.get("disarmed"))
    m["gcs_ok"] = bool(report.get("ok"))
    if "error" in m or report.get("error"):
        m.setdefault("error", report.get("error"))
        m["goto"] = None
        return m
    m["goto"] = next((s.get("detail") for s in report.get("steps", []) if s.get("step") == "goto"), None)
    # navigation phase = Offboard (autonomy go-to) until the land command; hover = GT just before Land
    loc = report.get("local", [])
    t_off = next((s["t"] for s in loc if s.get("mode") == "Offboard"), None)
    t_land = next((s["t"] for s in loc if s.get("mode") == "Land"), None)
    gt = [s for s in report.get("gt", []) if t_land is None or s["t"] <= t_land]
    if gt:
        p = gt[-1]["p"]
        m["hover_position"] = [round(float(v), 3) for v in p]
        m["hover_error_m"] = round(float(np.hypot(p[0] - plan.target[0], p[1] - plan.target[1])), 3)
        m["nav_success"] = bool(m["hover_error_m"] <= tol and m["min_clearance_m"] >= 0
                                and m["landed_disarmed_in_target_room"] and m["gcs_ok"])
    if t_off is not None and t_land is not None:
        nav = np.array([s["p"][:2] for s in report.get("gt", []) if t_off <= s["t"] <= t_land])
        m["nav_path_length_m"] = round(path_length(nav), 3)
        if m["goto"] and m["goto"].get("reached_at_s"):
            m["nav_time_s"] = round(float(m["goto"]["reached_at_s"][-1]), 2)
    # PX4 estimate (local + spawn - home shift) vs GT: estimator error over the flight
    g = m["goto"] or {}
    sp, sh = g.get("spawn"), g.get("home_shift") or [0.0, 0.0]
    loc, gts = report.get("local", []), report.get("gt", [])
    if sp and loc and gts:
        tg = np.array([s["t"] for s in gts])
        errs = []
        for s in loc:
            k = int(np.argmin(np.abs(tg - s["t"])))
            if abs(tg[k] - s["t"]) < 0.1 and gts[k]["p"][2] > 0.3:
                e = np.array(s["p"][:2]) - np.array(sh) + np.array(sp[:2]) - np.array(gts[k]["p"][:2])
                errs.append(float(np.hypot(*e)))
        if errs:
            m["estimate_error_m"] = {"mean": round(float(np.mean(errs)), 3), "p95": round(float(np.percentile(errs, 95)), 3),
                                     "max": round(float(np.max(errs)), 3)}
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--split", default="train")
    ap.add_argument("--profile", default="sih")
    ap.add_argument("--zenoh", default=None, help="override the profile's Zenoh endpoint (e.g. tcp/127.0.0.1:7449)")
    ap.add_argument("--cli", default=str(Path(__file__).resolve().parent.parent / "gcs/target/release/dn-gcs-cli"))
    ap.add_argument("--method", choices=["direct", "waypoints"], default="direct",
                    help="direct = one autonomy go-to to the target; waypoints = door waypoints, then the target")
    ap.add_argument("--avoidance", default="vfh")
    ap.add_argument("--alt", type=float, default=CRUISE_Z)
    ap.add_argument("--timeout", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.5)
    ap.add_argument("--target", default=None, help="x,y (scene frame) instead of the automatic pick")
    ap.add_argument("--pick-only", action="store_true")
    ap.add_argument("--report", default=None, help="evaluate an existing CLI report instead of flying")
    ap.add_argument("--simctl", default="http://127.0.0.1:8080", help="sim control URL of the running demo")
    ap.add_argument("--repeat", type=int, default=1, help="fly N times (scene restart before each)")
    ap.add_argument("--no-reset", action="store_true",
                    help="do not restart the scene first (the vehicle must rest on the spawn)")
    ap.add_argument("--out-root", default=str(Path(os.environ.get("DN_RUNS_DIR", Path.home() / "dn_runs"))
                                              / "gcs" / "room_test"))
    args = ap.parse_args(argv)

    scene = _scene(args.seed, args.split)
    spawn = _spawn(scene)
    plan = pick_plan(scene, spawn)
    if args.target:
        tx, ty = (float(v) for v in args.target.split(","))
        plan.target, plan.target_room = (tx, ty), int(scene.room_at((tx, ty)))
        plan.waypoints = door_waypoints(plan.door, spawn, (tx, ty)) if plan.door else [(tx, ty)]
    print("[room_test] plan " + json.dumps(plan.as_dict()), flush=True)
    if args.pick_only:
        return 0
    runs = []
    for i in range(1 if args.report else max(1, args.repeat)):
        out_dir = Path(args.out_root) / time.strftime("%Y%m%d-%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.report:
            report = json.loads(Path(args.report).read_text())
        else:
            if not args.no_reset:
                s = reset_scene(args.simctl, args.seed, args.split)
                print(f"[room_test] run {i + 1}: scene restarted, session {s.get('session')}, spawn {s.get('spawn')}",
                      flush=True)
            try:
                report = run_cli(args, plan, out_dir)
            except RuntimeError as err:
                report = {"ok": False, "error": str(err)}
        metrics = evaluate_report(scene, plan, report, args.tol)
        result = {"seed": args.seed, "split": args.split, "method": args.method, "avoidance": args.avoidance,
                  "profile": args.profile, "plan": plan.as_dict(), "metrics": metrics,
                  "cli_report": args.report or str(out_dir / "cli_report.json"), "stamp": time.time()}
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))
        short = {k: v for k, v in metrics.items() if k != "goto"}
        print(json.dumps(short, indent=1), flush=True)
        print(f"[room_test] run {i + 1}: {'PASS' if metrics['success'] else 'FAIL'} (strict: landed within "
              f"{args.tol} m); navigation {'PASS' if metrics.get('nav_success') else 'FAIL'} (hover within "
              f"{args.tol} m, landed in the target room) -> {out_dir / 'result.json'}", flush=True)
        runs.append({"dir": str(out_dir), **short})
    if len(runs) > 1:
        summary = {"n": len(runs), "strict_pass": sum(bool(r["success"]) for r in runs),
                   "nav_pass": sum(bool(r.get("nav_success")) for r in runs), "runs": runs}
        p = Path(args.out_root) / f"summary-{time.strftime('%Y%m%d-%H%M%S')}.json"
        p.write_text(json.dumps(summary, indent=2))
        print(f"[room_test] {summary['strict_pass']}/{len(runs)} strict, {summary['nav_pass']}/{len(runs)} "
              f"navigation passes -> {p}", flush=True)
    last = runs[-1]
    return 0 if last["success"] else (2 if last.get("nav_success") else 1)


if __name__ == "__main__":
    sys.exit(main())
