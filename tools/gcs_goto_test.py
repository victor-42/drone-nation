"""Task D: plain go-to by map click, NO learned model (docs/GCS.md "Go-to test").

Flies a sequence of separate autonomy go-tos with `dn-gcs-cli goto --each` - every target is sent exactly
like one click on the GCS map (`{"op": "goto", "x", "y"}` on /dn/autonomy/command via
Session::ros_command), the next one only after the previous arrival - and evaluates every target from the
simulator ground truth (GT, /simctl/v1/state at 20 Hz; used ONLY to choose targets and to evaluate).

Scenarios (scene seed 3 train, start = spawn (4.225, 2.325) in room 2, facing +y):
  goto-d1   avoidance layer "none" (direct go-to), targets with a clear line of sight inside room 2
  goto-d2   classical avoidance ("vfh" or "straight_shield" via --avoidance), targets behind the pillar
            (straight line blocked) and through both doors into room 0 and back

    # PC, SIH demo running (ROS_DOMAIN_ID=42 tools/demo.sh --sim sih --instance 2 ... --zenoh-listen tcp/127.0.0.1:7449)
    $DN_PY -m tools.gcs_goto_test --scenario goto-d1 --zenoh tcp/127.0.0.1:7449
    $DN_PY -m tools.gcs_goto_test --scenario goto-d2 --avoidance vfh --zenoh tcp/127.0.0.1:7449
    $DN_PY -m tools.gcs_goto_test --scenario goto-d2 --check           # target geometry only (GT)
    $DN_PY -m tools.gcs_goto_test --scenario goto-d2 --report <cli_report.json>   # re-evaluate
    $DN_PY -m tools.gcs_goto_test --gui <recording dir> --gt-log <gt.jsonl> --avoidance vfh   # GUI clicks
    $DN_PY -m tools.gcs_goto_test --log-gt <gt.jsonl> --duration 300   # GT logger for GUI sessions

Per target: arrived (autonomy reached the goal: PX4 estimate within its arrive radius 0.35 m), time from
the go-to to the arrival, straight-line distance (GT start -> target), GT path length, average speed,
max stuck time (longest stretch with GT horizontal speed < 0.1 m/s before the arrival), min clearance (GT
centre distance to the nearest cell occupied at cruise height - robot radius 0.38 m), arrival error by
the estimate and by GT, hover error at the end of the hover.
Pass per target: arrived; max stuck <= 5 s; time <= path / 0.5 m/s + 5 s; with avoidance ON clearance >= 0.
Results: ~/dn_runs/gcs/task_d/<config>/<timestamp>/{result.json, cli_report.json, cli.log}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.gcs_room_test import (
    ROBOT_RADIUS,
    _scene,
    _spawn,
    centre_distance_map,
    path_length,
    reset_scene,
    sample_clearance,
)

ARRIVE_RADIUS = 0.35          # dn_demo.autonomy.AutonomyConfig.arrive_radius
MIN_SPEED = 0.5               # pass: time <= path / MIN_SPEED + TIME_SLACK
TIME_SLACK = 5.0
STUCK_SPEED = 0.1
STUCK_REPORT_S = 3.0
STUCK_FAIL_S = 5.0

# scene frame (seed 3 train). Rooms: 0 x 5.66-10.41 y 0.1-9.08, 1 x 0.1-5.56 y 4.58-9.08, 2 x 0.1-5.56 y 0.1-4.48;
# doors x=5.61 y 0.67-2.04 (2<->0), y=4.53 x 1.84-3.35 (2<->1); pillar in room 2 at x 2.4-3.05, y 1.53-2.17.
SCENARIOS = {
    # line of sight, room 2: north-west, south (behind), east along the pillar's south side, north, west,
    # east (behind), south; the last one is NOT in line of sight (straight line through the pillar) - with no
    # avoidance layer only the autonomy's global path on its own map can get around it
    "goto-d1": [(1.30, 3.50), (1.20, 1.02), (4.70, 1.02), (4.40, 3.70), (1.30, 3.40), (4.70, 3.00), (4.60, 0.95),
                (1.40, 1.90)],
    # detours: behind the pillar (west), back east behind it, through the door into room 0, behind the
    # obstacle at (8.2-8.9, 6.6-7.2) in room 0, back through the door into room 2, behind the pillar
    "goto-d2": [(1.40, 1.90), (4.50, 2.30), (7.50, 2.50), (8.60, 8.20), (4.50, 3.20), (1.50, 1.50)],
}


# ------------------------------------------------------------------------------------------------ geometry
def segment_min_clearance(dist_map, spec, a, b, step: float = 0.05, robot_radius: float = ROBOT_RADIUS) -> float:
    """Min body clearance along the straight segment a -> b (GT; < 0 = the straight line is blocked)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]
    return float(sample_clearance(dist_map, spec, pts, robot_radius).min())


def check_targets(scene, start, targets) -> list[dict]:
    dist = centre_distance_map(scene.height, scene.spec.resolution)
    out, prev = [], tuple(start)
    for i, t in enumerate(targets):
        out.append({"i": i, "from": [round(v, 3) for v in prev], "to": list(t),
                    "straight_m": round(float(np.hypot(t[0] - prev[0], t[1] - prev[1])), 2),
                    "target_clearance_m": round(float(sample_clearance(dist, scene.spec, [t])[0]), 2),
                    "line_min_clearance_m": round(segment_min_clearance(dist, scene.spec, prev, t), 2),
                    "rooms": [int(scene.room_at(prev)), int(scene.room_at(t))]})
        prev = tuple(t)
    return out


# ------------------------------------------------------------------------------------------------ metrics
def max_stuck_time(t, speed, *, thresh: float = STUCK_SPEED) -> float:
    """Longest contiguous stretch (s) with speed < thresh (samples at times t)."""
    t, speed = np.asarray(t, float), np.asarray(speed, float)
    best, start = 0.0, None
    for k in range(len(t)):
        if speed[k] < thresh:
            if start is None:
                start = t[k]
            best = max(best, t[k] - start)
        else:
            start = None
    return float(best)


def gt_speed(gt: list[dict]) -> np.ndarray:
    """Horizontal GT speed per sample: the simulator velocity if present, else finite differences."""
    if gt and all("v" in s and s["v"] is not None for s in gt):
        v = np.array([s["v"][:2] for s in gt], float)
        return np.hypot(v[:, 0], v[:, 1])
    t = np.array([s["t"] for s in gt], float)
    p = np.array([s["p"][:2] for s in gt], float)
    if len(t) < 2:
        return np.zeros(len(t))
    d = np.r_[0.0, np.hypot(*np.diff(p, axis=0).T) / np.maximum(np.diff(t), 1e-6)]
    return d


def at_time(samples: list[dict], t: float) -> dict | None:
    if not samples:
        return None
    ts = np.array([s["t"] for s in samples])
    return samples[int(np.argmin(np.abs(ts - t)))]


def target_metrics(gt: list[dict], *, target, t_sent: float, t_arrived: float | None, t_end: float,
                   dist_map=None, spec=None, avoidance: str = "vfh", est_at_arrival=None, est_at_end=None,
                   est_track: list[tuple[float, list]] | None = None) -> dict:
    """Metrics of one go-to from the GT samples ({"t", "p", "v"} in the scene frame). `est_track` = the
    vehicle's own position estimate [(t, [x, y]), ...] in the scene frame: its clearance on the GT map
    separates the autonomy's behaviour from the SIH estimator error."""
    target = np.asarray(target, float)[:2]
    t1 = t_arrived if t_arrived is not None else t_end
    seg = [s for s in gt if t_sent <= s["t"] <= t1]
    hov = [s for s in gt if t_sent <= s["t"] <= t_end]
    m: dict = {"target": [round(float(v), 3) for v in target], "arrived": t_arrived is not None}
    if len(seg) < 2:
        m["error"] = "no ground-truth samples"
        return m
    t = np.array([s["t"] for s in seg])
    p = np.array([s["p"][:2] for s in seg], float)
    m["time_s"] = round(float(t1 - t_sent), 2)
    m["straight_m"] = round(float(np.linalg.norm(target - p[0])), 3)
    m["path_m"] = round(path_length(p), 3)
    m["avg_speed_mps"] = round(m["path_m"] / max(m["time_s"], 1e-6), 3)
    m["max_stuck_s"] = round(max_stuck_time(t, gt_speed(seg)), 2)
    m["sample_rate_hz"] = round(float((len(t) - 1) / max(t[-1] - t[0], 1e-6)), 1)
    if dist_map is not None:
        ph = np.array([s["p"][:2] for s in hov], float)
        clr = sample_clearance(dist_map, spec, ph)
        k = int(np.argmin(clr))
        m["min_clearance_m"] = round(float(clr[k]), 3)
        m["min_clearance_at"] = [round(float(v), 2) for v in ph[k]]
        est = [p for t_, p in (est_track or []) if t_sent <= t_ <= t_end]
        if est:
            ce = sample_clearance(dist_map, spec, np.asarray(est, float)[:, :2])
            m["min_clearance_est_m"] = round(float(ce.min()), 3)
    if t_arrived is not None:
        g = at_time(gt, t_arrived) or seg[-1]
        m["gt_error_at_arrival_m"] = round(float(np.linalg.norm(np.asarray(g["p"][:2]) - target)), 3)
    if est_at_arrival is not None:
        m["est_error_at_arrival_m"] = round(float(np.linalg.norm(np.asarray(est_at_arrival)[:2] - target)), 3)
    g = at_time(gt, t_end) or seg[-1]
    m["gt_hover_error_m"] = round(float(np.linalg.norm(np.asarray(g["p"][:2]) - target)), 3)
    if est_at_end is not None:
        m["est_hover_error_m"] = round(float(np.linalg.norm(np.asarray(est_at_end)[:2] - target)), 3)
    m.update(judge(m, avoidance))
    return m


def judge(m: dict, avoidance: str) -> dict:
    """Pass criteria of Task D."""
    why = []
    if not m.get("arrived"):
        why.append("not arrived")
    if m.get("max_stuck_s", 0.0) > STUCK_FAIL_S:
        why.append(f"stuck {m['max_stuck_s']} s > {STUCK_FAIL_S} s")
    if "time_s" in m and "path_m" in m and m["time_s"] > m["path_m"] / MIN_SPEED + TIME_SLACK:
        why.append(f"slow: {m['time_s']} s > path/{MIN_SPEED} + {TIME_SLACK} = "
                   f"{m['path_m'] / MIN_SPEED + TIME_SLACK:.1f} s")
    if avoidance != "none" and m.get("min_clearance_m", 0.0) < 0.0:
        why.append(f"collision: clearance {m['min_clearance_m']} m")
    return {"pass": not why, "fail_reasons": why,
            "stuck_episode_gt_3s": m.get("max_stuck_s", 0.0) > STUCK_REPORT_S}


def local_to_scene(p, spawn, home_shift):
    return [p[0] - home_shift[0] + spawn[0], p[1] - home_shift[1] + spawn[1]]


def evaluate_cli_report(scene, report: dict, avoidance: str) -> dict:
    gt = report.get("gt", [])
    loc = report.get("local", [])
    g = next((s.get("detail") for s in report.get("steps", []) if s.get("step") == "goto"), None) or {}
    spawn, shift = g.get("spawn") or [0, 0], g.get("home_shift") or [0, 0]
    dist = centre_distance_map(scene.height, scene.spec.resolution)
    est_track = [(s["t"], local_to_scene(s["p"], spawn, shift)) for s in loc]
    res = []
    for tg in g.get("targets", []):
        t_arr = tg.get("t_arrived") if tg.get("outcome") == "arrived" else None
        t_end = tg.get("t_hover_end") or (t_arr or tg["t_sent"]) + 1.0
        ea, ee = at_time(loc, t_arr) if t_arr else None, at_time(loc, t_end)
        m = target_metrics(gt, target=tg["target_scene"], t_sent=tg["t_sent"], t_arrived=t_arr, t_end=t_end,
                           dist_map=dist, spec=scene.spec, avoidance=avoidance,
                           est_at_arrival=local_to_scene(ea["p"], spawn, shift) if ea else None,
                           est_at_end=local_to_scene(ee["p"], spawn, shift) if ee else None, est_track=est_track)
        s0 = at_time(gt, tg["t_sent"])
        m.update({"i": tg["i"], "outcome": tg.get("outcome"), "resends": tg.get("resends"),
                  "ack_s": None if tg.get("t_ack") is None else round(tg["t_ack"] - tg["t_sent"], 2),
                  "rooms": [int(scene.room_at(np.asarray(s0["p"][:2]))) if s0 else None,
                            int(scene.room_at(np.asarray(tg["target_scene"])))]})
        res.append(m)
    return summarize(res, report, avoidance)


def summarize(res: list[dict], report: dict | None, avoidance: str) -> dict:
    return {"avoidance": avoidance, "n_targets": len(res), "n_arrived": sum(bool(r.get("arrived")) for r in res),
            "n_pass": sum(bool(r.get("pass")) for r in res), "all_pass": bool(res) and all(r.get("pass") for r in res),
            "gcs_ok": None if report is None else bool(report.get("ok")), "targets": res}


# ------------------------------------------------------------------------------------------------ GUI sessions
def read_ros_autonomy(ros_jsonl: Path) -> list[dict]:
    out = []
    with open(ros_jsonl) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("topic", "").endswith("autonomy/status") and isinstance(r.get("json"), dict):
                out.append({"t": r["t"], **r["json"]})
    return out


def gui_gotos(statuses: list[dict], tol: float = 0.05) -> list[dict]:
    """Go-tos of a GUI session from the recorded autonomy status: a new goal appearing = one click; arrival =
    hold without goal at that goal (the autonomy's "goal reached"). Times = GCS receive times."""
    out, cur = [], None
    for s in statuses:
        goal = s.get("goal")
        if goal:
            if cur is None or cur["done"] or np.hypot(goal[0] - cur["goal"][0], goal[1] - cur["goal"][1]) > tol:
                if cur is not None and not cur["done"]:
                    cur.update(done=True, outcome="replaced")
                cur = {"goal": goal[:2], "t_ack": s["t"], "done": False}
                out.append(cur)
        elif cur is not None and not cur["done"] and s.get("behaviour") == "hold":
            hp = s.get("hold_point")
            ok = hp is not None and np.hypot(hp[0] - cur["goal"][0], hp[1] - cur["goal"][1]) <= tol
            cur.update(done=True, outcome="arrived" if ok else "gave_up", t_reached=s["t"],
                       position_at_reached=s.get("position"))
    return out


def read_tlog_home(tlog: Path):
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(str(tlog), dialect="common")
    msg = m.recv_match(type="HOME_POSITION")
    return None if msg is None else [msg.y, msg.x]


def evaluate_gui(scene, rec_dir: Path, gt_log: Path, avoidance: str, clicks: list[float] | None = None) -> dict:
    gt = [json.loads(line) for line in open(gt_log) if line.strip()]
    st = read_ros_autonomy(rec_dir / "ros.jsonl")
    home = read_tlog_home(rec_dir / "mavlink.tlog") or [0.0, 0.0]
    spawn = _spawn(scene)
    dist = centre_distance_map(scene.height, scene.spec.resolution)
    est_track = [(s["t"], local_to_scene(s["position"], spawn, home)) for s in st if s.get("position")]
    res = []
    gotos = gui_gotos(st)
    for i, gg in enumerate(gotos):
        tgt = local_to_scene(gg["goal"], spawn, home)
        # the click time (XTest) if given, else the first status showing the goal
        t_sent = gg["t_ack"]
        if clicks:
            before = [c for c in clicks if c <= gg["t_ack"] + 0.01]
            if before and gg["t_ack"] - before[-1] < 3.0:
                t_sent = before[-1]
        t_arr = gg.get("t_reached") if gg.get("outcome") == "arrived" else None
        later = [g2["t_ack"] for g2 in gotos[i + 1:]]
        t_end = min([(t_arr or t_sent) + 3.0] + later)
        pa = gg.get("position_at_reached")
        m = target_metrics(gt, target=tgt, t_sent=t_sent, t_arrived=t_arr, t_end=t_end, dist_map=dist,
                           spec=scene.spec, avoidance=avoidance,
                           est_at_arrival=local_to_scene(pa, spawn, home) if pa else None, est_track=est_track)
        m.update({"i": i, "outcome": gg.get("outcome"), "goal_local": [round(v, 3) for v in gg["goal"]],
                  "ack_s": round(gg["t_ack"] - t_sent, 2)})
        res.append(m)
    out = summarize(res, None, avoidance)
    out["home_enu"] = home
    return out


def log_gt(url: str, path: Path, duration: float, rate: float = 20.0):
    import urllib.request
    last = None
    t_end = time.time() + duration
    with open(path, "a") as f:
        while time.time() < t_end:
            try:
                with urllib.request.urlopen(f"{url}/simctl/v1/state", timeout=2) as r:
                    g = json.loads(r.read()).get("gt") or {}
                if g.get("p") is not None and g.get("t") != last:
                    last = g.get("t")
                    f.write(json.dumps({"t": time.time(), "sim_t": g.get("t"), "p": g["p"], "v": g.get("v")}) + "\n")
                    f.flush()
            except OSError:
                pass
            time.sleep(1.0 / rate)


# ------------------------------------------------------------------------------------------------ main
def run_cli(args, targets, out_dir: Path) -> dict:
    cmd = [args.cli, "--profile", args.profile]
    if args.zenoh:
        cmd += ["--zenoh", args.zenoh]
    cmd += ["goto", "--each", "--frame", "scene", "--avoidance", args.avoidance, "--alt", str(args.alt),
            "--hold-s", str(args.hold_s), "--leg-timeout", str(args.leg_timeout),
            "--out", str(out_dir / "cli_report.json")]
    for x, y in targets:
        cmd += ["--to", f"{x:.3f},{y:.3f}"]
    print("[goto_test] " + " ".join(cmd), flush=True)
    with open(out_dir / "cli.log", "w") as log:
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=log)
    rep = out_dir / "cli_report.json"
    if not rep.exists():
        raise RuntimeError(f"CLI wrote no report (exit {rc}), see {out_dir / 'cli.log'}")
    r = json.loads(rep.read_text())
    r["_exit_code"] = rc
    return r


def table(summary: dict) -> str:
    rows = ["| # | target (scene) | arrived | time s | straight m | path m | avg m/s | max stuck s | min clr GT / est m "
            "| err est / GT m | pass |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["targets"]:
        rows.append("| {} | ({:.2f}, {:.2f}) | {} | {} | {} | {} | {} | {} | {} / {} | {} / {} | {} |".format(
            r["i"] + 1, r["target"][0], r["target"][1], "yes" if r.get("arrived") else "NO", r.get("time_s"),
            r.get("straight_m"), r.get("path_m"), r.get("avg_speed_mps"), r.get("max_stuck_s"),
            r.get("min_clearance_m"), r.get("min_clearance_est_m"), r.get("est_error_at_arrival_m"),
            r.get("gt_error_at_arrival_m"),
            "PASS" if r.get("pass") else "FAIL " + "; ".join(r.get("fail_reasons", []))))
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="goto-d1")
    ap.add_argument("--avoidance", default=None, help="avoidance layer (default: none for d1, vfh for d2)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--split", default="train")
    ap.add_argument("--profile", default="sih")
    ap.add_argument("--zenoh", default=None)
    ap.add_argument("--cli", default=str(Path(__file__).resolve().parent.parent / "gcs/target/release/dn-gcs-cli"))
    ap.add_argument("--alt", type=float, default=1.3)
    ap.add_argument("--hold-s", type=float, default=3.0)
    ap.add_argument("--leg-timeout", type=float, default=60.0)
    ap.add_argument("--simctl", default="http://127.0.0.1:8080")
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--check", action="store_true", help="only print the target geometry (GT)")
    ap.add_argument("--report", default=None, help="re-evaluate an existing CLI report")
    ap.add_argument("--gui", default=None, help="evaluate a GUI recording dir (needs --gt-log)")
    ap.add_argument("--gt-log", default=None)
    ap.add_argument("--clicks", default=None, help="JSON list of click times (unix) of the GUI session")
    ap.add_argument("--log-gt", default=None, help="log GT to this jsonl file for --duration s and exit")
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--out-root", default=str(Path(os.environ.get("DN_RUNS_DIR", Path.home() / "dn_runs"))
                                              / "gcs" / "task_d"))
    args = ap.parse_args(argv)
    if args.log_gt:
        log_gt(args.simctl, Path(args.log_gt), args.duration)
        return 0
    if args.avoidance is None:
        args.avoidance = "none" if args.scenario == "goto-d1" else "vfh"
    scene = _scene(args.seed, args.split)
    spawn = _spawn(scene)
    targets = SCENARIOS[args.scenario]
    if args.gui:
        clicks = json.loads(Path(args.clicks).read_text()) if args.clicks else None
        s = evaluate_gui(scene, Path(args.gui), Path(args.gt_log), args.avoidance, clicks)
        out = Path(args.gui) / f"goto_eval_{args.avoidance}.json"
        out.write_text(json.dumps(s, indent=2))
        print(table(s))
        print(f"[goto_test] -> {out}")
        return 0 if s["all_pass"] else 1
    geo = check_targets(scene, spawn, targets)
    for g in geo:
        print("[goto_test] target " + json.dumps(g), flush=True)
    if args.check:
        return 0
    config = f"{args.scenario}-{args.avoidance}"
    out_dir = Path(args.out_root) / config / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report:
        report = json.loads(Path(args.report).read_text())
    else:
        if not args.no_reset:
            s = reset_scene(args.simctl, args.seed, args.split)
            print(f"[goto_test] scene restarted, session {s.get('session')}", flush=True)
        report = run_cli(args, targets, out_dir)
    summary = evaluate_cli_report(scene, report, args.avoidance)
    summary.update({"scenario": args.scenario, "geometry": geo, "seed": args.seed, "split": args.split,
                    "cli_report": args.report or str(out_dir / "cli_report.json")})
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2))
    print(table(summary))
    print(f"[goto_test] {config}: {summary['n_pass']}/{summary['n_targets']} pass, {summary['n_arrived']} arrived, "
          f"GCS ok {summary['gcs_ok']} -> {out_dir / 'result.json'}", flush=True)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
