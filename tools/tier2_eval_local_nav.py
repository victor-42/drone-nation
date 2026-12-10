"""Tier 2 evaluation of a local-nav policy (ONNX) and the classical baseline through PX4 SITL.

    $ISAACSIM_PYTHON -m tools.tier2_eval_local_nav --policy <run id>[:best] --baseline vfh \\
        --split test --n_scenes 20 --legs 3

For every test-split scene and every controller one headless Isaac Sim + Pegasus + PX4 SITL process
(tools/tier2_local_nav_worker.py, PX4 instance --vehicle_id, default 1) flies the same planned chain of
sub-goals. Reports per launch go to <run>/eval/tier2_<stamp>/<controller>_seed<N>.json (re-running with
--resume_dir skips launches that already have a report); the aggregate (success / collision / time-out
rates with 95% bootstrap CIs over legs, speeds, clearance, paired policy-vs-baseline difference on legs
flown by both from the planned start) is written to <run>/eval/tier2_<stamp>.json.
No Isaac import here (plain python driver).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dn_core.stats import bootstrap_ci, paired_difference_ci
from dn_sim.scenes.indoor import seeds_for_split


def _kill_px4_instance(i: int):
    """Stop a leftover PX4 SITL instance `i` (ours only - instance 0 belongs to someone else)."""
    if i == 0:
        return
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for line in out.splitlines()[1:]:
        pid, _, cmd = line.strip().partition(" ")
        if "px4" in cmd and f"-i {i}" in cmd and "tier2_eval" not in cmd:
            try:
                os.kill(int(pid), 15)
            except (ProcessLookupError, ValueError):
                pass


def aggregate(reports: dict[str, list[dict]], n_legs_planned: int) -> dict:
    out = {}
    for name, reps in reports.items():
        legs = [leg for r in reps for leg in r["legs"]]
        not_flown = sum(len(r["legs_planned"]) - len(r["legs"]) for r in reps)
        arr = {k: np.array([float(leg[k]) for leg in legs]) for k in
               ("success", "collision", "timeout", "time_s", "avg_speed", "min_clearance", "max_speed_xy")}
        ok = arr["success"] > 0.5 if legs else np.zeros(0, bool)
        # legs not flown after a collision count as failures in the 'all planned legs' success rate
        succ_all = np.concatenate([arr["success"], np.zeros(not_flown)]) if legs else np.zeros(not_flown)
        out[name] = {
            "launches": len(reps), "legs_flown": len(legs), "legs_not_flown_after_collision": not_flown,
            "aborts": [r["abort"] for r in reps if r.get("abort") and r["abort"] != "collision"],
            "success": bootstrap_ci(arr["success"]) if legs else None,
            "success_all_planned": bootstrap_ci(succ_all),
            "collision": bootstrap_ci(arr["collision"]) if legs else None,
            "timeout": bootstrap_ci(arr["timeout"]) if legs else None,
            "scene_collision_free": bootstrap_ci([float(not any(leg["collision"] for leg in r["legs"])) for r in reps]),
            "avg_speed_success": bootstrap_ci(arr["avg_speed"][ok]) if legs else None,
            "time_success_s": bootstrap_ci(arr["time_s"][ok]) if legs else None,
            "max_speed_xy": bootstrap_ci(arr["max_speed_xy"]) if legs else None,
            "min_clearance": bootstrap_ci(arr["min_clearance"]) if legs else None,
        }
    names = list(reports)
    out["paired"] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            # first leg of every scene: always flown from the same take-off hover point
            ra = {r["seed"]: r for r in reports[a]}
            rb = {r["seed"]: r for r in reports[b]}
            common = sorted(set(ra) & set(rb))

            def first(r):
                return float(r["legs"][0]["success"]) if r["legs"] else 0.0

            def scene_rate(r):
                return float(np.mean([leg["success"] for leg in r["legs"]] +
                                     [0.0] * (len(r["legs_planned"]) - len(r["legs"]))))
            out["paired"][f"{a} - {b}"] = {
                "first_leg_success": paired_difference_ci([first(ra[s]) for s in common], [first(rb[s]) for s in common]),
                "scene_success_all_planned": paired_difference_ci([scene_rate(ra[s]) for s in common],
                                                                  [scene_rate(rb[s]) for s in common]),
                "scenes": len(common)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="run id/name[:best|:latest] or .onnx path")
    ap.add_argument("--baseline", nargs="*", default=["vfh"])
    ap.add_argument("--shielded", action="store_true", help="also fly the policy behind the CBF shield")
    ap.add_argument("--yaw", choices=["face_goal", "face_velocity"], default="face_goal")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_scenes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--legs", type=int, default=3)
    ap.add_argument("--vehicle_id", type=int, default=1)
    ap.add_argument("--vehicle", choices=["aos7", "x500", "iris"], default="aos7")
    ap.add_argument("--timeout_s", type=float, default=1200.0, help="wall limit per launch")
    ap.add_argument("--resume_dir", default=None)
    ap.add_argument("--out_root", default=None, help="default: <run>/eval (or $DN_RUNS_DIR/tier2)")
    args = ap.parse_args(argv)
    from dn_learning.registry import find_policy, runs_root
    controllers: dict[str, str] = {}
    run_dir = None
    if args.policy:
        onnx = find_policy(args.policy)
        if onnx.suffix != ".onnx":
            raise SystemExit(f"{onnx} is not an ONNX export (Tier 2 runs the deployable model)")
        controllers[f"policy:{onnx.parent.parent.name}/{onnx.name}"] = str(onnx)
        if args.shielded:
            controllers[f"policy+shield:{onnx.parent.parent.name}/{onnx.name}"] = str(onnx)
        run_dir = onnx.parent.parent if onnx.parent.name == "exports" else None
    for b in args.baseline:
        controllers[b] = b
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(args.out_root) if args.out_root else (run_dir / "eval" if run_dir else runs_root() / "tier2")
    work = Path(args.resume_dir) if args.resume_dir else root / f"tier2_{stamp}"
    work.mkdir(parents=True, exist_ok=True)
    seeds = seeds_for_split(args.split, args.n_scenes, start=args.seed_start)
    py = os.environ.get("ISAACSIM_PYTHON", sys.executable)
    reports: dict[str, list[dict]] = {k: [] for k in controllers}
    t_start = time.time()
    for seed in seeds:
        for name, spec in controllers.items():
            tag = "policy" if name.startswith("policy:") else "policy_shield" if name.startswith("policy+shield:") \
                else name
            out = work / f"{tag}_seed{seed}.json"
            if not out.exists():
                _kill_px4_instance(args.vehicle_id)
                cmd = [py, "-m", "tools.tier2_local_nav_worker", "--headless", "--seed", str(seed), "--split",
                       args.split, "--policy", spec, "--legs", str(args.legs), "--vehicle_id", str(args.vehicle_id),
                       "--vehicle", args.vehicle,
                       "--out", str(out), "--yaw", args.yaw] + (["--shield"] if name.startswith("policy+shield:") else [])
                t0 = time.time()
                log = work / f"{tag}_seed{seed}.log"
                with open(log, "w") as f:
                    try:
                        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout_s, check=False)
                    except subprocess.TimeoutExpired:
                        pass
                _kill_px4_instance(args.vehicle_id)
                print(f"[tier2_eval] {name} seed {seed}: {'ok' if out.exists() else 'NO REPORT'} "
                      f"({time.time() - t0:.0f}s, total {(time.time() - t_start) / 60:.0f} min)", flush=True)
            if out.exists():
                reports[name].append(json.loads(out.read_text()))
    agg = aggregate(reports, args.legs)
    rep = {"created": stamp, "split": args.split, "seeds": seeds, "legs_per_scene": args.legs, "yaw": args.yaw,
           "vehicle": args.vehicle, "vehicle_id": args.vehicle_id,
           "controllers": controllers, "work_dir": str(work), "summary": agg,
           "wall_s": time.time() - t_start}
    path = work.parent / f"{work.name}.json"
    path.write_text(json.dumps(rep, indent=1, default=float))
    for name, s in agg.items():
        if name != "paired" and s.get("success"):
            print(f"[tier2_eval] {name}: legs {s['legs_flown']} success {s['success'][0]:.3f} "
                  f"[{s['success'][1]:.3f}, {s['success'][2]:.3f}] collision {s['collision'][0]:.3f}", flush=True)
    print(f"[tier2_eval] report: {path}", flush=True)


if __name__ == "__main__":
    main()
