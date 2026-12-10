"""Tier 2 end-to-end smoke test of the shared basis: generated scene + AOS 7 EVO (default; or X500 / Iris)
+ PX4 SITL in Pegasus,
depth (Tier-1 camera model at the true pose) -> LocalObstacleMemory -> LocalNavObsBuilder -> policy
runtime (VFH+ baseline or an ONNX policy) -> velocity setpoint over MAVLink offboard.

    $ISAACSIM_PYTHON -m tools.tier2_smoke --headless --seed 3 [--vehicle aos7] [--vehicle_id 2] [--policy latest]

Climbs to cruise height, hovers, then flies to a sub-goal ~4 m away along free space.
Writes $DN_RUNS_DIR/tier2/smoke_<time>.json (trajectory, min clearance to the scene, result).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--vehicle", choices=["aos7", "x500", "iris"], default="aos7")
parser.add_argument("--vehicle_id", type=int, default=0, help="PX4 SITL instance (offboard udp 14540+id)")
parser.add_argument("--policy", default="vfh", help="vfh | straight_shield | <onnx path or run id>")
parser.add_argument("--max_wall_s", type=float, default=600.0)
parser.add_argument("--empty", action="store_true", help="debug: no scene, start at origin")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402
from dn_core.perception.range_map import LocalObstacleMemory  # noqa: E402
from dn_core.planning.distance import DistanceField, nearest_free_cell  # noqa: E402
from dn_core.planning.envelope import FlightEnvelope  # noqa: E402
from dn_core.policy.local_nav_io import BaselineRuntime, LocalNavObsBuilder, OnnxPolicyRuntime  # noqa: E402
from dn_sim.scenes.indoor import IndoorSceneGenerator  # noqa: E402
from dn_sim.sensors.depth import DepthCamera, DepthCameraConfig  # noqa: E402
from dn_sim.tasks.local_nav import LocalNavConfig  # noqa: E402
from dn_sim.tier2.mavlink_offboard import Offboard  # noqa: E402
from dn_sim.tier2.pegasus_world import body_rotation, make_world, vehicle_state  # noqa: E402

CRUISE_Z = 1.3


def tier1_depth_camera_config() -> DepthCameraConfig:
    """The depth camera exactly as the Tier-1 local-nav task simulates it (same rays, range, noise)."""
    c = LocalNavConfig().camera
    return DepthCameraConfig(n_az=c.n_az, n_el=c.n_el, hfov_deg=c.hfov_deg, vfov_deg=c.vfov_deg,
                             mount_pitch_deg=c.mount_pitch_deg, min_range=c.min_range, max_range=c.max_range,
                             sigma_base=c.sigma_base, sigma_z2=c.sigma_z2, hole_prob=c.hole_prob, hole_prob_far=0.0)


def pick_subgoal(scene, env: FlightEnvelope, dist: float = 4.0) -> np.ndarray:
    """A free cell ~dist m (path length) from the start, so the leg is feasible."""
    free = env.free_mask(scene.height, scene.spec.resolution)
    s = nearest_free_cell(free, scene.spec.world_to_cell(scene.start_position[:2]), 10)
    f = DistanceField(free, scene.spec, s)
    d = np.where(np.isfinite(f.dist), np.abs(f.dist - dist), np.inf)
    ij = np.unravel_index(np.argmin(d), d.shape)
    xy = scene.spec.cell_to_world(np.array([ij]))[0]
    return np.array([xy[0], xy[1], CRUISE_Z])


def main():
    scene = IndoorSceneGenerator().generate(args.seed)
    env = FlightEnvelope()
    goal = pick_subgoal(scene, env)
    world, vehicle = make_world(None if args.empty else scene, args.vehicle, vehicle_id=args.vehicle_id,
                                start=(0.0, 0.0) if args.empty else None)
    world.reset()
    dt = world.get_physics_dt()
    builder = LocalNavObsBuilder()
    if args.policy in ("vfh", "straight_shield"):
        runtime = BaselineRuntime(args.policy)
    else:
        from dn_learning.registry import find_policy
        runtime = OnnxPolicyRuntime(find_policy(args.policy))
    cam = DepthCamera(tier1_depth_camera_config())
    mem = LocalObstacleMemory(builder.schema.range_map)
    ob = Offboard(url=f"udpin:0.0.0.0:{14540 + args.vehicle_id}", target_system=args.vehicle_id + 1)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    wall0, step, phase, t_phase = time.time(), 0, "connect", 0.0
    v_cmd, yaw_cmd, last_send, last_sense = np.zeros(3), float(scene.start_yaw), -1.0, -1.0
    traj, result = [], "timeout"
    rng = np.random.default_rng(0)
    while app.is_running() and time.time() - wall0 < args.max_wall_s:
        world.step(render=not args.headless)
        step += 1
        t = step * dt
        ob.poll()
        st = vehicle_state(vehicle, t)
        if phase == "connect" and ob.heartbeat and t > 15.0:
            phase, t_phase = "prestream", t
        elif phase == "prestream" and t - t_phase > 1.0:
            ob.set_offboard()
            ob.arm()
            phase, t_phase = "arming", t
        elif phase == "arming":
            if ob.armed and ob.offboard:
                phase, t_phase = "climb", t
            elif t - t_phase > 2.0:
                ob.set_offboard()
                ob.arm()
                t_phase = t
        elif phase == "climb":
            v_cmd = np.array([0.0, 0.0, 0.8 if st.position[2] < CRUISE_Z - 0.05 else 0.0])
            if st.position[2] >= CRUISE_Z - 0.05:
                phase, t_phase = "hover", t
        elif phase == "hover":
            v_cmd = np.array([0.0, 0.0, 0.6 * (CRUISE_Z - st.position[2])])
            if t - t_phase > 3.0:
                phase, t_phase = "fly", t
                builder.reset()
                runtime.reset()
        if phase in ("hover", "fly") and t - last_sense >= 0.05:          # 20 Hz like the Tier-1 control step
            last_sense = t
            depth = cam.capture(scene, st.position, st.yaw, stamp=t, rng=rng, body_rot=body_rotation(st))
            mem.insert(depth)
            builder.push_range(mem.range_map(st.position, st.yaw, t))
            if phase == "fly":
                obs = builder.build(st, goal)
                v_cmd = builder.action_to_velocity(runtime.act(obs), st.yaw)
                yaw_cmd = math.atan2(goal[1] - st.position[1], goal[0] - st.position[0])
                traj.append([t, *st.position.tolist()])
                if np.linalg.norm(goal[:2] - st.position[:2]) < 0.4:
                    result = "reached"
                    break
                if t - t_phase > 30.0:
                    result = "timeout"
                    break
        if phase in ("prestream", "arming", "climb", "hover", "fly") and t - last_send >= 0.02:
            ob.send_velocity(t, v_cmd if phase != "prestream" else (0, 0, 0), yaw_cmd)
            last_send = t
    timeline.stop()
    # ground-truth clearance along the flown path (evaluation only)
    occ = env.blocking(scene.height)
    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(~occ) * scene.spec.resolution
    tr = np.array(traj) if traj else np.zeros((0, 4))
    cl = [float(edt[tuple(scene.spec.clip(scene.spec.world_to_cell(p[None, 1:3]))[0])]) for p in tr] if len(tr) else []
    rep = {"seed": args.seed, "vehicle": args.vehicle, "vehicle_id": args.vehicle_id, "policy": args.policy, "phase": phase, "result": result,
           "goal": goal.tolist(), "start": scene.start_position.tolist(), "fly_time": float(tr[-1, 0] - tr[0, 0]) if len(tr) else None,
           "min_clearance_m": min(cl) if cl else None, "final_dist": float(np.linalg.norm(goal[:2] - tr[-1, 1:3])) if len(tr) else None,
           "traj": tr.tolist(), "status_text": ob.status_text[-20:], "wall_s": time.time() - wall0}
    out = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "tier2"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"smoke_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rep, default=float))
    print(f"[tier2_smoke] phase={phase} result={result} fly_time={rep['fly_time']} "
          f"min_clearance={rep['min_clearance_m']} final_dist={rep['final_dist']} report={path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
