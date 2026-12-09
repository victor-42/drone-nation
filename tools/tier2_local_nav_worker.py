"""Tier 2 worker: one generated scene, one controller, a chain of sub-goal legs, flown by PX4 SITL in
Pegasus (Isaac Sim). Launched by tools/tier2_eval_local_nav.py (one Isaac process per scene x controller).

    $ISAACSIM_PYTHON -m tools.tier2_local_nav_worker --headless --seed 7 --split test --policy <onnx|vfh> \\
        --legs 3 --out /path/report.json

Same pipeline as tools/tier2_smoke.py and the Tier-1 training env: depth camera = Tier-1 camera model at
the true pose -> LocalObstacleMemory -> LocalNavObsBuilder -> runtime -> velocity setpoint (MAVLink
offboard, 20 Hz decisions, setpoints streamed at 50 Hz), yaw faces the sub-goal. PX4 instance
`--vehicle_id` (default 1 -> offboard udp 14541).

Legs: from the take-off spot, each sub-goal is drawn (seeded by the scene seed, identical for every
controller) at 3-5 m path distance (inflated free space) from the previous *planned* sub-goal.
Per leg: success = within reach_radius (3D) of the sub-goal within leg_timeout_s; collision = the Tier-1
rule on the ground-truth scene height map (anything within the robot radius 0.38 m higher than the body
bottom), or altitude lost (< 0.4 m). min_clearance = horizontal distance to obstacles that block at cruise
height minus the robot radius. After a collision the remaining legs are not flown (recorded as not attempted).
After a time-out the next leg starts from wherever the vehicle is.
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
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--split", default="test")
parser.add_argument("--policy", default="vfh", help="vfh | straight_shield | <onnx path or run id>")
parser.add_argument("--legs", type=int, default=3)
parser.add_argument("--shield", action="store_true", help="policy action through the CBF shield")
parser.add_argument("--yaw", choices=["face_goal", "face_velocity"], default="face_goal",
                    help="yaw schedule (same rule as LocalNavEnv yaw modes 0 / 3)")
parser.add_argument("--leg_timeout_s", type=float, default=20.0)
parser.add_argument("--reach_radius", type=float, default=0.3)
parser.add_argument("--vehicle_id", type=int, default=1)
parser.add_argument("--takeoff_clearance", type=float, default=1.0, help="m to anything on the floor")
parser.add_argument("--max_wall_s", type=float, default=900.0)
parser.add_argument("--out", required=True)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402

from dn_core.perception.range_map import LocalObstacleMemory  # noqa: E402
from dn_core.planning.distance import DistanceField, nearest_free_cell  # noqa: E402
from dn_core.planning.envelope import FlightEnvelope  # noqa: E402
from dn_core.policy.local_nav_io import (  # noqa: E402
    BaselineRuntime,
    LocalNavObsBuilder,
    OnnxPolicyRuntime,
    ShieldedRuntime,
)
from dn_sim.scenes.indoor import IndoorSceneGenerator, split_of_seed  # noqa: E402
from dn_sim.sensors.depth import DepthCamera, DepthCameraConfig  # noqa: E402
from dn_sim.tasks.local_nav import LocalNavConfig  # noqa: E402
from dn_sim.tier2.mavlink_offboard import Offboard  # noqa: E402
from dn_sim.tier2.pegasus_world import body_rotation, make_world, takeoff_position, vehicle_state  # noqa: E402

CRUISE_Z = 1.3
BODY_HALF_HEIGHT = LocalNavConfig().body_half_height


def tier1_depth_camera_config() -> DepthCameraConfig:
    """The depth camera exactly as the Tier-1 local-nav task simulates it (same rays, range, noise)."""
    c = LocalNavConfig().camera
    return DepthCameraConfig(n_az=c.n_az, n_el=c.n_el, hfov_deg=c.hfov_deg, vfov_deg=c.vfov_deg,
                             mount_pitch_deg=c.mount_pitch_deg, min_range=c.min_range, max_range=c.max_range,
                             sigma_base=c.sigma_base, sigma_z2=c.sigma_z2, hole_prob=c.hole_prob, hole_prob_far=0.0)


def plan_legs(scene, env: FlightEnvelope, start_xy, n_legs: int, seed: int, d_range=(3.0, 5.0)):
    """Sub-goal chain along free space (identical for every controller: depends only on scene + seed)."""
    rng = np.random.default_rng([seed, 31337])
    free = env.free_mask(scene.height, scene.spec.resolution)
    cur = nearest_free_cell(free, scene.spec.world_to_cell(np.asarray(start_xy)[None])[0], 20)
    goals = []
    for _ in range(n_legs):
        f = DistanceField(free, scene.spec, cur)
        ok = np.argwhere(np.isfinite(f.dist) & (f.dist >= d_range[0]) & (f.dist <= d_range[1]))
        if len(ok) == 0:
            break
        nxt = ok[int(rng.integers(len(ok)))]
        xy = scene.spec.cell_to_world(np.array([nxt]))[0]
        goals.append({"goal": [float(xy[0]), float(xy[1]), CRUISE_Z], "path_dist": float(f.dist[tuple(nxt)])})
        cur = nxt
    return goals


def main():
    # PX4 SITL starts a uXRCE-DDS client to udp 8888 (the demo's agent); point ours to an unused port
    os.environ["PX4_UXRCE_DDS_PORT"] = str(8890 + args.vehicle_id)
    scene = IndoorSceneGenerator().generate(args.seed)
    assert split_of_seed(args.seed) == args.split, f"seed {args.seed} is not in split {args.split}"
    env = FlightEnvelope()
    start_xy = takeoff_position(scene, radius=args.takeoff_clearance)
    legs = plan_legs(scene, env, start_xy, args.legs, args.seed)
    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(~env.blocking(scene.height)) * scene.spec.resolution

    def clearance(p):
        """Horizontal clearance (m) to obstacles that block at cruise height, minus the robot radius."""
        ij = scene.spec.clip(scene.spec.world_to_cell(np.asarray(p[:2])[None]))[0]
        return float(edt[tuple(ij)]) - env.robot_radius

    res = scene.spec.resolution
    rc = int(math.ceil(env.robot_radius / res))
    offs = np.array([(i, j) for i in range(-rc, rc + 1) for j in range(-rc, rc + 1)
                     if (i * res) ** 2 + (j * res) ** 2 <= env.robot_radius ** 2])

    def collides(p):
        """Tier-1 collision rule: anything within the robot radius higher than the body bottom."""
        ij = scene.spec.world_to_cell(np.asarray(p[:2])[None])[0]
        cells = scene.spec.clip(ij[None] + offs)
        return bool(scene.height[cells[:, 0], cells[:, 1]].max() > p[2] - BODY_HALF_HEIGHT)

    world, vehicle = make_world(scene, "x500", vehicle_id=args.vehicle_id, start=start_xy)
    world.reset()
    dt = world.get_physics_dt()
    builder = LocalNavObsBuilder()
    if args.policy in ("vfh", "straight_shield"):
        runtime = BaselineRuntime(args.policy)
    else:
        from dn_learning.registry import find_policy
        runtime = OnnxPolicyRuntime(find_policy(args.policy))
    if args.shield:
        runtime = ShieldedRuntime(runtime)
    cam = DepthCamera(tier1_depth_camera_config())
    mem = LocalObstacleMemory(builder.schema.range_map)
    ob = Offboard(f"udpin:0.0.0.0:{14540 + args.vehicle_id}", target_system=args.vehicle_id + 1)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    wall0, step, phase, t_phase = time.time(), 0, "connect", 0.0
    v_cmd, yaw_cmd, last_send, last_sense = np.zeros(3), float(scene.start_yaw), -1.0, -1.0
    rng = np.random.default_rng(args.seed)
    results, leg_i, traj, leg_min_cl, leg_start = [], 0, [], math.inf, None
    abort = None
    while app.is_running() and time.time() - wall0 < args.max_wall_s and leg_i < len(legs):
        world.step(render=not args.headless)
        step += 1
        t = step * dt
        ob.poll()
        st = vehicle_state(vehicle, t)
        if step % int(round(5.0 / dt)) == 0:
            print(f"[tier2] t={t:.0f}s wall={time.time() - wall0:.0f}s phase={phase} leg={leg_i} "
                  f"pos={np.round(st.position, 2).tolist()} hb={ob.heartbeat} armed={ob.armed}", flush=True)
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
            if t > 60.0:
                abort = "could not arm / enter offboard"
                break
        elif phase == "climb":       # hold the take-off xy (P on position) while climbing
            hold = 0.8 * (np.asarray(start_xy) - st.position[:2])
            v_cmd = np.array([*hold, 0.8 if st.position[2] < CRUISE_Z - 0.05 else 0.0])
            if st.position[2] >= CRUISE_Z - 0.05:
                phase, t_phase = "hover", t
        elif phase == "hover":
            hold = 0.8 * (np.asarray(start_xy) - st.position[:2])
            v_cmd = np.array([*hold, 0.6 * (CRUISE_Z - st.position[2])])
            if t - t_phase > 3.0:
                phase, t_phase = "fly", t
                builder.reset()
                runtime.reset()
                leg_start, leg_min_cl, traj = st.position.copy(), math.inf, []
        if phase in ("hover", "fly") and t - last_sense >= 0.05 - 1e-9:        # 20 Hz like the Tier-1 control step
            last_sense = t
            depth = cam.capture(scene, st.position, st.yaw, stamp=t, rng=rng, body_rot=body_rotation(st))
            mem.insert(depth)
            builder.push_range(mem.range_map(st.position, st.yaw, t))
            if phase == "fly":
                goal = np.array(legs[leg_i]["goal"])
                obs = builder.build(st, goal)
                v_cmd = builder.action_to_velocity(runtime.act(obs), st.yaw)
                yaw_cmd = math.atan2(goal[1] - st.position[1], goal[0] - st.position[0])
                if args.yaw == "face_velocity" and float(np.linalg.norm(v_cmd[:2])) > 0.3:
                    yaw_cmd = math.atan2(v_cmd[1], v_cmd[0])
                traj.append([t - t_phase, *st.position.tolist(), *st.velocity.tolist()])
                cl = clearance(st.position)
                leg_min_cl = min(leg_min_cl, cl)
                crashed = collides(st.position) or st.position[2] < 0.4
                reached = np.linalg.norm(goal - st.position) < args.reach_radius
                timeout = t - t_phase > args.leg_timeout_s
                if crashed or reached or timeout:
                    tr = np.array(traj)
                    path = float(np.linalg.norm(np.diff(tr[:, 1:4], axis=0), axis=1).sum()) if len(tr) > 1 else 0.0
                    results.append({
                        "leg": leg_i, "goal": legs[leg_i]["goal"], "planned_path_dist": legs[leg_i]["path_dist"],
                        "start": leg_start.tolist(), "success": bool(reached and not crashed),
                        "collision": bool(crashed), "timeout": bool(timeout and not reached and not crashed),
                        "time_s": float(t - t_phase), "path_m": path,
                        "avg_speed": path / max(t - t_phase, 1e-6), "min_clearance": float(leg_min_cl),
                        "final_dist": float(np.linalg.norm(goal - st.position)),
                        "max_speed_xy": float(np.linalg.norm(tr[:, 4:6], axis=1).max()) if len(tr) else 0.0,
                        "traj": tr[::4].round(3).tolist()})
                    print(f"[tier2] seed {args.seed} {args.policy} leg {leg_i}: success={reached and not crashed} "
                          f"collision={crashed} t={t - t_phase:.1f}s min_clear={leg_min_cl:.2f}", flush=True)
                    leg_i += 1
                    if crashed:
                        abort = "collision"
                        break
                    # next leg starts right away from the current pose (memory and GRU state reset)
                    t_phase, leg_start, leg_min_cl, traj = t, st.position.copy(), math.inf, []
                    builder.reset()
                    runtime.reset()
                    builder.push_range(mem.range_map(st.position, st.yaw, t))
        if phase in ("prestream", "arming", "climb", "hover", "fly") and t - last_send >= 0.02 - 1e-9:
            ob.send_velocity(t, v_cmd if phase != "prestream" else (0, 0, 0), yaw_cmd)
            last_send = t
    timeline.stop()
    rep = {"seed": args.seed, "split": args.split, "policy": args.policy, "shield": args.shield, "yaw": args.yaw,
           "vehicle": "x500",
           "shield_intervention_rate": (runtime.interventions / max(1, runtime.steps)) if args.shield else None,
           "vehicle_id": args.vehicle_id, "legs_planned": legs, "legs": results, "abort": abort,
           "phase": phase, "wall_s": time.time() - wall0, "sim_s": step * dt, "status_text": ob.status_text[-20:]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, default=float))
    print(f"[tier2] done seed {args.seed} {args.policy}: {sum(r['success'] for r in results)}/{len(legs)} legs, "
          f"abort={abort} wall={rep['wall_s']:.0f}s report={args.out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
