"""Tier 2 step responses: Pegasus vehicle + PX4 SITL v1.14.3 flown in OFFBOARD with velocity setpoints.

    source $DN_STACK/env.sh
    $ISAACSIM_PYTHON -m tools.pegasus_sysid --headless --vehicle aos7 [--vehicle_id 2]

Vehicles: 'aos7' (AOS 7 EVO, PX4 airframe 22002_dn_aos7, ADR 0009), 'x500' (22001_dn_x500), 'iris' (Pegasus
as shipped). PX4 SITL instance `vehicle_id` (MAVLink offboard udp 14540+id, MAV_SYS_ID id+1).

Same experiment as tools/isaac_vehicle_check (Tier 1): hover at 1.5 m, then velocity steps vx/vy/vz and
a yaw step, each from hover. Commands go over MAVLink (SET_POSITION_TARGET_LOCAL_NED, NED) to the PX4
offboard port; the response is read from Pegasus' ground-truth state (ENU). The command schedule runs
on SIMULATION time (PX4 SITL is lock-stepped to the simulator), so wall-clock speed does not matter.

Also dumps the Iris' mass, inertia and rotor parameters from the USD/Pegasus config, so the Tier 1
airframe preset can be set to the same vehicle (otherwise the comparison measures airframe differences).
Writes $DN_RUNS_DIR/sysid/pegasus_sysid_<time>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--max_wall_s", type=float, default=900.0)
parser.add_argument("--vehicle", choices=["iris", "x500", "aos7"], default="aos7")
parser.add_argument("--vehicle_id", type=int, default=0, help="PX4 SITL instance")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api.world import World  # noqa: E402
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface  # noqa: E402
from pegasus.simulator.logic.vehicles.multirotor import Multirotor  # noqa: E402
from pegasus.simulator.params import SIMULATION_ENVIRONMENTS  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402
from dn_sim.tier2.mavlink_offboard import Offboard  # noqa: E402
from dn_sim.tier2.pegasus_world import physx_mass_report, spawn_vehicle  # noqa: E402

HOVER_Z = 1.5
SEG = 4.0                    # s per step segment
# (label, vx, vy, vz [ENU m/s], yaw_enu [rad])
SCHEDULE = [("settle", 0, 0, 0, 0.0), ("vx", 1.0, 0, 0, 0.0), ("back_x", 0, 0, 0, 0.0),
            ("vy", 0, 1.0, 0, 0.0), ("back_y", 0, 0, 0, 0.0), ("vz", 0, 0, 0.5, 0.0), ("back_z", 0, 0, 0, 0.0),
            ("yaw", 0, 0, 0, 1.0), ("end", 0, 0, 0, 1.0)]


def iris_parameters(vehicle: Multirotor) -> dict:
    """Mass/inertia of all rigid bodies of the spawned vehicle + Pegasus thrust/drag parameters (+ our spec)."""
    from pxr import Usd, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    bodies = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(vehicle._stage_prefix)):
        if prim.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(prim)
            bodies[str(prim.GetPath())] = {"mass": api.GetMassAttr().Get(),
                                           "inertia": list(api.GetDiagonalInertiaAttr().Get() or [])}
    tc = vehicle._thrusters
    spec = getattr(vehicle, "spec", None)
    return {"spec": spec.as_dict() if spec is not None else None,"bodies": bodies, "rotor_constant": list(tc._rotor_constant),
            "rolling_moment_coefficient": list(tc._rolling_moment_coefficient), "rot_dir": list(tc._rot_dir),
            "max_rotor_velocity": list(tc.max_rotor_velocity),
            "drag": np.diag(vehicle._drag._drag_coefficients).tolist()}


def main():
    timeline = omni.timeline.get_timeline_interface()
    pg = PegasusInterface()
    pg._world = World(**pg._world_settings)
    world = pg.world
    pg.load_environment(SIMULATION_ENVIRONMENTS["Default Environment"])
    px4_dir = os.environ.get("PX4_ROOT", pg.px4_path)
    vehicle, mass_info = spawn_vehicle(args.vehicle, "/World/quadrotor", args.vehicle_id, [0.0, 0.0, 0.07], 0.0,
                                       px4_dir=px4_dir)
    world.reset()
    physics_dt = world.get_physics_dt()
    params = iris_parameters(vehicle)
    params["mass_info"] = mass_info

    ob = Offboard(url=f"udpin:0.0.0.0:{14540 + args.vehicle_id}", target_system=args.vehicle_id + 1)
    timeline.play()
    wall0 = time.time()
    sim_t, step = 0.0, 0
    phase, phase_t0, sched_i = "connect", 0.0, 0
    log = []                       # (sim_t, phase, vx, vy, vz, z, yaw_enu)
    v_cmd, yaw_cmd = (0.0, 0.0, 0.0), 0.0
    last_send = -1.0
    while app.is_running() and time.time() - wall0 < args.max_wall_s:
        world.step(render=not args.headless)
        step += 1
        sim_t = step * physics_dt
        ob.poll()
        if step == 10:
            try:
                params["physx_links"] = physx_mass_report(vehicle)
                print("[pegasus_sysid] physx links", params["physx_links"], flush=True)
            except Exception as err:  # noqa: BLE001
                params["physx_links"] = repr(err)
        st = vehicle.state
        yaw = Rotation.from_quat(st.attitude).as_euler("ZYX")[0]
        z = st.position[2]
        # ---------------- state machine on simulation time
        if phase == "connect" and ob.heartbeat and sim_t > 15.0:          # let EKF2 converge on GPS/baro
            phase, phase_t0 = "prestream", sim_t
        elif phase == "prestream" and sim_t - phase_t0 > 1.0:             # PX4 needs setpoints before OFFBOARD
            ob.set_offboard()
            ob.arm()
            phase, phase_t0 = "arming", sim_t
        elif phase == "arming":
            if ob.armed and ob.offboard:
                phase, phase_t0 = "climb", sim_t
            elif sim_t - phase_t0 > 2.0:
                ob.set_offboard()
                ob.arm()
                phase_t0 = sim_t
        elif phase == "climb":
            v_cmd = (0.0, 0.0, 0.8 if z < HOVER_Z - 0.1 else 0.0)
            if z >= HOVER_Z - 0.1:
                phase, phase_t0, sched_i = "steps", sim_t, 0
        elif phase == "steps":
            if sim_t - phase_t0 >= SEG:
                sched_i += 1
                phase_t0 = sim_t
                if sched_i >= len(SCHEDULE):
                    break
            label, vx, vy, vz, yw = SCHEDULE[sched_i]
            v_cmd, yaw_cmd = (vx, vy, vz), yw
        if phase in ("prestream", "arming", "climb", "steps") and sim_t - last_send >= 0.02:
            ob.send_velocity(sim_t, v_cmd if phase != "prestream" else (0, 0, 0), yaw_cmd)
            last_send = sim_t
        if phase == "steps":
            ref = vehicle._backends[0].input_reference() if vehicle._backends else [0.0] * 4
            log.append((sim_t, SCHEDULE[sched_i][0], *map(float, st.linear_velocity), float(z), float(yaw),
                        [round(float(w), 5) for w in st.angular_velocity], [round(float(u), 2) for u in ref]))
        if phase in ("arming",) and step % 2500 == 0:
            print(f"[pegasus_sysid] t={sim_t:.1f} armed={ob.armed} offboard={ob.offboard} ack={ob.last_ack}",
                  flush=True)

    timeline.stop()
    report = {"physics_dt": physics_dt, "vehicle": args.vehicle, "vehicle_id": args.vehicle_id, "iris": params, "phase_reached": phase, "sim_t": sim_t,
              "wall_s": time.time() - wall0, "status_text": ob.status_text[-30:],
              "schedule": SCHEDULE, "segment_s": SEG,
              "log": {"t": [r[0] for r in log], "phase": [r[1] for r in log], "vx": [r[2] for r in log],
                      "vy": [r[3] for r in log], "vz": [r[4] for r in log], "z": [r[5] for r in log],
                      "yaw": [r[6] for r in log], "body_rates": [r[7] for r in log],
                      "rotor_omega_cmd": [r[8] for r in log]}}
    out_dir = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "sysid"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"pegasus_sysid_{args.vehicle}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, default=str))
    print(f"[pegasus_sysid] phase={phase} sim_t={sim_t:.1f} samples={len(log)} report={out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
