"""Tier 2 step responses: Pegasus Iris + PX4 SITL v1.14.3 flown in OFFBOARD with velocity setpoints.

    source $DN_STACK/env.sh
    $ISAACSIM_PYTHON -m tools.pegasus_sysid --headless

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
import math
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--max_wall_s", type=float, default=900.0)
parser.add_argument("--vehicle", choices=["iris", "x500"], default="iris")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api.world import World  # noqa: E402
from pegasus.simulator.logic.backends.px4_mavlink_backend import (  # noqa: E402
    PX4MavlinkBackend,
    PX4MavlinkBackendConfig,
)
from pegasus.simulator.logic.dynamics import LinearDrag  # noqa: E402
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface  # noqa: E402
from pegasus.simulator.logic.thrusters import QuadraticThrustCurve  # noqa: E402
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig  # noqa: E402
from pegasus.simulator.params import ROBOTS, SIMULATION_ENVIRONMENTS  # noqa: E402
from pymavlink import mavutil  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402

HOVER_Z = 1.5
SEG = 4.0                    # s per step segment
# (label, vx, vy, vz [ENU m/s], yaw_enu [rad])
SCHEDULE = [("settle", 0, 0, 0, 0.0), ("vx", 1.0, 0, 0, 0.0), ("back_x", 0, 0, 0, 0.0),
            ("vy", 0, 1.0, 0, 0.0), ("back_y", 0, 0, 0, 0.0), ("vz", 0, 0, 0.5, 0.0), ("back_z", 0, 0, 0, 0.0),
            ("yaw", 0, 0, 0, 1.0), ("end", 0, 0, 0, 1.0)]


class Offboard:
    """Minimal MAVLink offboard client (PX4 SITL instance 0 sends to udp 14540)."""

    TYPE_MASK_VEL_YAW = 0b0000_1001_1100_0111   # use vx vy vz + yaw (ignore pos, acc, yaw_rate)

    def __init__(self):
        self.m = mavutil.mavlink_connection("udpin:0.0.0.0:14540", source_system=255)
        self.heartbeat = False
        self.armed = False
        self.offboard = False
        self.last_ack = None
        self.status_text: list[str] = []

    def poll(self):
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == 1 and msg.get_srcComponent() == 1:
                if not self.heartbeat:
                    self.m.target_system, self.m.target_component = 1, 1
                self.heartbeat = True
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self.offboard = ((msg.custom_mode >> 16) & 0xFF) == 6       # PX4 main mode OFFBOARD
            elif t == "COMMAND_ACK":
                self.last_ack = (msg.command, msg.result)
            elif t == "STATUSTEXT":
                self.status_text.append(msg.text)

    def send_velocity(self, sim_t: float, v_enu, yaw_enu: float):
        vn, ve, vd = v_enu[1], v_enu[0], -v_enu[2]                  # ENU -> NED
        yaw_ned = math.atan2(math.sin(math.pi / 2 - yaw_enu), math.cos(math.pi / 2 - yaw_enu))
        self.m.mav.set_position_target_local_ned_send(
            int(sim_t * 1000) & 0xFFFFFFFF, 1, 1, mavutil.mavlink.MAV_FRAME_LOCAL_NED, self.TYPE_MASK_VEL_YAW,
            0, 0, 0, vn, ve, vd, 0, 0, 0, yaw_ned, 0)

    def command(self, cmd, *params):
        p = list(params) + [0] * (7 - len(params))
        self.m.mav.command_long_send(1, 1, cmd, 0, *p)

    def set_offboard(self):
        self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6)

    def arm(self):
        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)


# X500 = PX4 Gazebo x500 model.sdf (see dn_sim.vehicle.airframe.pegasus_x500); FLU rotor positions in the
# PX4 motor order, ESC map omega = 150 + 850 u like SIM_GZ_EC_MIN/MAX of airframe 4001_gz_x500.
X500 = {"mass": 2.0, "inertia": (0.02167, 0.02167, 0.04), "k": 8.54858e-6, "km": 0.016, "omega_max": 1000.0,
        "rotor_xy": ((0.174, -0.174), (-0.174, 0.174), (0.174, 0.174), (-0.174, -0.174)),
        "esc_scale": 850.0, "esc_offset": 150.0}


class X500Multirotor(Multirotor):
    """Pegasus' Iris articulation re-parameterised as an X500: body mass/inertia overwritten, rotor thrusts
    applied on the body at the X500 rotor positions (the Iris rotor links only stay as visuals, their
    5 g each are subtracted from the body mass)."""

    def update(self, dt: float):
        articulation = self.get_dc_interface().get_articulation(self._stage_prefix)
        if len(self._backends) != 0:
            ref = self._backends[0].input_reference()
        else:
            ref = [0.0] * 4
        self._thrusters.set_input_reference(ref)
        forces_z, _, rolling_moment = self._thrusters.update(self._state, dt)
        rb = self.get_dc_interface().get_rigid_body(self._stage_prefix + "/body")
        import carb
        for i in range(4):
            x, y = X500["rotor_xy"][i]
            self.get_dc_interface().apply_body_force(rb, carb._carb.Float3([0.0, 0.0, float(forces_z[i])]),
                                                     carb._carb.Float3([x, y, 0.0]), False)
            self.handle_propeller_visual(i, forces_z[i], articulation)
        self.apply_torque([0.0, 0.0, rolling_moment], "/body")
        self.apply_force(self._drag.update(self._state, dt), body_part="/body")
        for backend in self._backends:
            backend.update(dt)


def make_x500_mass(vehicle: Multirotor):
    from pxr import Gf, Usd, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    rotor_mass = 0.0
    body = None
    for prim in Usd.PrimRange(stage.GetPrimAtPath(vehicle._stage_prefix)):
        if prim.HasAPI(UsdPhysics.MassAPI):
            if str(prim.GetPath()).endswith("/body"):
                body = prim
            else:
                rotor_mass += UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0.0
    api = UsdPhysics.MassAPI(body)
    api.GetMassAttr().Set(X500["mass"] - rotor_mass)
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*X500["inertia"]))
    return rotor_mass


def iris_parameters(vehicle: Multirotor) -> dict:
    """Mass/inertia of all rigid bodies of the spawned Iris + Pegasus thrust/drag parameters."""
    from pxr import Usd, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    bodies = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(vehicle._stage_prefix)):
        if prim.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(prim)
            bodies[str(prim.GetPath())] = {"mass": api.GetMassAttr().Get(),
                                           "inertia": list(api.GetDiagonalInertiaAttr().Get() or [])}
    tc = vehicle._thrusters
    return {"bodies": bodies, "rotor_constant": list(tc._rotor_constant),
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
    cfg = MultirotorConfig()
    backend = {"vehicle_id": 0, "px4_autolaunch": True, "px4_dir": px4_dir, "px4_vehicle_model": "gazebo-classic_iris"}
    cls = Multirotor
    if args.vehicle == "x500":
        backend.update({"px4_vehicle_model": "dn_x500", "input_scaling": [X500["esc_scale"]] * 4,
                        "zero_position_armed": [X500["esc_offset"]] * 4})
        cfg.thrust_curve = QuadraticThrustCurve({
            "rotor_constant": [X500["k"]] * 4, "rolling_moment_coefficient": [X500["k"] * X500["km"]] * 4,
            "rot_dir": [-1, -1, 1, 1], "max_rotor_velocity": [X500["omega_max"]] * 4})
        cfg.drag = LinearDrag([0.0, 0.0, 0.0])
        cls = X500Multirotor
    cfg.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig(backend))]
    vehicle = cls("/World/quadrotor", ROBOTS["Iris"], 0, [0.0, 0.0, 0.07],
                  Rotation.from_euler("XYZ", [0.0, 0.0, 0.0]).as_quat(), config=cfg)
    if args.vehicle == "x500":
        make_x500_mass(vehicle)
    world.reset()
    physics_dt = world.get_physics_dt()
    params = iris_parameters(vehicle)

    ob = Offboard()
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
            log.append((sim_t, SCHEDULE[sched_i][0], *map(float, st.linear_velocity), float(z), float(yaw)))
        if phase in ("arming",) and step % 2500 == 0:
            print(f"[pegasus_sysid] t={sim_t:.1f} armed={ob.armed} offboard={ob.offboard} ack={ob.last_ack}",
                  flush=True)

    timeline.stop()
    report = {"physics_dt": physics_dt, "vehicle": args.vehicle, "iris": params, "phase_reached": phase, "sim_t": sim_t,
              "wall_s": time.time() - wall0, "status_text": ob.status_text[-30:],
              "schedule": SCHEDULE, "segment_s": SEG,
              "log": {"t": [r[0] for r in log], "phase": [r[1] for r in log], "vx": [r[2] for r in log],
                      "vy": [r[3] for r in log], "vz": [r[4] for r in log], "z": [r[5] for r in log],
                      "yaw": [r[6] for r in log]}}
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
