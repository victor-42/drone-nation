"""Build a Tier 2 world in Isaac Sim + Pegasus: a generated indoor scene, an X500 (or Iris) flown by
PX4 SITL, ground-truth state as StateEstimate, and the same depth-camera model as Tier 1 (ray-cast in
the scene height field at the true pose - the RGB/RTX depth path comes later).

Needs a running SimulationApp (import this module only after `SimulationApp(...)`).

    world, vehicle = make_world(scene, vehicle="x500")
    world.reset(); timeline.play()
    st = vehicle_state(vehicle, t)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api.world import World
from isaacsim.core.utils.stage import add_reference_to_stage
from pegasus.simulator.logic.backends.px4_mavlink_backend import PX4MavlinkBackend, PX4MavlinkBackendConfig
from pegasus.simulator.logic.dynamics import LinearDrag
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.thrusters import QuadraticThrustCurve
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.params import ROBOTS
from pxr import UsdLux
from scipy.spatial.transform import Rotation

from dn_core.config import REPO_ROOT
from dn_core.interfaces import StateEstimate
from dn_sim.scenes.export import build_usd_stage, scene_to_dict
from dn_sim.scenes.spawn import takeoff_position  # noqa: F401  (moved; re-exported for old imports)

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


def scene_usd(scene, out_dir: str | Path | None = None) -> Path:
    out = Path(out_dir or Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "scenes" / "usd")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"scene_{scene.seed}_{scene.split}_v3.usda"  # v2: default prim /World; v3: bear prims + semantics
    # Always rebuild and replace the cached file when its content differs: a cache keyed only on the file
    # name kept stale geometry (e.g. older bear placeholders) after export.py changed.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.usda")
    build_usd_stage(scene_to_dict(scene), tmp)
    if path.exists() and path.read_bytes() == tmp.read_bytes():
        tmp.unlink()
    else:
        os.replace(tmp, path)
    return path


def add_scene(scene, prim_path: str = "/World/DNScene"):
    """Reference the scene USD into the current Kit stage and add the demo lighting (dome + sun) and a
    safety ground plane. Used by make_world and by tools/render_bears.py (same code path as the demo)."""
    stage = omni.usd.get_context().get_stage()
    usd = scene_usd(scene)
    add_reference_to_stage(str(usd), prim_path)
    if not stage.GetPrimAtPath(f"{prim_path}/Scene/floor").IsValid():
        raise RuntimeError(f"scene USD did not load: {usd}")
    from isaacsim.core.api.objects import GroundPlane
    GroundPlane("/World/ground", size=60.0, z_position=-0.002)          # safety net below the scene floor
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(600.0)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(700.0)
    return usd


def make_world(scene=None, vehicle: str = "x500", *, px4_dir: str | None = None, vehicle_id: int = 0,
               start=None, start_yaw: float | None = None, px4_autolaunch: bool = True):
    """Create the Pegasus world, load `scene` (dn_sim.scenes.indoor.Scene; None = empty ground) and spawn
    the vehicle at the scene start (or `start`). Returns (world, vehicle). PX4 instance `vehicle_id`
    listens on the usual SITL ports (MAVLink offboard 14540+id, GCS 14550+id; uXRCE-DDS client to agent
    udp 8888 if the airframe starts it)."""
    pg = PegasusInterface()
    pg._world = World(**pg._world_settings)
    world = pg.world
    if scene is not None:
        add_scene(scene)
    else:
        from isaacsim.core.api.objects import GroundPlane
        stage = omni.usd.get_context().get_stage()
        GroundPlane("/World/ground", size=60.0, z_position=-0.002)
        UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(600.0)
        UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(700.0)
    if start is None:
        start = takeoff_position(scene) if scene is not None else (0.0, 0.0)
    if start_yaw is None:
        start_yaw = float(scene.start_yaw) if scene is not None else 0.0
    px4_dir = px4_dir or os.environ.get("PX4_ROOT", pg.px4_path)
    cfg = MultirotorConfig()
    backend = {"vehicle_id": vehicle_id, "px4_autolaunch": px4_autolaunch, "px4_dir": px4_dir,
               "px4_vehicle_model": "gazebo-classic_iris"}
    cls = Multirotor
    if vehicle == "x500":
        backend.update({"px4_vehicle_model": "dn_x500", "input_scaling": [X500["esc_scale"]] * 4,
                        "zero_position_armed": [X500["esc_offset"]] * 4})
        cfg.thrust_curve = QuadraticThrustCurve({
            "rotor_constant": [X500["k"]] * 4, "rolling_moment_coefficient": [X500["k"] * X500["km"]] * 4,
            "rot_dir": [-1, -1, 1, 1], "max_rotor_velocity": [X500["omega_max"]] * 4})
        cfg.drag = LinearDrag([0.0, 0.0, 0.0])
        cls = X500Multirotor
    elif vehicle != "iris":
        raise ValueError(vehicle)
    cfg.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig(backend))]
    v = cls(f"/World/quadrotor{vehicle_id}", ROBOTS["Iris"], vehicle_id, [float(start[0]), float(start[1]), 0.07],
            Rotation.from_euler("XYZ", [0.0, 0.0, start_yaw]).as_quat(), config=cfg)
    if vehicle == "x500":
        make_x500_mass(v)
    return world, v


def vehicle_state(vehicle: Multirotor, stamp: float) -> StateEstimate:
    """Pegasus ground truth (ENU / FLU; Pegasus quaternions are xyzw) as a StateEstimate (wxyz)."""
    st = vehicle.state
    qx, qy, qz, qw = st.attitude
    return StateEstimate(stamp=stamp, position=np.array(st.position, dtype=float),
                         velocity=np.array(st.linear_velocity, dtype=float),
                         orientation=np.array([qw, qx, qy, qz], dtype=float),
                         angular_velocity=np.array(st.angular_velocity, dtype=float))


def body_rotation(state: StateEstimate) -> np.ndarray:
    w, x, y, z = state.orientation
    return Rotation.from_quat([x, y, z, w]).as_matrix()
