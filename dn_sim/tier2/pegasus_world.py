"""Build a Tier 2 world in Isaac Sim + Pegasus: a generated indoor scene, the AOS 7 EVO (or X500 / Iris) flown by
PX4 SITL, ground-truth state as StateEstimate, and the same depth-camera model as Tier 1 (ray-cast in
the scene height field at the true pose - the RGB/RTX depth path comes later).

Needs a running SimulationApp (import this module only after `SimulationApp(...)`).

    world, vehicle = make_world(scene, vehicle="aos7")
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
from dn_sim.vehicle.airframe import AirframeParams, pegasus_aos7, pegasus_x500


class PegasusVehicleSpec:
    """Everything Tier 2 needs to re-parameterise Pegasus' Iris articulation as another quad, derived from a
    Tier-1 airframe preset (single source of truth): body mass / diagonal inertia, rotor positions (FLU, PX4
    motor order) and spin directions, thrust k*omega^2 with omega = esc_offset + esc_scale * u (Pegasus
    input_scaling / zero_position_armed), yaw moment km * thrust, omega_max, first-order motor lag on the
    rotor thrust, linear + quadratic body drag and angular drag, the PX4 airframe (PX4_SIM_MODEL)."""

    def __init__(self, af: AirframeParams, px4_model: str):
        self.airframe = af
        self.px4_model = px4_model
        self.mass, self.inertia = af.mass, tuple(af.inertia)
        self.rotor_xy, self.rotor_dir = tuple(af.rotor_xy), tuple(af.rotor_dir)
        self.k, self.km, self.omega_max = af.motor_constant, af.moment_constant, af.max_rot_velocity
        self.esc_scale, self.esc_offset = af.esc_omega_scale, af.esc_omega_offset
        self.motor_tau_up, self.motor_tau_down = af.motor_tau_up, af.motor_tau_down
        self.drag_linear, self.drag_quadratic = tuple(af.drag_linear), tuple(af.drag_quadratic)
        self.angular_drag = tuple(af.angular_drag)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "airframe"}


# 'x500' = PX4 Gazebo x500 model.sdf on airframe 22001_dn_x500 (ESC map 150 + 850 u like SIM_GZ_EC_MIN/MAX),
# no motor lag / drag (as validated in ADR 0005); 'aos7' = the AOS 7 EVO (ADR 0009) on airframe 22002_dn_aos7.
VEHICLES = {"x500": lambda: PegasusVehicleSpec(pegasus_x500(), "dn_x500"),
            "aos7": lambda: PegasusVehicleSpec(pegasus_aos7(), "dn_aos7")}
DEFAULT_VEHICLE = "aos7"


VISUAL_OMEGA_FRACTION = 0.25     # cap the rotor-visual spin at this fraction of omega_max; see
                                 # ParamMultirotor.handle_propeller_visual


class ParamMultirotor(Multirotor):
    """Pegasus' Iris articulation re-parameterised from a PegasusVehicleSpec: body mass/inertia overwritten
    (set_vehicle_mass), rotor thrusts (with motor lag) applied on the body at the spec's rotor positions, yaw
    moment and drag computed here (the Iris rotor links only stay as visuals).

    `crashed` (set by the caller, e.g. on a wall/prop strike detected from ground truth) permanently cuts
    rotor thrust and torque: the airframe is destroyed and just falls/tumbles under gravity and contacts
    from then on, instead of continuing to fly (or being pushed back out of the wall every step, which looks
    like a bounce)."""

    def __init__(self, *a, spec: PegasusVehicleSpec, **kw):
        self.spec = spec
        self._f = np.zeros(len(spec.rotor_xy))
        self.crashed = False
        super().__init__(*a, **kw)

    def handle_propeller_visual(self, rotor_number, force: float, articulation):
        """Spin the rotor joint at an angular velocity that scales with the commanded thrust (omega =
        sqrt(force / k)), instead of Pegasus' fixed 5/100 rad/s placeholder - which was far below a real
        prop's few-thousand-RPM range and read as "way too slow" in rendered video.

        Capped well below the physical omega_max (VISUAL_OMEGA_FRACTION): `set_dof_velocity` drives this
        through the articulation's real physics joint (it is a PhysX rigid body, not a pure render-only
        transform), and the full ~1000-2600 rad/s rotor speed fed into it destabilised flight (one motor's
        joint visibly lagging, PX4 fighting to hold attitude) - the joint's own (tiny but nonzero) mass/
        inertia couples back into the airframe at that speed. A quarter of omega_max is still a few hundred
        rad/s - clearly spinning, nowhere near the old placeholder - without perturbing the rigid body."""
        sp = self.spec
        omega = min((force / sp.k) ** 0.5, VISUAL_OMEGA_FRACTION * sp.omega_max) if force > 0.0 else 0.0
        joint = self.get_dc_interface().find_articulation_dof(articulation, "joint" + str(rotor_number))
        self.get_dc_interface().set_dof_velocity(joint, omega * self._thrusters.rot_dir[rotor_number])

    def update(self, dt: float):
        import carb
        sp = self.spec
        articulation = self.get_dc_interface().get_articulation(self._stage_prefix)
        if self.crashed:
            self._f[:] = 0.0
            for i in range(len(sp.rotor_xy)):
                self.handle_propeller_visual(i, 0.0, articulation)
            for backend in self._backends:
                backend.update(dt)
            return
        ref = self._backends[0].input_reference() if len(self._backends) != 0 else [0.0] * 4
        self._thrusters.set_input_reference(ref)
        forces_z, _, _ = self._thrusters.update(self._state, dt)       # k * clamp(omega)^2
        f_cmd = np.asarray(forces_z, dtype=float)
        tau = np.where(f_cmd > self._f, sp.motor_tau_up, sp.motor_tau_down)
        self._f = self._f + (f_cmd - self._f) * np.minimum(1.0, dt / np.maximum(tau, 1e-6))
        rb = self.get_dc_interface().get_rigid_body(self._stage_prefix + "/body")
        for i, (x, y) in enumerate(sp.rotor_xy):
            self.get_dc_interface().apply_body_force(rb, carb._carb.Float3([0.0, 0.0, float(self._f[i])]),
                                                     carb._carb.Float3([x, y, 0.0]), False)
            self.handle_propeller_visual(i, float(self._f[i]), articulation)
        w = np.asarray(self._state.angular_velocity, dtype=float)
        yaw = float(-np.dot(np.asarray(sp.rotor_dir), self._f) * sp.km)   # CCW rotor (+1) -> CW reaction
        self.apply_torque((np.array([0.0, 0.0, yaw]) - np.asarray(sp.angular_drag) * w).tolist(), "/body")
        v = np.asarray(self._state.linear_body_velocity, dtype=float)
        drag = -(np.asarray(sp.drag_linear) * v + np.asarray(sp.drag_quadratic) * np.abs(v) * v)
        self.apply_force(drag.tolist(), body_part="/body")
        for backend in self._backends:
            backend.update(dt)


ROTOR_LINK_MASS = 1e-4          # kg: Iris rotor links are visual only (thrust is applied on the body).
                                 # Lowered another 10x from the original 1e-3: at the realistic spin
                                 # speed handle_propeller_visual now drives through the joint (see
                                 # VISUAL_OMEGA_FRACTION), even this "visual only" link's own mass/inertia
                                 # measurably coupled back into the airframe through the articulation.
ROTOR_LINK_INERTIA = 1e-9       # kg m^2 (diagonal); same reason, lowered another 100x from 1e-7


def set_vehicle_mass(vehicle: Multirotor, spec: PegasusVehicleSpec) -> dict:
    """Make the articulation's total mass / inertia equal to the spec. The Iris rotor links are articulation
    links without a MassAPI, so PhysX gives them a mass from their geometry (~20 g each at ~0.25 m: that
    doubled the AOS 7's roll/yaw inertia in the first gate run). They get an explicit 1 g mass, and the body
    mass / inertia are reduced by the rotor links' mass and parallel-axis contribution about the body origin.
    Returns what was set."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    body, rotors = None, []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(vehicle._stage_prefix)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.MassAPI):
            if str(prim.GetPath()).endswith("/body"):
                body = prim
            else:
                rotors.append(prim)
    inv = cache.GetLocalToWorldTransform(body).GetInverse()
    rotor_mass, d_inertia, links = 0.0, np.zeros(3), []
    for r in rotors:
        api = UsdPhysics.MassAPI.Apply(r)
        api.CreateMassAttr().Set(ROTOR_LINK_MASS)
        api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(ROTOR_LINK_INERTIA, ROTOR_LINK_INERTIA, ROTOR_LINK_INERTIA))
        p = np.array(inv.Transform(cache.GetLocalToWorldTransform(r).ExtractTranslation()))
        rotor_mass += ROTOR_LINK_MASS
        d_inertia += ROTOR_LINK_MASS * np.array([p[1] ** 2 + p[2] ** 2, p[0] ** 2 + p[2] ** 2, p[0] ** 2 + p[1] ** 2]) \
            + ROTOR_LINK_INERTIA
        links.append({"path": str(r.GetPath()), "pos_body": p.tolist()})
    inertia = np.array(spec.inertia) - d_inertia
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr().Set(spec.mass - rotor_mass)
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, inertia)))
    return {"body_mass": spec.mass - rotor_mass, "body_inertia": inertia.tolist(), "rotor_mass": rotor_mass,
            "rotor_inertia_contribution": d_inertia.tolist(), "rotor_links": links, "total_mass": spec.mass,
            "total_inertia": list(spec.inertia)}


def physx_mass_report(vehicle: Multirotor) -> list[dict]:
    """Mass / principal moments of every articulation link as PhysX sees them (call after a few steps)."""
    dc = vehicle.get_dc_interface()
    art = dc.get_articulation(vehicle._stage_prefix)
    out = []
    for i in range(dc.get_articulation_body_count(art)):
        b = dc.get_articulation_body(art, i)
        pr = dc.get_rigid_body_properties(b)
        out.append({"name": dc.get_rigid_body_name(b), "mass": float(pr.mass),
                    "moment": [float(pr.moment.x), float(pr.moment.y), float(pr.moment.z)]})
    return out


def spawn_vehicle(name: str, stage_path: str, vehicle_id: int, position, yaw: float, *, px4_dir: str,
                  px4_autolaunch: bool = True):
    """Spawn 'iris' (Pegasus as shipped) or a PegasusVehicleSpec preset ('x500', 'aos7') flown by PX4 SITL
    instance `vehicle_id`. Returns (vehicle, mass_info or None)."""
    cfg = MultirotorConfig()
    backend = {"vehicle_id": vehicle_id, "px4_autolaunch": px4_autolaunch, "px4_dir": px4_dir,
               "px4_vehicle_model": "gazebo-classic_iris"}
    quat = Rotation.from_euler("XYZ", [0.0, 0.0, yaw]).as_quat()
    if name == "iris":
        cfg.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig(backend))]
        return Multirotor(stage_path, ROBOTS["Iris"], vehicle_id, list(position), quat, config=cfg), None
    if name not in VEHICLES:
        raise ValueError(f"unknown vehicle {name!r}; choose iris or one of {sorted(VEHICLES)}")
    sp = VEHICLES[name]()
    n = len(sp.rotor_xy)
    backend.update({"px4_vehicle_model": sp.px4_model, "input_scaling": [sp.esc_scale] * n,
                    "zero_position_armed": [sp.esc_offset] * n})
    cfg.thrust_curve = QuadraticThrustCurve({
        "rotor_constant": [sp.k] * n, "rolling_moment_coefficient": [sp.k * sp.km] * n,
        "rot_dir": [-int(d) for d in sp.rotor_dir], "max_rotor_velocity": [sp.omega_max] * n})
    cfg.drag = LinearDrag([0.0, 0.0, 0.0])                          # drag is applied by ParamMultirotor
    cfg.backends = [PX4MavlinkBackend(PX4MavlinkBackendConfig(backend))]
    v = ParamMultirotor(stage_path, ROBOTS["Iris"], vehicle_id, list(position), quat, config=cfg, spec=sp)
    return v, set_vehicle_mass(v, sp)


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


def make_world(scene=None, vehicle: str = DEFAULT_VEHICLE, *, px4_dir: str | None = None, vehicle_id: int = 0,
               start=None, start_yaw: float | None = None, px4_autolaunch: bool = True):
    """Create the Pegasus world, load `scene` (dn_sim.scenes.indoor.Scene; None = empty ground) and spawn
    `vehicle` ('aos7' default, 'x500', 'iris') at the scene start (or `start`). Returns (world, vehicle).
    PX4 instance `vehicle_id` listens on the usual SITL ports (MAVLink offboard 14540+id, GCS 14550+id;
    uXRCE-DDS client to agent udp 8888 if the airframe starts it)."""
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
    v, _ = spawn_vehicle(vehicle, f"/World/quadrotor{vehicle_id}", vehicle_id,
                         [float(start[0]), float(start[1]), 0.07], start_yaw, px4_dir=px4_dir,
                         px4_autolaunch=px4_autolaunch)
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
