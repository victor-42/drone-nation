"""Tier 1 vehicle in Isaac Lab: a PhysX rigid body flown by the PX4-like controller (PLAN phase 1).

The controller, motor lag, drag and setpoint delay are exactly the torch code of
`dn_sim.vehicle.px4_like.PX4LikeQuad` (same object, same gains). Only the rigid-body integration is
replaced: every physics step we
    1. read the body state from PhysX and write it into the controller (`set_state`),
    2. run one controller substep -> body-frame force/torque (`control_substep`),
    3. apply that wrench to the PhysX body; PhysX adds gravity, contacts and integrates.
So Tier 1 (Isaac Lab) and the CPU stand-in share the controller code, and the sysID gate compares
the two integrations plus, later, PX4 SITL in Tier 2 (tools/isaac_vehicle_check.py).

Action = PX4 TrajectorySetpoint-like command, (N, 6): vx vy vz [m/s, ENU], yaw [rad], yaw_rate [rad/s],
use_yaw (1 -> track yaw, 0 -> track yaw_rate). No reward: this env is for sysID, throughput and as
the vehicle building block of the local-nav task.

Only importable inside Isaac Sim's python (needs isaaclab); start the app first (AppLauncher).
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from dn_sim.vehicle.airframe import VehicleConfig
from dn_sim.vehicle.px4_like import PX4LikeQuad

_AF = VehicleConfig().airframe
# visual/collision box roughly the default vehicle's footprint (AOS 7 EVO: 293 mm motor diagonal + 7" props
# -> radius 0.24 m; the square inscribed in that circle is ~0.34 m)
_BODY_SIZE = (round(2 * _AF.radius / 2 ** 0.5, 3), round(2 * _AF.radius / 2 ** 0.5, 3), 0.10)


@configclass
class DNQuadEnvCfg(DirectRLEnvCfg):
    # control step 0.02 s = 10 physics steps of 2 ms (vehicle.physics_dt); the local-nav task uses 25
    decimation: int = 10
    episode_length_s: float = 60.0
    action_space: int = 6
    observation_space: int = 13
    state_space: int = 0
    start_height: float = 1.5
    sim: SimulationCfg = SimulationCfg(dt=0.002, render_interval=10)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=64, env_spacing=4.0, replicate_physics=True)
    quad: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Quad",
        spawn=sim_utils.CuboidCfg(
            size=_BODY_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.0, angular_damping=0.0,      # drag is modelled by the controller code
                max_depenetration_velocity=1.0, disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=_AF.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 0.9)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.5)),
    )


class DNQuadEnv(DirectRLEnv):
    cfg: DNQuadEnvCfg

    def __init__(self, cfg: DNQuadEnvCfg, vehicle: VehicleConfig | None = None, render_mode: str | None = None,
                 **kwargs):
        self.vehicle_cfg = vehicle or VehicleConfig()
        super().__init__(cfg, render_mode, **kwargs)
        vc = self.vehicle_cfg
        assert abs(self.physics_dt - vc.physics_dt) < 1e-9, "Isaac physics dt must equal vehicle.physics_dt"
        self.ctrl = PX4LikeQuad(vc, self.num_envs, device=self.device)
        self.cmd = self.ctrl.make_command(torch.zeros(self.num_envs, 3, device=self.device))
        self._write_mass_properties(torch.arange(self.num_envs))
        self._reset_controller(torch.arange(self.num_envs, device=self.device))

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.quad = RigidObject(self.cfg.quad)
        self.scene.rigid_objects["quad"] = self.quad
        sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    def _write_mass_properties(self, ids: torch.Tensor):
        """PhysX body gets the controller's (possibly randomised) true mass and diagonal inertia."""
        view = self.quad.root_physx_view
        idx = ids.cpu()
        masses = view.get_masses().clone()
        masses.view(masses.shape[0], -1)[idx, 0] = self.ctrl.mass[ids].cpu()
        view.set_masses(masses, idx)
        inert = view.get_inertias().clone()
        flat = inert.view(inert.shape[0], -1)
        flat[idx] = 0.0
        diag = self.ctrl.inertia[ids].cpu()
        flat[idx, 0], flat[idx, 4], flat[idx, 8] = diag[:, 0], diag[:, 1], diag[:, 2]
        view.set_inertias(inert, idx)

    # ------------------------------------------------------------------ control
    def _pre_physics_step(self, actions: torch.Tensor):
        self.cmd = actions.to(self.device, torch.float32).clone()

    def _sync_controller(self):
        d = self.quad.data
        pos = d.root_pos_w - self.scene.env_origins
        self.ctrl.set_state(pos, d.root_lin_vel_w, d.root_quat_w, d.root_ang_vel_b)

    def _apply_action(self):
        self._sync_controller()
        force_b, torque_b = self.ctrl.control_substep(self.cmd)
        self.quad.set_external_force_and_torque(force_b[:, None, :], torque_b[:, None, :])

    # ------------------------------------------------------------------ RL interface
    def _get_observations(self) -> dict:
        d = self.quad.data
        obs = torch.cat([d.root_pos_w - self.scene.env_origins, d.root_quat_w, d.root_lin_vel_w,
                         d.root_ang_vel_b], dim=-1)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.quad.data.root_pos_w[:, 2]
        crashed = (z < 0.15) | (z > 20.0)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return crashed, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.quad._ALL_INDICES
        assert env_ids is not None
        super()._reset_idx(env_ids)
        state = self.quad.data.default_root_state[env_ids].clone()
        state[:, :3] = self.scene.env_origins[env_ids]
        state[:, 2] += self.cfg.start_height
        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        state[:, 7:] = 0.0
        self.quad.write_root_state_to_sim(state, env_ids)
        if hasattr(self, "ctrl"):
            self._reset_controller(env_ids)

    def _reset_controller(self, env_ids: torch.Tensor):
        k = len(env_ids)
        pos = torch.zeros(k, 3, device=self.device)
        pos[:, 2] = self.cfg.start_height
        self.ctrl.reset(env_ids, pos=pos, yaw=torch.zeros(k, device=self.device), resample=False)
        self.cmd[env_ids] = self.ctrl.make_command(torch.zeros(self.num_envs, 3, device=self.device))[env_ids]

    # ------------------------------------------------------------------ helpers for tools
    @property
    def yaw(self) -> torch.Tensor:
        q = self.quad.data.root_quat_w
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    @property
    def lin_vel(self) -> torch.Tensor:
        return self.quad.data.root_lin_vel_w


def hover_command(n: int, device) -> torch.Tensor:
    cmd = torch.zeros(n, 6, device=device)
    cmd[:, 5] = 1.0
    return cmd


__all__ = ["DNQuadEnv", "DNQuadEnvCfg", "hover_command"]
