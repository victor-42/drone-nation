"""Isaac Lab (Tier 1) local-nav task -- SCAFFOLD, NOT RUN YET (no Isaac on the dev server).

What exists and is tested on CPU: the task definition in dn_sim.tasks.local_nav
(observation/action schema, rewards, terminations, curriculum, privileged critic
inputs, risk labels), the PX4-like vehicle model (dn_sim.vehicle.px4_like, pure
torch, GPU-ready) and the scene generator + USD export (dn_sim.scenes.export).

What this module has to add inside Isaac Lab (phase 0/1 work items):
  1. Scenes: build N env copies from `scene_to_dict` (walls + furniture as cuboids,
     later real meshes from DN_ASSET_ROOT), one scene per env group.
  2. Vehicle: a rigid body with the X500 mass/inertia; each physics step apply the
     wrench produced by `PX4LikeQuad._allocate` + motor lag (i.e. run the PX4-like
     cascade in torch and write forces/torques with
     `articulation.set_external_force_and_torque`), so Tier 1 and the CPU stand-in
     share the controller code.
  3. Range sensors: one `isaaclab.sensors.RayCaster` per rig sensor with the zone-centre ray pattern of
     dn_core.sensor_rig.rig_rays (AOS 7 rig, ADR 0010; GPU ray-cast instead of RTX, PLAN §3.6),
     then the same memory/binning code as LocalNavEnv._sense (move it into a
     backend-independent helper first).
  4. Collisions: contact sensor on the body + the same height-field clearance query
     for the shaping terms.
  5. Register as gym id "DN-LocalNav-v0" and verify >= 10k env-steps/s with an empty
     task (phase 0 gate).

Keeping the scaffold importable without Isaac lets the CI check that its config
stays in sync with the CPU task (tests/test_ros_isaac.py::test_isaac_scaffold_config_consistent).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dn_sim.tasks.local_nav import LocalNavConfig

try:  # pragma: no cover - only on the Isaac machine
    import isaaclab  # noqa: F401
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg  # noqa: F401
    ISAAC_AVAILABLE = True
except ImportError:
    ISAAC_AVAILABLE = False


@dataclass
class IsaacLocalNavCfg:
    task: LocalNavConfig = field(default_factory=LocalNavConfig)
    num_envs: int = 4096
    env_spacing: float = 25.0
    physics_dt: float = 0.002            # must equal task.vehicle.physics_dt
    decimation: int = 25                 # 0.05 s control step = task.control_dt
    gym_id: str = "DN-LocalNav-v0"

    def check(self):
        assert abs(self.physics_dt - self.task.vehicle.physics_dt) < 1e-9, "physics dt mismatch with vehicle model"
        assert abs(self.physics_dt * self.decimation - self.task.control_dt) < 1e-9, "decimation mismatch"
        return True


def make_env(cfg: IsaacLocalNavCfg):  # pragma: no cover
    if not ISAAC_AVAILABLE:
        raise RuntimeError("Isaac Lab is not installed; use dn_sim.tasks.local_nav.LocalNavEnv for CPU runs")
    cfg.check()
    raise NotImplementedError("Isaac Lab backend: see module docstring, phase 0/1 work items 1-5")
