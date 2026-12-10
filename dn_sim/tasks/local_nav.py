"""Local-nav task, CPU/torch stand-in for the Isaac Lab task (PLAN §3.2, phase 3).

Vectorised over N envs in plain torch (works on CPU for dry runs and CI, on GPU
for speed). It implements the *same* observation / action schema
(dn_core.schemas.LocalNavSchema) and reward as the Isaac Lab task will, so
policies, PPO, checkpoints and evaluation can be developed and tested now and
the Isaac task only has to swap the scene/physics/sensor backend.

Task: fly from a random start to a sub-goal <= 5 m away (path distance) through
cluttered rooms and between walking people, without collisions, while the yaw
follows an externally given schedule (face goal / fixed / spinning): the sensor
heading is not the policy's to choose (PLAN §2), so the policy must use the 360
deg ego-motion-compensated range memory.

Sensing (ADR 0010): the range-sensor RIG of dn_core.sensor_rig (default: AOS 7 EVO - front Arducam ToF,
left/right/back VL53L5CX 8x8), every zone-centre ray of the policy sensors (`rig.selected()`) ray-cast each
control step from the sensor's own mount position, with per-ray min/max range, noise
sigma_base + sigma_rel*d (+ sigma_quad*d^2) and per-zone dropouts. Per-sensor frame rates are not simulated
(every sensor delivers a frame each 20 Hz step; the ToF/VL53 run at 15-30 Hz). Up/down single-point ranges
(`rig.auxiliary()`) are cast too and exposed as `extras["aux_ranges"]` / `env.aux_ranges` (PX4 height /
ceiling), never in the policy observation. `rig_preset="x500_d435"` restores the old single forward camera
(ablation).

Privileged critic inputs (never in the actor obs): true 2D ranges in 16
directions, Dijkstra cost-to-go, nearest dynamic actor state, true clearance.
Auxiliary risk targets: per-sector "obstacle within risk_dist" (HUST-style).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from dn_core.grid import GridSpec, max_pool
from dn_core.planning.distance import DistanceField, clearance_map, grid_graph
from dn_core.planning.envelope import FlightEnvelope
from dn_core.schemas import LocalNavSchema
from dn_core.sensor_rig import SensorRigConfig, mount_rotation, rig_config, rig_rays
from dn_core.voxel_world import torch_band_mask, torch_solid
from dn_sim.scenes.flat_v2 import FlatConfig, FlatSceneGenerator
from dn_sim.scenes.indoor import IndoorSceneGenerator, SceneConfig, seeds_for_split
from dn_sim.sensors.realism import SensorRealismConfig, VioDriftConfig
from dn_sim.vehicle.airframe import VehicleConfig
from dn_sim.vehicle.px4_like import PX4LikeQuad, ReducedVelocityModel
from dn_sim.vehicle.torch_math import quat_rotate, quat_to_rotmat

N_PRIV_RAYS = 16
PRIVILEGED_DIM = N_PRIV_RAYS + 1 + 5 + 1   # ranges, cost-to-go, nearest actor (rel pos, vel, dist), clearance


@dataclass
class LocalNavRewardConfig:
    progress: float = 1.0
    reach: float = 10.0
    collision: float = -10.0
    soft_penetration: float = -2.0     # per metre of penetration per step (soft-collision stage)
    clearance: float = -0.5            # per metre below clearance_target
    clearance_target: float = 0.35
    smooth: float = -0.05
    time: float = -0.01
    actor_clearance: float = -1.0
    actor_clearance_target: float = 0.8


@dataclass
class LocalNavConfig:
    num_envs: int = 32
    device: str = "cpu"
    seed: int = 0
    split: str = "train"
    n_scenes: int = 8
    scene: SceneConfig = field(default_factory=lambda: SceneConfig(num_dynamic_actors=(0, 2)))
    # sim-v2 (ADR 0013): world representation and scene generator. "2p5d" + "indoor_v1" is the legacy path
    # (schema v2 checkpoints); "voxel" casts rays / checks collisions against 3D voxels (5 cm high, OR-pooled to
    # map_resolution horizontally); "flat_v2" = generated multi-room flats (dn_sim.scenes.flat_v2, `flat`).
    world: str = "2p5d"                   # 2p5d | voxel
    scene_generator: str = "indoor_v1"    # indoor_v1 | flat_v2
    flat: FlatConfig = field(default_factory=lambda: FlatConfig(num_dynamic_actors=(0, 2)))
    realism: SensorRealismConfig = field(default_factory=SensorRealismConfig)
    drift: VioDriftConfig = field(default_factory=VioDriftConfig)
    envelope: FlightEnvelope = field(default_factory=FlightEnvelope)
    schema: LocalNavSchema = field(default_factory=LocalNavSchema)
    rig: SensorRigConfig = field(default_factory=SensorRigConfig)   # range sensors (ADR 0008/0010)
    rig_preset: str = ""                  # "" = use `rig`; "aos7" | "x500_d435" (old forward camera, ablation)
    ray_step: float = 0.05                # ray-march step of the sensor model (m)
    sense_aux: bool = True                # also cast the up/down single-point ranges (env.aux_ranges)
    compile_sensing: bool = True          # CUDA: torch.compile the full-batch ray cast / clearing / binning
    reward: LocalNavRewardConfig = field(default_factory=LocalNavRewardConfig)
    vehicle_model: str = "reduced"        # reduced | px4_like
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)   # AOS 7 EVO + aos7_gains (ADR 0009)
    map_resolution: float = 0.1
    control_dt: float = 0.05              # 20 Hz policy
    episode_s: float = 20.0
    subgoal_dist: tuple[float, float] = (1.5, 5.0)
    reach_radius: float = 0.3
    z_limits: tuple[float, float] = (0.5, 2.2)
    body_half_height: float = 0.12
    collision_mode: str = "hard"          # hard | soft  (curriculum: soft first, then hard)
    yaw_mode_probs: tuple[float, float, float] = (0.5, 0.3, 0.2)   # face_goal, fixed, spin
    # fraction of episodes whose yaw follows the *commanded* velocity direction (camera looks where the
    # drone flies; goal direction below 0.3 m/s). Overrides the mode drawn from yaw_mode_probs.
    yaw_face_velocity_prob: float = 0.0
    risk_dist: float = 1.0
    reset_noise_vel: float = 0.3
    # episode pool (vectorised resets): per scene `goals_per_scene` goals with precomputed cost-to-go
    # fields and up to `start_candidates` start cells within `pool_max_dist` (path length) of each goal
    goals_per_scene: int = 32
    start_candidates: int = 256
    pool_max_dist: float = 8.0
    # curriculum weight for hard routes (phase3-aos7, ADR 0016): this fraction of sampled episodes must start
    # in another room than its goal (route through a 0.8-1.0 m door) or on a route whose widest option is
    # narrower than HARD_ROUTE_WIDTH (door or furniture gap). 0 = uniform (no extra RNG draws: plans unchanged).
    hard_route_prob: float = 0.0
    cuda_graph: bool = True               # px4_like on cuda: replay the physics sub-steps as a CUDA graph


# Config fields that may change while the env is running (curriculum stages). Everything else is
# baked into buffers at construction time and must not be overridden per stage.
RUNTIME_MUTABLE = ("collision_mode", "reward", "yaw_mode_probs", "yaw_face_velocity_prob", "subgoal_dist", "reset_noise_vel", "episode_s",
                   "reach_radius", "risk_dist", "hard_route_prob")

# a route is 'narrow' if start and goal are not connected through cells with clearance >= HARD_ROUTE_WIDTH / 2
# (same definition as the evaluation tag dn_learning.eval_local_nav.NARROW_WIDTH)
HARD_ROUTE_WIDTH = 1.0


class LocalNavEnv:
    def __init__(self, cfg: LocalNavConfig | None = None):
        # private copy: curriculum stages mutate env.cfg, never the run config that gets saved
        self.cfg = copy.deepcopy(cfg or LocalNavConfig())
        c = self.cfg
        self.n = c.num_envs
        self.device = torch.device(c.device)
        self.kw = {"device": self.device, "dtype": torch.float32}
        self.schema = c.schema
        self.rng = np.random.default_rng(c.seed)
        self.tgen = torch.Generator(device=self.device).manual_seed(c.seed)
        if c.world not in ("2p5d", "voxel") or c.scene_generator not in ("indoor_v1", "flat_v2"):
            raise ValueError(f"world={c.world!r} scene_generator={c.scene_generator!r}")
        self.voxel = c.world == "voxel"
        if c.scene_generator == "flat_v2" and not self.voxel:
            raise ValueError("flat_v2 scenes need world=voxel (overhangs, thin legs, door leaves)")
        if (self.voxel or c.realism.enabled or c.drift.enabled) and self.schema.version < 3:
            raise ValueError("sim-v2 world / sensor realism / VIO drift change the observation semantics: "
                             "use LocalNavSchema version >= 3 (schema.version=3)")
        self._build_scenes()
        self._build_episode_pool()
        self._build_rig()
        if c.vehicle_model == "px4_like":
            self.vehicle = PX4LikeQuad(c.vehicle, self.n, device=self.device, seed=c.seed)
            if c.cuda_graph:
                self.vehicle.enable_cuda_graph()
        elif c.vehicle_model == "reduced":
            self.vehicle = ReducedVelocityModel(self.n, device=self.device, seed=c.seed,
                                                tau_scale=0.3 if c.vehicle.randomization.enabled else 0.0)
        else:
            raise ValueError(c.vehicle_model)
        rm = self.schema.range_map
        # same window as LocalObstacleMemory: every frame with stamp >= now - memory_s
        self.mem_frames = int(math.floor(rm.memory_s / c.control_dt + 1e-9)) + 1
        R = self.ray_dirs.shape[0]
        self.mem_pts = torch.zeros(self.n, self.mem_frames, R, 3, **self.kw)
        self.mem_valid = torch.zeros(self.n, self.mem_frames, R, dtype=torch.bool, device=self.device)
        self.mem_idx = 0
        self.range_hist = torch.ones(self.n, self.schema.history, rm.n_el, rm.n_az, **self.kw)
        self.scene_idx = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.goal = torch.zeros(self.n, 3, **self.kw)
        self.goal_idx = torch.zeros(self.n, dtype=torch.long, device=self.device)   # into ctg_pool
        self.ep_id = torch.full((self.n,), -1, dtype=torch.long, device=self.device)  # episode-plan id
        self.ep_ctg0 = torch.zeros(self.n, **self.kw)
        self.plan: dict | None = None
        self.t = torch.zeros(self.n, **self.kw)
        self.prev_action = torch.zeros(self.n, self.schema.action_dim, **self.kw)
        self.prev_ctg = torch.zeros(self.n, **self.kw)
        self.yaw_mode = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.yaw_param = torch.zeros(self.n, **self.kw)
        self.drift_p = torch.zeros(self.n, 3, **self.kw)        # VIO drift (odometry frame = D_t(world))
        self.drift_yaw = torch.zeros(self.n, **self.kw)
        self.ep_stats = {k: torch.zeros(self.n, **self.kw) for k in ("return", "length", "min_clear", "path")}
        self.reset_all()

    @property
    def max_steps(self) -> int:
        return int(round(self.cfg.episode_s / self.cfg.control_dt))

    # ------------------------------------------------------------------ scenes
    def _build_scenes(self):
        c = self.cfg
        seeds = seeds_for_split(c.split, c.n_scenes, start=c.seed * 1000)
        if c.scene_generator == "flat_v2":
            gen = FlatSceneGenerator(c.flat)
        else:
            gen = IndoorSceneGenerator(c.scene)
        self.scenes = [gen.generate(s) for s in seeds]
        f = int(round(c.map_resolution / self.scenes[0].spec.resolution))
        specs = [sc.spec.coarsen(f) for sc in self.scenes]
        nx = max(s.shape[0] for s in specs)
        ny = max(s.shape[1] for s in specs)
        self.grid_shape = (nx, ny)
        self.res = specs[0].resolution
        S = len(self.scenes)
        height = np.zeros((S, nx, ny), dtype=np.float32)
        clear = np.zeros((S, nx, ny), dtype=np.float32)
        # voxel world at the scene's native resolution (5 cm): collisions / rays / materials; planning grids at
        # map_resolution use the fine clearance min-pooled (conservative by < 1 fine cell)
        self.vres = self.scenes[0].spec.resolution
        vnx = max(sc.spec.shape[0] for sc in self.scenes)
        vny = max(sc.spec.shape[1] for sc in self.scenes)
        self.vshape = (vnx, vny) if self.voxel else (1, 1)
        bits = np.full((S,) + self.vshape, np.int64((1 << 63) - 1), dtype=np.int64)    # outside the scene = solid
        material = np.zeros((S,) + self.vshape, dtype=np.int64)
        corner = np.zeros((S,) + self.vshape, dtype=bool)
        self.free_np = []      # inflated (radius + margin): where starts and goals are sampled
        self.nav_np = []       # collision-free (radius only): where cost-to-go is defined
        env_ = c.envelope
        band = (env_.obstacle_z, env_.cruise_z + env_.vertical_clearance)     # the flight slab
        for k, sc in enumerate(self.scenes):
            h = max_pool(sc.height, f, fill=sc.ceiling)
            hp = np.full((nx, ny), sc.ceiling, dtype=np.float32)
            hp[:h.shape[0], :h.shape[1]] = h
            height[k] = hp
            if self.voxel:
                vw = sc.world()
                sx, sy = vw.bits.shape
                bits[k, :sx, :sy] = vw.bits
                fb = np.ones(self.vshape, dtype=bool)
                fb[:sx, :sy] = vw.blocking(*band)
                cf = clearance_map(fb, self.vres)
                cfp = np.zeros((nx * f, ny * f), dtype=np.float32)
                cfp[:min(nx * f, cf.shape[0]), :min(ny * f, cf.shape[1])] = cf[:nx * f, :ny * f]
                clear[k] = -max_pool(-cfp, f, fill=0.0)
                if sc.material is not None:
                    material[k, :sx, :sy] = sc.material
                r = max(1, int(round(c.realism.corner_dist / self.vres)))
                corner[k] = ~fb & ndimage.binary_dilation(fb, structure=np.ones((2 * r + 1, 1), bool)) & \
                    ndimage.binary_dilation(fb, structure=np.ones((1, 2 * r + 1), bool))
            else:
                clear[k] = clearance_map(env_.blocking(hp), self.res)
            self.free_np.append(clear[k] >= env_.inflation_radius)
            self.nav_np.append(clear[k] >= env_.robot_radius)
        self.height = torch.tensor(height, **self.kw)
        self.bits = torch.tensor(bits, dtype=torch.int64, device=self.device)
        self.material = torch.tensor(material, dtype=torch.int64, device=self.device)
        self.corner = torch.tensor(corner, dtype=torch.bool, device=self.device)
        self.clear2d = torch.tensor(clear, **self.kw)
        self.ceiling = torch.tensor([sc.ceiling for sc in self.scenes], **self.kw)
        A = max(1, max(len(sc.dynamic_actors) for sc in self.scenes))
        self.act_a = torch.zeros(S, A, 2, **self.kw)
        self.act_b = torch.zeros(S, A, 2, **self.kw)
        self.act_speed = torch.zeros(S, A, **self.kw)
        self.act_phase = torch.zeros(S, A, **self.kw)
        self.act_radius = torch.zeros(S, A, **self.kw)
        self.act_height = torch.zeros(S, A, **self.kw)
        self.act_on = torch.zeros(S, A, dtype=torch.bool, device=self.device)
        for k, sc in enumerate(self.scenes):
            for j, a in enumerate(sc.dynamic_actors):
                self.act_a[k, j] = torch.tensor(a.a)
                self.act_b[k, j] = torch.tensor(a.b)
                self.act_speed[k, j] = a.speed
                self.act_phase[k, j] = a.phase
                self.act_radius[k, j] = a.radius
                self.act_height[k, j] = a.height
                self.act_on[k, j] = True
        r = c.envelope.robot_radius
        rc = int(math.ceil(r / self.res))
        offs = [(i, j) for i in range(-rc, rc + 1) for j in range(-rc, rc + 1)
                if (i * self.res) ** 2 + (j * self.res) ** 2 <= r * r]
        self.body_offsets = torch.tensor(offs, dtype=torch.long, device=self.device)
        rv = int(math.ceil(r / self.vres))
        voffs = [(i, j) for i in range(-rv, rv + 1) for j in range(-rv, rv + 1)
                 if ((abs(i) - 0.5) * self.vres) ** 2 + ((abs(j) - 0.5) * self.vres) ** 2 <= r * r]   # cells touched
        self.vbody_offsets = torch.tensor(voffs, dtype=torch.long, device=self.device)

    def _build_rig(self):
        """Zone-centre rays of the policy sensors (body frame) + per-ray / per-sensor properties."""
        c = self.cfg
        self.rig = rig_config(c.rig_preset) if c.rig_preset else c.rig
        self.sensors = self.rig.selected()
        if not self.sensors:
            raise ValueError("sensor rig: no sensor selected for the local policy")
        rr = rig_rays(self.sensors)
        t = lambda k: torch.tensor(rr[k], **self.kw)   # noqa: E731
        self.ray_dirs = t("dirs")                                  # (R,3) body frame, mount applied
        self.ray_sensor = torch.tensor(rr["sensor"], dtype=torch.long, device=self.device)
        self.ray_min, self.ray_max = t("min_range"), t("max_range")
        self.ray_sigma_base, self.ray_sigma_rel, self.ray_sigma_quad = t("sigma_base"), t("sigma_rel"), t("sigma_quad")
        self.ray_hole = t("hole_prob")
        counts = [s.n_zones for s in self.sensors]
        self.sensor_start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist()
        self.sensor_offset = torch.tensor(np.array([s.position for s in self.sensors], dtype=float), **self.kw)
        self.sensor_rot = torch.tensor(np.stack([mount_rotation(s) for s in self.sensors]), **self.kw)  # sensor->body
        self.sensor_ts = [torch.arange(c.ray_step, s.max_range + 1e-6, c.ray_step, **self.kw) for s in self.sensors]
        self.aux_sensors = self.rig.auxiliary() if c.sense_aux else []
        if self.aux_sensors:
            ra = rig_rays(self.aux_sensors)
            self.aux_dirs = torch.tensor(ra["dirs"], **self.kw)
            self.aux_offset = torch.tensor(ra["offset"], **self.kw)
            self.aux_ts = torch.arange(c.ray_step, max(s.max_range for s in self.aux_sensors) + 1e-6, c.ray_step,
                                       **self.kw)
            self.aux_spec = {k: torch.tensor(ra[k], **self.kw) for k in ("min_range", "max_range", "sigma_base",
                                                                          "sigma_rel", "sigma_quad", "hole_prob")}
        R = self.ray_dirs.shape[0]
        # last measurement of every policy ray (for tests / the deployable pipeline): noisy range along the ray
        # (max_range if nothing was hit), surface hit, zone not dropped out
        self.meas_dist = torch.zeros(self.n, R, **self.kw)
        self.meas_hit = torch.zeros(self.n, R, dtype=torch.bool, device=self.device)
        self.meas_valid = torch.zeros(self.n, R, dtype=torch.bool, device=self.device)
        # up/down ranges (NaN = no valid return), names in self.aux_names
        self.aux_names = [s.name for s in self.aux_sensors]
        self.aux_ranges = torch.full((self.n, len(self.aux_sensors)), float("nan"), **self.kw)

    @property
    def sensor_names(self) -> list[str]:
        return [s.name for s in self.sensors]

    # ------------------------------------------------------------------ geometry lookups
    def _cell(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ix = torch.floor(xy[..., 0] / self.res).long()
        iy = torch.floor(xy[..., 1] / self.res).long()
        inb = (ix >= 0) & (ix < self.grid_shape[0]) & (iy >= 0) & (iy < self.grid_shape[1])
        return ix.clamp(0, self.grid_shape[0] - 1), iy.clamp(0, self.grid_shape[1] - 1), inb

    def _lookup(self, grid: torch.Tensor, scene: torch.Tensor, xy: torch.Tensor, oob_value: float) -> torch.Tensor:
        """grid: (S|N, NX, NY); scene: index tensor broadcastable to xy[..., 0]."""
        ix, iy, inb = self._cell(xy)
        val = grid[scene, ix, iy]
        return torch.where(inb, val, torch.full_like(val, oob_value))

    def _vlookup(self, grid: torch.Tensor, scene: torch.Tensor, xy: torch.Tensor, oob_value) -> torch.Tensor:
        """Like _lookup on the fine voxel-resolution grids (material, corner)."""
        ix = torch.floor(xy[..., 0] / self.vres).long()
        iy = torch.floor(xy[..., 1] / self.vres).long()
        inb = (ix >= 0) & (ix < self.vshape[0]) & (iy >= 0) & (iy < self.vshape[1])
        val = grid[scene, ix.clamp(0, self.vshape[0] - 1), iy.clamp(0, self.vshape[1] - 1)]
        return torch.where(inb, val, torch.full_like(val, oob_value))

    def actor_state(self, t: torch.Tensor, ids: torch.Tensor | None = None):
        """Positions (B,A,2), velocities (B,A,2), radius, height, active mask of dynamic actors.
        `t` must already be the time of the envs in `ids` (all envs if None)."""
        s = self.scene_idx if ids is None else self.scene_idx[ids]
        a, b = self.act_a[s], self.act_b[s]
        length = (b - a).norm(dim=-1).clamp_min(1e-6)
        dist = (self.act_phase[s] + self.act_speed[s] * t[:, None]) % (2 * length)
        fwd = dist <= length
        frac = torch.where(fwd, dist, 2 * length - dist) / length
        pos = a + (b - a) * frac[..., None]
        direction = (b - a) / length[..., None]
        vel = direction * (self.act_speed[s] * torch.where(fwd, 1.0, -1.0))[..., None]
        return pos, vel, self.act_radius[s], self.act_height[s], self.act_on[s]

    def _raycast(self, origin: torch.Tensor, dirs: torch.Tensor, ts: torch.Tensor, t: torch.Tensor,
                 ids: torch.Tensor | None = None) -> torch.Tensor:
        """origin (B,3), dirs (B,R,3) world, ts (S,) for the envs `ids` (all if None).
        Returns hit distance (B,R) (ts[-1] if nothing was hit)."""
        full = ids is None or len(ids) == self.n
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        sc = self.scene_idx[ids]
        apos, _, arad, aheight, aon = self.actor_state(t, ids)
        fn = self._maybe_compiled("raycast", self._raycast_core) if full else self._raycast_core
        return fn(origin, dirs, ts, sc, apos, arad, aheight, aon)

    def _raycast_core(self, origin, dirs, ts, sc, apos, arad, aheight, aon):
        pts = origin[:, None, None, :] + dirs[:, :, None, :] * ts[None, None, :, None]    # (B,R,S,3)
        z = pts[..., 2]
        if self.voxel:
            solid = torch_solid(self.bits, sc[:, None, None], pts, self.vres, self.vshape, self.ceiling)
        else:
            h = self._lookup(self.height, sc[:, None, None], pts[..., :2], 1e3)
            solid = (z < h) | (z <= 0.0) | (z >= self.ceiling[sc][:, None, None])
        for j in range(apos.shape[1]):
            d2 = ((pts[..., :2] - apos[:, None, None, j]) ** 2).sum(-1)
            solid = solid | ((d2 < arad[:, j, None, None] ** 2) & (z < aheight[:, j, None, None]) & aon[:, j, None, None])
        hit = solid.any(-1)
        first = torch.argmax(solid.to(torch.int8), dim=-1)
        return torch.where(hit, ts[first], ts[-1].expand_as(first.to(ts.dtype)))

    # ------------------------------------------------------------------ reset
    def reset_all(self):
        ids = torch.arange(self.n, device=self.device)
        self._reset(ids)
        self._sense(ids, fresh=True)
        return self._obs()

    def _build_episode_pool(self):
        """Precompute, per scene, `goals_per_scene` goals with their cost-to-go fields (on the device) and
        up to `start_candidates` start cells (with path distance) within `pool_max_dist` of each goal.
        Resets then only index into this pool (vectorised, no Dijkstra in the step loop)."""
        c = self.cfg
        rng = np.random.default_rng([c.seed, 7919])
        K, M = c.goals_per_scene, c.start_candidates
        S = len(self.scenes)
        nx, ny = self.grid_shape
        ctg = np.zeros((S * K, nx, ny), dtype=np.float32)
        goal_cells = np.zeros((S * K, 2), dtype=np.int64)
        start_cells = np.zeros((S * K, M, 2), dtype=np.int64)
        start_dist = np.full((S * K, M), np.inf, dtype=np.float32)
        start_hard = np.zeros((S * K, M), dtype=bool)
        count = np.zeros(S * K, dtype=np.int64)
        clear_np = self.clear2d.cpu().numpy()
        for s in range(S):
            free, nav = self.free_np[s], self.nav_np[s]
            room = self._room_grid(s)
            wide_lab = ndimage.label(clear_np[s] >= HARD_ROUTE_WIDTH / 2 - 1e-6)[0]
            cells = np.argwhere(free)
            goals = cells[rng.integers(len(cells), size=K)]
            g_free = grid_graph(free, self.res)
            g_nav = grid_graph(nav, self.res)
            src_free = goals[:, 0] * ny + goals[:, 1]
            d_free = dijkstra(g_free, directed=False, indices=src_free, limit=c.pool_max_dist).reshape(K, nx, ny)
            d_nav = dijkstra(g_nav, directed=False, indices=src_free).reshape(K, nx, ny)
            for k in range(K):
                p = s * K + k
                goal_cells[p] = goals[k]
                ctg[p] = self._fill_unreachable(d_nav[k])
                cand = np.argwhere(np.isfinite(d_free[k]) & (d_free[k] >= 0.5))
                if len(cand) > M:
                    cand = cand[rng.choice(len(cand), size=M, replace=False)]
                count[p] = len(cand)
                start_cells[p, :len(cand)] = cand
                start_dist[p, :len(cand)] = d_free[k][cand[:, 0], cand[:, 1]]
                g = goals[k]
                rs, rg = room[cand[:, 0], cand[:, 1]], room[g[0], g[1]]
                door = (rs >= 0) & (rg >= 0) & (rs != rg)
                lg = wide_lab[g[0], g[1]]
                narrow = (lg == 0) | (wide_lab[cand[:, 0], cand[:, 1]] != lg)
                start_hard[p, :len(cand)] = door | narrow
        self.ctg_pool = torch.tensor(ctg, **self.kw)
        self.pool_goal = goal_cells
        self.pool_start = start_cells
        self.pool_start_dist = start_dist
        self.pool_start_hard = start_hard
        self.pool_count = count

    def _room_grid(self, s: int) -> np.ndarray:
        """Room id (-1 = wall/outside) of every env-grid cell centre of scene s."""
        sc = self.scenes[s]
        nx, ny = self.grid_shape
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        xy = np.stack([(ii + 0.5) * self.res, (jj + 0.5) * self.res], -1)
        ij = sc.spec.world_to_cell(xy)
        ok = sc.spec.in_bounds(ij)
        ijc = sc.spec.clip(ij)
        return np.where(ok, sc.room_id[ijc[..., 0], ijc[..., 1]], -1).astype(np.int64)

    def _fill_unreachable(self, d: np.ndarray) -> np.ndarray:
        """Dijkstra cost-to-go over the *collision-free* mask (not the inflated one), so there is no
        reward cliff in the band between planning margin and real collision. Cells outside the mask
        get the value of their nearest reachable cell plus the distance to it (smooth, finite)."""
        ok = np.isfinite(d)
        if not ok.all():
            dist, (ii, jj) = ndimage.distance_transform_edt(~ok, return_indices=True)
            d = np.where(ok, d, d[ii, jj] + dist * self.res)
        return d.astype(np.float32)

    def sample_episodes(self, k: int, rng: np.random.Generator | None = None) -> dict:
        """k episode specs (numpy): scene, pool entry, start/goal positions, start yaw, yaw schedule,
        initial velocity. Drawn from the pool with the current cfg.subgoal_dist / yaw_mode_probs."""
        c = self.cfg
        rng = self.rng if rng is None else rng
        d0, d1 = c.subgoal_dist
        K, S = c.goals_per_scene, len(self.scenes)
        pool = np.zeros(k, dtype=np.int64)
        start = np.zeros((k, 2), dtype=np.int64)
        todo = np.arange(k)
        # hard-route focus (no extra draws when off, so existing episode plans stay identical)
        want_hard = rng.random(k) < c.hard_route_prob if c.hard_route_prob > 0 else np.zeros(k, dtype=bool)
        for it in range(200):
            if len(todo) == 0:
                break
            if it == 100:             # fallback: a scene/split without such routes in range -> uniform
                want_hard[:] = False
            p = rng.integers(S, size=len(todo)) * K + rng.integers(K, size=len(todo))
            cnt = self.pool_count[p]
            j = rng.integers(0, 1 << 30, size=(len(todo), 16)) % np.maximum(cnt, 1)[:, None]
            dist = self.pool_start_dist[p[:, None], j]
            ok = (dist >= d0) & (dist <= d1) & (cnt[:, None] > 0)
            if want_hard.any():
                ok &= ~want_hard[todo][:, None] | self.pool_start_hard[p[:, None], j]
            has = ok.any(1)
            first = ok.argmax(1)
            sel = todo[has]
            pool[sel] = p[has]
            start[sel] = self.pool_start[p[has], j[has, first[has]]]
            todo = todo[~has]
        if len(todo):
            raise RuntimeError(f"could not sample start/goal pairs with path distance in {c.subgoal_dist}")
        goal = self.pool_goal[pool]
        z0 = c.envelope.cruise_z + rng.uniform(-0.2, 0.2, k)
        zg = c.envelope.cruise_z + rng.uniform(-0.3, 0.3, k)
        probs = np.array(c.yaw_mode_probs, dtype=float)
        mode = rng.choice(3, size=k, p=probs / probs.sum())
        if c.yaw_face_velocity_prob > 0:      # (no extra draws otherwise: existing plans stay identical)
            mode = np.where(rng.random(k) < c.yaw_face_velocity_prob, 3, mode)
        yaw_param = np.where(mode == 1, rng.uniform(-math.pi, math.pi, k), rng.choice([-0.6, 0.6], size=k))
        return {
            "scene": pool // K, "pool": pool,
            "start": np.column_stack([(start + 0.5) * self.res, z0]),
            "goal": np.column_stack([(goal + 0.5) * self.res, zg]),
            "yaw0": rng.uniform(-math.pi, math.pi, k), "yaw_mode": mode, "yaw_param": yaw_param,
            "vel0": rng.uniform(-1, 1, (k, 2)) * c.reset_noise_vel,
        }

    def make_episode_plan(self, n_episodes: int, seed: int = 0) -> dict:
        """A fixed list of episodes (same specs for every policy/baseline -> paired comparisons)."""
        plan = self.sample_episodes(n_episodes, np.random.default_rng([seed, 4242]))
        plan["n"] = n_episodes
        return plan

    def set_episode_plan(self, plan: dict | None):
        """Run planned episodes: env k plays plan episodes k, k+n, k+2n, ...; once its share is used up it
        falls back to random episodes (episode_id -1). Resets all envs."""
        self.plan = plan
        self._plan_next = np.arange(self.n)
        return self.reset_all()

    def _reset(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        ids_np = ids.cpu().numpy()
        spec = self.sample_episodes(len(ids_np))
        ep_id = np.full(len(ids_np), -1, dtype=np.int64)
        if self.plan is not None:
            nxt = self._plan_next[ids_np]
            use = nxt < self.plan["n"]
            for key in spec:
                spec[key][use] = self.plan[key][nxt[use]]
            ep_id[use] = nxt[use]
            self._plan_next[ids_np] = nxt + self.n
        self.ep_id[ids] = torch.as_tensor(ep_id, device=self.device)
        self.scene_idx[ids] = torch.as_tensor(spec["scene"], device=self.device)
        self.goal_idx[ids] = torch.as_tensor(spec["pool"], device=self.device)
        self.yaw_mode[ids] = torch.as_tensor(spec["yaw_mode"], device=self.device)
        self.yaw_param[ids] = torch.as_tensor(spec["yaw_param"], **self.kw)
        vel0 = torch.zeros(len(ids), 3, **self.kw)
        vel0[:, :2] = torch.as_tensor(spec["vel0"], **self.kw)
        self.vehicle.reset(ids, pos=torch.as_tensor(spec["start"], **self.kw),
                           yaw=torch.as_tensor(spec["yaw0"], **self.kw), vel=vel0)
        self.goal[ids] = torch.as_tensor(spec["goal"], **self.kw)
        self.t[ids] = 0
        self.drift_p[ids] = 0
        self.drift_yaw[ids] = 0
        self.prev_action[ids] = 0
        self.mem_valid[ids] = False
        self.range_hist[ids] = 1.0
        for k in self.ep_stats:
            self.ep_stats[k][ids] = 0
        self.ep_stats["min_clear"][ids] = 10.0
        ctg0 = self._ctg_now()[ids]
        self.prev_ctg[ids] = ctg0
        self.ep_ctg0[ids] = ctg0

    def _cost_to_go(self, s: int, goal_ij) -> np.ndarray:
        """Cost-to-go field of one goal cell (kept for tools/tests; training uses the pool)."""
        return self._fill_unreachable(DistanceField(self.nav_np[s], self._spec_of(s), goal_ij).dist)

    def _spec_of(self, s: int) -> GridSpec:
        return GridSpec((0.0, 0.0), self.res, self.free_np[s].shape)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        c = self.cfg
        sch = self.schema
        # auxiliary risk labels belong to the observation the action is taken from (pre-step state)
        risk = (self._privileged_ranges() < c.risk_dist).float()
        action = action.to(**self.kw).clamp(-1, 1)
        v_h = action * torch.tensor([sch.v_max_xy, sch.v_max_xy, sch.v_max_z], **self.kw)
        sp = v_h[:, :2].norm(dim=1, keepdim=True)
        v_h[:, :2] = v_h[:, :2] * torch.clamp(sch.v_max_xy / sp.clamp_min(1e-6), max=1.0)
        yaw = self.vehicle.yaw
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        v_w = torch.stack([cy * v_h[:, 0] - sy * v_h[:, 1], sy * v_h[:, 0] + cy * v_h[:, 1], v_h[:, 2]], 1)
        yaw_sp, yaw_rate = self._yaw_command(v_w)
        pos_before = self.vehicle.pos.clone()
        self.vehicle.step(v_w, yaw_sp, yaw_rate, c.control_dt)
        self.t += c.control_dt
        diverged = self._guard_vehicle_state(pos_before)
        self._step_drift(c.control_dt)

        pos = self.vehicle.pos
        self.ep_stats["path"] += (pos - pos_before).norm(dim=1)
        coll, penetration, out_of_bounds = self._collision(pos)
        coll = coll | diverged
        out_of_bounds = out_of_bounds | diverged
        clear = self._lookup(self.clear2d, self.scene_idx, pos[:, :2], 0.0) - c.envelope.robot_radius
        apos, _, arad, _, aon = self.actor_state(self.t)
        actor_d = torch.where(aon, (apos - pos[:, None, :2]).norm(dim=-1) - arad,
                              torch.full_like(arad, 99.0)).min(1).values
        ctg = self._ctg_now()
        dist_goal = (self.goal - pos).norm(dim=1)
        reached = dist_goal < c.reach_radius
        r = c.reward
        progress = (self.prev_ctg - ctg).clamp(-1.0, 1.0)
        # no progress credit while inside an obstacle (soft stage): cutting through walls must not pay
        progress = torch.where(penetration > 0, progress.clamp(max=0.0), progress)
        reward = r.progress * progress
        reward = reward + r.reach * reached.float()
        reward = reward + r.clearance * (r.clearance_target - clear).clamp(min=0.0, max=1.0)
        reward = reward + r.actor_clearance * (r.actor_clearance_target - actor_d).clamp(min=0.0, max=1.0)
        reward = reward + r.smooth * ((action - self.prev_action) ** 2).sum(1)
        reward = reward + r.time
        if c.collision_mode == "hard":
            reward = reward + r.collision * coll.float()
            terminated = coll | reached
        else:
            # soft stage: obstacles are penetrable, but leaving the volume (floor/ceiling/map) still ends it
            reward = reward + r.soft_penetration * penetration + r.collision * out_of_bounds.float()
            terminated = reached | out_of_bounds
        self.prev_ctg = ctg
        self.prev_action = action.clone()
        self.ep_stats["return"] += reward
        self.ep_stats["length"] += 1
        self.ep_stats["min_clear"] = torch.minimum(self.ep_stats["min_clear"], torch.minimum(clear, actor_d))
        time_out = (self.ep_stats["length"] >= self.max_steps) & ~terminated
        done = terminated | time_out

        self._sense()
        extras = {"time_outs": time_out, "risk_labels": risk}
        if self.aux_sensors:
            extras["aux_ranges"] = self.aux_ranges.clone()     # up/down ranges (before auto-reset), not policy obs
        if done.any():
            ids = torch.nonzero(done).squeeze(1)
            # terminal observation for value bootstrapping of time-outs (before the auto-reset)
            extras["terminal_critic_obs"] = self._obs()["critic"]
            extras["episode"] = {
                "success": reached[ids].float(),
                "collision": (coll | out_of_bounds)[ids].float() if c.collision_mode == "hard"
                else out_of_bounds[ids].float(),
                "timeout": time_out[ids].float(), "return": self.ep_stats["return"][ids].clone(),
                "length_s": self.ep_stats["length"][ids] * c.control_dt,
                "min_clearance": self.ep_stats["min_clear"][ids].clone(),
                "path_m": self.ep_stats["path"][ids].clone(),
                "avg_speed": self.ep_stats["path"][ids] / (self.ep_stats["length"][ids] * c.control_dt),
                "ctg0": self.ep_ctg0[ids].clone(),
                "episode_id": self.ep_id[ids].clone(),
            }
            self._reset(ids)
            self._sense(ids, fresh=True)
        return self._obs(), reward, done, extras

    def _guard_vehicle_state(self, pos_before: torch.Tensor) -> torch.Tensor:
        """Envs whose vehicle state became non-finite or ran away (|v| > 20 m/s, |omega| > 100 rad/s: a
        numerically diverged randomised airframe) end the episode as a crash. Their state is replaced by a
        finite hover state at the previous position before sensing, so no NaN reaches the (unchecked, compiled)
        sensing kernels - a NaN index there was an illegal memory access (Xid 13) in phase3-aos7. No host sync."""
        v = self.vehicle
        ok = torch.isfinite(v.pos).all(1) & torch.isfinite(v.vel).all(1) & (v.vel.norm(dim=1) < 20.0)
        if hasattr(v, "omega"):
            ok = ok & torch.isfinite(v.omega).all(1) & (v.omega.norm(dim=1) < 100.0)
        if hasattr(v, "quat"):
            ok = ok & torch.isfinite(v.quat).all(1)
        bad = ~ok
        v.pos.copy_(torch.where(bad[:, None], pos_before, v.pos))
        v.vel.copy_(torch.where(bad[:, None], torch.zeros_like(v.vel), v.vel))
        if hasattr(v, "omega"):
            v.omega.copy_(torch.where(bad[:, None], torch.zeros_like(v.omega), v.omega))
        if hasattr(v, "quat"):
            q0 = torch.zeros_like(v.quat)
            q0[:, 0] = 1.0
            v.quat.copy_(torch.where(bad[:, None], q0, v.quat))
        return bad

    def _yaw_command(self, v_cmd_w: torch.Tensor | None = None):
        """Yaw setpoint / rate per yaw mode: 0 face goal, 1 fixed, 2 spin (rate), 3 face the commanded
        velocity (goal direction below 0.3 m/s horizontal command)."""
        nan = torch.full((self.n,), float("nan"), **self.kw)
        to_goal = torch.atan2(self.goal[:, 1] - self.vehicle.pos[:, 1], self.goal[:, 0] - self.vehicle.pos[:, 0])
        yaw_sp = torch.where(self.yaw_mode == 0, to_goal, torch.where(self.yaw_mode == 1, self.yaw_param, nan))
        if v_cmd_w is not None:
            fast = v_cmd_w[:, :2].norm(dim=1) > 0.3
            face_v = torch.where(fast, torch.atan2(v_cmd_w[:, 1], v_cmd_w[:, 0]), to_goal)
            yaw_sp = torch.where(self.yaw_mode == 3, face_v, yaw_sp)
        else:
            yaw_sp = torch.where(self.yaw_mode == 3, to_goal, yaw_sp)
        yaw_rate = torch.where(self.yaw_mode == 2, self.yaw_param, torch.zeros_like(self.yaw_param))
        return yaw_sp, yaw_rate

    def _collision(self, pos: torch.Tensor):
        c = self.cfg
        ix, iy, inb = self._cell(pos[:, :2])
        cx = (ix[:, None] + self.body_offsets[None, :, 0]).clamp(0, self.grid_shape[0] - 1)
        cy = (iy[:, None] + self.body_offsets[None, :, 1]).clamp(0, self.grid_shape[1] - 1)
        z_bottom = pos[:, 2] - c.body_half_height
        if self.voxel:
            # drone cylinder (robot_radius, +-body_half_height) vs 3D voxels at 5 cm; penetration ~ share of body
            # cells hit x diameter
            vx = torch.floor(pos[:, 0] / self.vres).long()
            vy = torch.floor(pos[:, 1] / self.vres).long()
            px = (vx[:, None] + self.vbody_offsets[None, :, 0]).clamp(0, self.vshape[0] - 1)
            py = (vy[:, None] + self.vbody_offsets[None, :, 1]).clamp(0, self.vshape[1] - 1)
            cols = self.bits[self.scene_idx[:, None], px, py]
            band = torch_band_mask(z_bottom, pos[:, 2] + c.body_half_height)
            occ = (cols & band[:, None]) != 0
            hit_static = occ.any(1)
            pen_static = occ.float().mean(1) * c.envelope.robot_radius * 2
        else:
            h = self.height[self.scene_idx[:, None], cx, cy].max(1).values
            pen_static = (h - z_bottom).clamp(min=0.0)
            hit_static = h > z_bottom
        ceil = self.ceiling[self.scene_idx]
        out_x = (pos[:, :2] < 0).any(1) | (pos[:, 0] >= self.grid_shape[0] * self.res) | \
            (pos[:, 1] >= self.grid_shape[1] * self.res)
        hit_bounds = (pos[:, 2] < c.z_limits[0] - 0.3) | (pos[:, 2] > c.z_limits[1] + 0.3) | \
            (pos[:, 2] + c.body_half_height >= ceil) | ~inb | out_x
        apos, _, arad, aheight, aon = self.actor_state(self.t)
        d = (apos - pos[:, None, :2]).norm(dim=-1)
        pen_actor = ((arad + c.envelope.robot_radius - d).clamp(min=0.0) * aon * (z_bottom[:, None] < aheight)).max(1).values
        coll = hit_static | hit_bounds | (pen_actor > 0)
        return coll, pen_static.clamp(max=1.0) + pen_actor, hit_bounds

    def _ctg_now(self) -> torch.Tensor:
        pos = self.vehicle.pos
        horiz = self._lookup(self.ctg_pool, self.goal_idx, pos[:, :2], 50.0)
        return horiz + (self.goal[:, 2] - pos[:, 2]).abs()

    # ------------------------------------------------------------------ sensing
    def _noisy(self, dist, hit, sigma_base, sigma_rel, sigma_quad, hole):
        noise = torch.randn(dist.shape, generator=self.tgen, **self.kw) * (sigma_base + sigma_rel * dist
                                                                          + sigma_quad * dist ** 2)
        dist = torch.where(hit, dist + noise, dist)
        valid_ray = torch.rand(dist.shape, generator=self.tgen, **self.kw) >= hole
        return dist, valid_ray

    def _sense(self, ids: torch.Tensor | None = None, fresh: bool = False):
        """Ray-cast the range-sensor rig for envs `ids` (all if None), update their point memory and range
        history. `fresh=True` (after a reset): overwrite the current frame slot and fill the whole
        history with the new range map instead of pushing it."""
        all_ids = torch.arange(self.n, device=self.device)
        ids = all_ids if ids is None else ids
        if len(ids) == 0:
            return
        B = len(ids)
        pos = self.vehicle.pos[ids]
        quat = self.vehicle.quat[ids]
        R = self.ray_dirs.shape[0]
        dirs = quat_rotate(quat[:, None, :].expand(-1, R, -1), self.ray_dirs[None].expand(B, -1, -1))  # full attitude
        origins = pos[:, None, :] + quat_rotate(quat[:, None, :].expand(-1, len(self.sensors), -1),
                                                self.sensor_offset[None].expand(B, -1, -1))         # (B,S,3)
        t = self.t[ids]
        dist = torch.empty(B, R, **self.kw)
        ray_origin = torch.empty(B, R, 3, **self.kw)
        for k in range(len(self.sensors)):
            a0, a1 = self.sensor_start[k], self.sensor_start[k] + self.sensors[k].n_zones
            dist[:, a0:a1] = self._raycast(origins[:, k], dirs[:, a0:a1], self.sensor_ts[k], t, ids)
            ray_origin[:, a0:a1] = origins[:, k, None, :]
        hit = dist < self.ray_max - 1e-6
        dist = torch.where(hit, dist, self.ray_max.expand_as(dist))
        d_true = dist
        dist, valid_ray = self._noisy(dist, hit, self.ray_sigma_base, self.ray_sigma_rel, self.ray_sigma_quad,
                                      self.ray_hole)
        if self.cfg.realism.enabled:
            dist, valid_ray, hit = self._realism(ids, ray_origin, dirs, d_true, hit, dist, valid_ray)
        valid = hit & (dist >= self.ray_min) & valid_ray
        self.meas_dist[ids], self.meas_hit[ids], self.meas_valid[ids] = dist, hit, valid_ray
        pts = ray_origin + dirs * dist[..., None]
        # memory lives in the (drifting) odometry frame; clearing / binning use the estimated pose (== true pose
        # without drift, bit-identical to the v2 path)
        pts, pos_e, quat_e, yaw_e = self._to_odom(ids, pts, pos, quat)
        if not fresh:
            self._clear_memory(ids, pos_e, quat_e, dist, valid_ray)
            slot = self.mem_idx
        else:
            slot = (self.mem_idx - 1) % self.mem_frames
        self.mem_pts[ids, slot] = pts
        self.mem_valid[ids, slot] = valid
        if not fresh and len(ids) == self.n:
            self.mem_idx = (self.mem_idx + 1) % self.mem_frames
        if len(ids) == self.n:
            rm = self._maybe_compiled("bin", self._bin_points)(self.mem_pts.reshape(self.n, -1, 3),
                                                               self.mem_valid.reshape(self.n, -1), pos_e, yaw_e)
        else:
            rm = self._bin_memory(ids, pos_e, yaw_e)
        if fresh:
            self.range_hist[ids] = rm[:, None].expand(-1, self.schema.history, -1, -1)
        else:
            hist = self.range_hist[ids]
            self.range_hist[ids] = torch.cat([rm[:, None], hist[:, :-1]], dim=1)
        if self.aux_sensors:
            self._sense_aux(ids, pos, quat, t)

    def _to_odom(self, ids, pts, pos, quat):
        """Points (B,R,3) and pose of envs `ids` in the drifting VIO odometry frame D_t(world)
        (D_t: yaw rotation by drift_yaw about the origin, then + drift_p). Identity without drift."""
        yaw = self.vehicle.yaw[ids]
        if not self.cfg.drift.enabled:
            return pts, pos, quat, yaw
        dy, dp = self.drift_yaw[ids], self.drift_p[ids]
        c, s = torch.cos(dy), torch.sin(dy)

        def rot(v):
            x, y = v[..., 0], v[..., 1]
            cc, ss = c.reshape(c.shape + (1,) * (v.dim() - 2)), s.reshape(s.shape + (1,) * (v.dim() - 2))
            return torch.stack([cc * x - ss * y, ss * x + cc * y, v[..., 2]], -1)
        pts_o = rot(pts) + dp.reshape(dp.shape[0], *([1] * (pts.dim() - 2)), 3)
        pos_o = rot(pos) + dp
        qz = torch.stack([torch.cos(dy / 2), torch.zeros_like(dy), torch.zeros_like(dy), torch.sin(dy / 2)], -1)
        from dn_sim.vehicle.torch_math import quat_mul
        return pts_o, pos_o, quat_mul(qz, quat), yaw + dy

    def _goal_seen(self) -> torch.Tensor:
        """Sub-goal as the actor sees it, in the true world frame: the goal was given in the odometry frame
        at the episode start (D_0 = identity) and is read back through the current drift D_t^-1."""
        if not self.cfg.drift.enabled:
            return self.goal
        g = self.goal - self.drift_p
        c, s = torch.cos(-self.drift_yaw), torch.sin(-self.drift_yaw)
        return torch.stack([c * g[:, 0] - s * g[:, 1], s * g[:, 0] + c * g[:, 1], g[:, 2]], 1)

    def _step_drift(self, dt: float):
        d = self.cfg.drift
        if not d.enabled:
            return
        sq = math.sqrt(dt)
        n = torch.randn(self.n, 4, generator=self.tgen, **self.kw)
        self.drift_p[:, :2] += n[:, :2] * (d.pos_sigma * sq)
        self.drift_p[:, 2] += n[:, 2] * (d.z_sigma * sq)
        self.drift_yaw += n[:, 3] * (math.radians(d.yaw_sigma_deg) * sq)

    def _realism(self, ids, ray_origin, dirs, d_true, hit, dist, valid_ray):
        """ToF failure modes (dn_sim.sensors.realism): dark-surface dropouts, specular dropouts / ghost returns,
        multipath bias near concave corners. Returns (dist, valid_ray, hit)."""
        rc = self.cfg.realism
        sc = self.scene_idx[ids][:, None]
        hp = ray_origin + dirs * (d_true - 0.5 * self.cfg.ray_step).clamp_min(0.0)[..., None]   # last free sample
        mat = self._vlookup(self.material, sc, hp[..., :2], 0)
        cor = self._vlookup(self.corner, sc, hp[..., :2], False)
        u = torch.rand(dist.shape, generator=self.tgen, **self.kw)
        dark = hit & (mat == 1) & (d_true > rc.dark_range)
        refl = hit & (mat == 2)
        drop = (dark & (u < rc.dark_dropout)) | (refl & (u < rc.reflective_dropout))
        ghost = refl & (u >= rc.reflective_dropout) & (u < rc.reflective_dropout + rc.reflective_ghost)
        g = torch.rand(dist.shape, generator=self.tgen, **self.kw) * (rc.ghost_extra[1] - rc.ghost_extra[0]) + rc.ghost_extra[0]
        dist = torch.where(ghost, dist + g, dist)
        cm = hit & cor & (torch.rand(dist.shape, generator=self.tgen, **self.kw) < rc.corner_prob)
        bias = (torch.randn(dist.shape, generator=self.tgen, **self.kw) * (rc.corner_sigma_base + rc.corner_sigma_rel * d_true)).abs()
        dist = torch.where(cm, dist + bias, dist)
        beyond = dist >= self.ray_max                       # ghost pushed past max range: no return
        dist = torch.where(beyond, self.ray_max.expand_as(dist), dist)
        return dist, valid_ray & ~drop, hit & ~beyond

    def _sense_aux(self, ids, pos, quat, t):
        """Up/down single-point ranges (TF-Luna / MTF-01): NaN where no valid return. Not in the policy obs."""
        B, A = len(ids), self.aux_dirs.shape[0]
        q = quat[:, None, :].expand(-1, A, -1)
        dirs = quat_rotate(q, self.aux_dirs[None].expand(B, -1, -1))
        org = pos[:, None, :] + quat_rotate(q, self.aux_offset[None].expand(B, -1, -1))
        sp = self.aux_spec
        out = torch.empty(B, A, **self.kw)
        for j in range(A):
            out[:, j] = self._raycast(org[:, j], dirs[:, j:j + 1], self.aux_ts, t, ids)[:, 0]
        hit = out < sp["max_range"] - 1e-6
        out, valid_ray = self._noisy(out, hit, sp["sigma_base"], sp["sigma_rel"], sp["sigma_quad"], sp["hole_prob"])
        ok = hit & valid_ray & (out >= sp["min_range"])
        self.aux_ranges[ids] = torch.where(ok, out, torch.full_like(out, float("nan")))

    def _clear_memory(self, ids, pos, quat, dist, valid_ray, tol: float = 0.2):
        """Drop memory points that this frame sees through, per sensor: the point lies inside a zone of the
        sensor (sensor frame from the sensor's own origin, zone = centre ray +- half the zone width) whose
        valid return is > the point's distance + tol. Same rule as LocalObstacleMemory (zone mode)."""
        B = len(ids)
        full = B == self.n
        P = self.mem_pts if full else self.mem_pts[ids]
        fn = self._maybe_compiled("see_through", self._see_through) if full else self._see_through
        see = fn(P.reshape(B, -1, 3), pos, quat, dist, valid_ray, tol)
        if full:
            self.mem_valid &= ~see.reshape(B, self.mem_frames, -1)
        else:
            self.mem_valid[ids] &= ~see.reshape(B, self.mem_frames, -1)

    def _see_through(self, P, pos, quat, dist, valid_ray, tol: float):
        Rb = quat_to_rotmat(quat)                                                           # body -> world
        rx, ry, rz = (P[..., i] - pos[:, None, i] for i in range(3))
        ray_d = torch.where(valid_ray, dist, torch.full_like(dist, -1.0))
        see = torch.zeros(P.shape[:2], dtype=torch.bool, device=P.device)
        for k, s in enumerate(self.sensors):
            Rk = Rb @ self.sensor_rot[k]                                                    # sensor -> world (B,3,3)
            org = Rb @ self.sensor_offset[k]                                                # (B,3) world offset
            ox, oy, oz = (rx - org[:, None, 0]), (ry - org[:, None, 1]), (rz - org[:, None, 2])
            # sensor frame = Rk^T (p - origin), written out so the compiled kernel stays elementwise
            x = ox * Rk[:, None, 0, 0] + oy * Rk[:, None, 1, 0] + oz * Rk[:, None, 2, 0]
            y = ox * Rk[:, None, 0, 1] + oy * Rk[:, None, 1, 1] + oz * Rk[:, None, 2, 1]
            z = ox * Rk[:, None, 0, 2] + oy * Rk[:, None, 1, 2] + oz * Rk[:, None, 2, 2]
            ha, hv = math.radians(s.hfov_deg) / 2, math.radians(s.vfov_deg) / 2
            fa = torch.nan_to_num(torch.floor((ha - torch.atan2(y, x)) * (s.n_az / (2 * ha))), nan=-1.0)
            fe = torch.nan_to_num(torch.floor((hv - torch.atan2(z, torch.sqrt(x * x + y * y))) * (s.n_el / (2 * hv))),
                                  nan=-1.0)
            inside = (x > 0) & (fa >= 0) & (fa < s.n_az) & (fe >= 0) & (fe < s.n_el)
            ray = (self.sensor_start[k] + fe.clamp(0, s.n_el - 1) * s.n_az + fa.clamp(0, s.n_az - 1)).long()
            see = see | (inside & (torch.gather(ray_d, 1, ray) > torch.sqrt(x * x + y * y + z * z) + tol))
        return see

    def _maybe_compiled(self, name: str, fn):
        """torch.compile'd version of a full-batch sensing kernel on CUDA (fuses the elementwise chains;
        cfg.compile_sensing). Partial batches (resets) always run eagerly."""
        if not (self.cfg.compile_sensing and self.device.type == "cuda"):
            return fn
        cache = self.__dict__.setdefault("_compiled", {})
        if name not in cache:
            # dynamo caches per code object: 4 rig sensors (different ray counts) x the training env x the
            # validation envs (other batch sizes) x curriculum rebuilds exceed the default limit of 8 graphs,
            # after which the training env silently fell back to eager (~2x slower; phase3-aos7)
            import torch._dynamo.config as dcfg
            for key in ("recompile_limit", "cache_size_limit"):
                if hasattr(dcfg, key) and getattr(dcfg, key) < 64:
                    setattr(dcfg, key, 64)
            cache[name] = torch.compile(fn, dynamic=False)
        return cache[name]

    def _bin_memory(self, ids, pos, yaw) -> torch.Tensor:
        B = len(ids)
        return self._bin_points(self.mem_pts[ids].reshape(B, -1, 3), self.mem_valid[ids].reshape(B, -1), pos, yaw)

    def _bin_points(self, P, V, pos, yaw) -> torch.Tensor:
        rm = self.schema.range_map
        B = P.shape[0]
        rel = P - pos[:, None, :]
        cy, sy = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        hx = cy * rel[..., 0] + sy * rel[..., 1]
        hy = -sy * rel[..., 0] + cy * rel[..., 1]
        r = rel.norm(dim=-1)
        az = torch.atan2(hy, hx)
        el = torch.atan2(rel[..., 2], torch.sqrt(hx ** 2 + hy ** 2))
        ia = ((az + math.pi) / (2 * math.pi) * rm.n_az).long().clamp(0, rm.n_az - 1)
        lo, hi = math.radians(rm.el_min_deg), math.radians(rm.el_max_deg)
        ie = torch.floor((el - lo) / (hi - lo) * rm.n_el).long()
        ok = V & (ie >= 0) & (ie < rm.n_el) & (r < rm.max_range)
        idx = torch.where(ok, ie.clamp(0, rm.n_el - 1) * rm.n_az + ia, torch.zeros_like(ia))
        src = torch.where(ok, r, torch.full_like(r, rm.max_range))
        out = torch.full((B, rm.n_el * rm.n_az), rm.max_range, device=P.device, dtype=P.dtype)
        out = out.scatter_reduce(1, idx, src, reduce="amin", include_self=True)
        return (out / rm.max_range).reshape(B, rm.n_el, rm.n_az)

    def _privileged_ranges(self) -> torch.Tensor:
        """True horizontal ranges (incl. actors) at drone height, N_PRIV_RAYS sector centres, heading frame."""
        yaw = self.vehicle.yaw
        k = torch.arange(N_PRIV_RAYS, **self.kw)[None]
        ang = yaw[:, None] - math.pi + (k + 0.5) * (2 * math.pi / N_PRIV_RAYS)
        dirs = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        ts = torch.arange(0.1, self.schema.range_map.max_range + 1e-6, 0.1, **self.kw)
        return self._raycast(self.vehicle.pos, dirs, ts, self.t)

    # ------------------------------------------------------------------ observation
    def _obs(self) -> dict:
        sch = self.schema
        pos, yaw = self.vehicle.pos, self.vehicle.yaw
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        v = self.vehicle.vel
        vh = torch.stack([cy * v[:, 0] + sy * v[:, 1], -sy * v[:, 0] + cy * v[:, 1], v[:, 2]], 1)
        g = self._goal_seen() - pos                     # actor: sub-goal through the (drifting) VIO frame
        gh = torch.stack([cy * g[:, 0] + sy * g[:, 1], -sy * g[:, 0] + cy * g[:, 1], g[:, 2]], 1)
        dist = gh.norm(dim=1, keepdim=True)
        gh_clip = gh * torch.clamp(sch.subgoal_clip / dist.clamp_min(1e-6), max=1.0)
        proprio = torch.cat([
            vh[:, :2] / sch.v_max_xy, vh[:, 2:3] / sch.v_max_z,
            self.vehicle.gravity_body(),
            gh_clip[:, :2] / sch.subgoal_clip, gh_clip[:, 2:3] / 1.0, dist.clamp(max=sch.subgoal_clip) / sch.subgoal_clip,
            self.vehicle.omega[:, 2:3] / 2.0,
            self.prev_action,
        ], dim=1)
        assert proprio.shape[1] == sch.proprio_dim
        policy = torch.cat([self.range_hist.reshape(self.n, -1), proprio], dim=1)
        priv_r = self._privileged_ranges() / self.schema.range_map.max_range
        apos, avel, arad, _, aon = self.actor_state(self.t)
        d = torch.where(aon, (apos - pos[:, None, :2]).norm(dim=-1), torch.full_like(arad, 99.0))
        j = d.argmin(1)
        rows = torch.arange(self.n, device=self.device)
        ar = apos[rows, j] - pos[:, :2]
        av = avel[rows, j]
        has = aon.any(1).float()[:, None]
        actor_feat = torch.cat([
            torch.stack([cy * ar[:, 0] + sy * ar[:, 1], -sy * ar[:, 0] + cy * ar[:, 1]], 1) / 5.0,
            torch.stack([cy * av[:, 0] + sy * av[:, 1], -sy * av[:, 0] + cy * av[:, 1]], 1) / 2.0,
            d.min(1).values[:, None].clamp(max=5.0) / 5.0,
        ], 1) * has
        clear = (self._lookup(self.clear2d, self.scene_idx, pos[:, :2], 0.0) - self.cfg.envelope.robot_radius)[:, None]
        critic = torch.cat([policy, priv_r, self._ctg_now()[:, None] / 10.0, actor_feat, clear.clamp(-1, 3)], 1)
        return {"policy": policy, "critic": critic}

    @property
    def privileged_dim(self) -> int:
        return PRIVILEGED_DIM

    # ------------------------------------------------------------------ helpers for baselines / eval
    def decode_policy_obs(self, obs: torch.Tensor) -> dict:
        sch, rm = self.schema, self.schema.range_map
        rng = obs[:, :sch.range_dim].reshape(-1, sch.history, rm.n_el, rm.n_az)
        pro = obs[:, sch.range_dim:]
        f = {name: pro[:, i] for i, name in enumerate(sch.proprio_fields)}
        return {"ranges": rng[:, 0] * rm.max_range, "proprio": f}
