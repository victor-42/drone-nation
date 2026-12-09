"""Local-nav task, CPU/torch stand-in for the Isaac Lab task (PLAN §3.2, phase 3).

Vectorised over N envs in plain torch (works on CPU for dry runs and CI, on GPU
for speed). It implements the *same* observation / action schema
(dn_core.schemas.LocalNavSchema) and reward as the Isaac Lab task will, so
policies, PPO, checkpoints and evaluation can be developed and tested now and
the Isaac task only has to swap the scene/physics/sensor backend.

Task: fly from a random start to a sub-goal <= 5 m away (path distance) through
cluttered rooms and between walking people, without collisions, while the yaw
follows an externally given schedule (face goal / fixed / spinning): the camera
heading is not the policy's to choose (PLAN §2), so the policy must use the 360
deg ego-motion-compensated range memory.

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

from dn_core.grid import GridSpec, max_pool
from dn_core.planning.distance import DistanceField, clearance_map
from dn_core.planning.envelope import FlightEnvelope
from dn_core.schemas import LocalNavSchema
from dn_sim.scenes.indoor import IndoorSceneGenerator, SceneConfig, seeds_for_split
from dn_sim.vehicle.airframe import VehicleConfig
from dn_sim.vehicle.px4_like import PX4LikeQuad, ReducedVelocityModel
from dn_sim.vehicle.torch_math import quat_rotate, quat_rotate_inv

N_PRIV_RAYS = 16
PRIVILEGED_DIM = N_PRIV_RAYS + 1 + 5 + 1   # ranges, cost-to-go, nearest actor (rel pos, vel, dist), clearance


@dataclass
class LocalNavCameraConfig:
    n_az: int = 16
    n_el: int = 8
    hfov_deg: float = 87.0
    vfov_deg: float = 58.0
    mount_pitch_deg: float = -15.0
    max_range: float = 5.0
    min_range: float = 0.28
    sigma_base: float = 0.005
    sigma_z2: float = 0.004
    hole_prob: float = 0.03
    ray_step: float = 0.05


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
    envelope: FlightEnvelope = field(default_factory=FlightEnvelope)
    schema: LocalNavSchema = field(default_factory=LocalNavSchema)
    camera: LocalNavCameraConfig = field(default_factory=LocalNavCameraConfig)
    reward: LocalNavRewardConfig = field(default_factory=LocalNavRewardConfig)
    vehicle_model: str = "reduced"        # reduced | px4_like
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    map_resolution: float = 0.1
    control_dt: float = 0.05              # 20 Hz policy
    episode_s: float = 20.0
    subgoal_dist: tuple[float, float] = (1.5, 5.0)
    reach_radius: float = 0.3
    z_limits: tuple[float, float] = (0.5, 2.2)
    body_half_height: float = 0.12
    collision_mode: str = "hard"          # hard | soft  (curriculum: soft first, then hard)
    yaw_mode_probs: tuple[float, float, float] = (0.5, 0.3, 0.2)   # face_goal, fixed, spin
    risk_dist: float = 1.0
    reset_noise_vel: float = 0.3


# Config fields that may change while the env is running (curriculum stages). Everything else is
# baked into buffers at construction time and must not be overridden per stage.
RUNTIME_MUTABLE = ("collision_mode", "reward", "yaw_mode_probs", "subgoal_dist", "reset_noise_vel", "episode_s",
                   "reach_radius", "risk_dist")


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
        self._build_scenes()
        self._build_camera()
        if c.vehicle_model == "px4_like":
            self.vehicle = PX4LikeQuad(c.vehicle, self.n, device=self.device, seed=c.seed)
        elif c.vehicle_model == "reduced":
            self.vehicle = ReducedVelocityModel(self.n, device=self.device, seed=c.seed,
                                                tau_scale=0.3 if c.vehicle.randomization.enabled else 0.0)
        else:
            raise ValueError(c.vehicle_model)
        rm = self.schema.range_map
        # same window as LocalObstacleMemory: every frame with stamp >= now - memory_s
        self.mem_frames = int(math.floor(rm.memory_s / c.control_dt + 1e-9)) + 1
        R = self.cam_dirs.shape[0]
        self.mem_pts = torch.zeros(self.n, self.mem_frames, R, 3, **self.kw)
        self.mem_valid = torch.zeros(self.n, self.mem_frames, R, dtype=torch.bool, device=self.device)
        self.mem_idx = 0
        self.range_hist = torch.ones(self.n, self.schema.history, rm.n_el, rm.n_az, **self.kw)
        self.scene_idx = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.goal = torch.zeros(self.n, 3, **self.kw)
        self.ctg = torch.zeros(self.n, *self.grid_shape, **self.kw)
        self.t = torch.zeros(self.n, **self.kw)
        self.prev_action = torch.zeros(self.n, self.schema.action_dim, **self.kw)
        self.prev_ctg = torch.zeros(self.n, **self.kw)
        self.yaw_mode = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.yaw_param = torch.zeros(self.n, **self.kw)
        self.ep_stats = {k: torch.zeros(self.n, **self.kw) for k in ("return", "length", "min_clear")}
        self.reset_all()

    @property
    def max_steps(self) -> int:
        return int(round(self.cfg.episode_s / self.cfg.control_dt))

    # ------------------------------------------------------------------ scenes
    def _build_scenes(self):
        c = self.cfg
        gen = IndoorSceneGenerator(c.scene)
        seeds = seeds_for_split(c.split, c.n_scenes, start=c.seed * 1000)
        self.scenes = [gen.generate(s) for s in seeds]
        f = int(round(c.map_resolution / c.scene.resolution))
        specs = [sc.spec.coarsen(f) for sc in self.scenes]
        nx = max(s.shape[0] for s in specs)
        ny = max(s.shape[1] for s in specs)
        self.grid_shape = (nx, ny)
        self.res = specs[0].resolution
        S = len(self.scenes)
        height = np.zeros((S, nx, ny), dtype=np.float32)
        clear = np.zeros((S, nx, ny), dtype=np.float32)
        self.free_np = []      # inflated (radius + margin): where starts and goals are sampled
        self.nav_np = []       # collision-free (radius only): where cost-to-go is defined
        for k, sc in enumerate(self.scenes):
            h = max_pool(sc.height, f, fill=sc.ceiling)
            hp = np.full((nx, ny), sc.ceiling, dtype=np.float32)
            hp[:h.shape[0], :h.shape[1]] = h
            height[k] = hp
            clear[k] = clearance_map(c.envelope.blocking(hp), self.res)
            self.free_np.append(clear[k] >= c.envelope.inflation_radius)
            self.nav_np.append(clear[k] >= c.envelope.robot_radius)
        self.height = torch.tensor(height, **self.kw)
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

    def _build_camera(self):
        c = self.cfg.camera
        az = torch.linspace(math.radians(c.hfov_deg) / 2, -math.radians(c.hfov_deg) / 2, c.n_az)
        el = torch.linspace(math.radians(c.vfov_deg) / 2, -math.radians(c.vfov_deg) / 2, c.n_el)
        ee, aa = torch.meshgrid(el, az, indexing="ij")
        d = torch.stack([torch.cos(ee) * torch.cos(aa), torch.cos(ee) * torch.sin(aa), torch.sin(ee)], -1).reshape(-1, 3)
        p = math.radians(-c.mount_pitch_deg)
        rp = torch.tensor([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        self.cam_dirs = (d @ rp.T).to(**self.kw)          # in the body frame (FLU), mount pitch applied
        self.cam_az = aa.reshape(-1).to(**self.kw)         # ray angles in the camera frame
        self.cam_el = ee.reshape(-1).to(**self.kw)
        self.cam_ts = torch.arange(c.ray_step, c.max_range + 1e-6, c.ray_step, **self.kw)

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
        ids = torch.arange(self.n, device=self.device) if ids is None else ids
        pts = origin[:, None, None, :] + dirs[:, :, None, :] * ts[None, None, :, None]    # (B,R,S,3)
        sc = self.scene_idx[ids]
        h = self._lookup(self.height, sc[:, None, None], pts[..., :2], 1e3)
        z = pts[..., 2]
        solid = (z < h) | (z <= 0.0) | (z >= self.ceiling[sc][:, None, None])
        apos, _, arad, aheight, aon = self.actor_state(t, ids)
        for j in range(apos.shape[1]):
            d2 = ((pts[..., :2] - apos[:, None, None, j]) ** 2).sum(-1)
            solid |= (d2 < arad[:, j, None, None] ** 2) & (z < aheight[:, j, None, None]) & aon[:, j, None, None]
        hit = solid.any(-1)
        first = torch.argmax(solid.to(torch.int8), dim=-1)
        return torch.where(hit, ts[first], ts[-1].expand_as(first.to(ts.dtype)))

    # ------------------------------------------------------------------ reset
    def reset_all(self):
        ids = torch.arange(self.n, device=self.device)
        self._reset(ids)
        self._sense(ids, fresh=True)
        return self._obs()

    def _reset(self, ids: torch.Tensor):
        c = self.cfg
        if len(ids) == 0:
            return
        starts, goals, yaws = [], [], []
        for k in ids.tolist():
            s = int(self.rng.integers(len(self.scenes)))
            self.scene_idx[k] = s
            free = self.free_np[s]
            for _ in range(50):
                cells = np.argwhere(free)
                st = cells[int(self.rng.integers(len(cells)))]
                field_ = DistanceField(free, self._spec_of(s), st)
                ok = np.argwhere((field_.dist >= c.subgoal_dist[0]) & (field_.dist <= c.subgoal_dist[1]))
                if len(ok):
                    gl = ok[int(self.rng.integers(len(ok)))]
                    break
            else:
                raise RuntimeError("could not sample a start/goal pair")
            self.ctg[k] = torch.tensor(self._cost_to_go(s, gl), **self.kw)
            z0 = c.envelope.cruise_z + float(self.rng.uniform(-0.2, 0.2))
            zg = c.envelope.cruise_z + float(self.rng.uniform(-0.3, 0.3))
            starts.append([(st[0] + 0.5) * self.res, (st[1] + 0.5) * self.res, z0])
            goals.append([(gl[0] + 0.5) * self.res, (gl[1] + 0.5) * self.res, zg])
            yaws.append(float(self.rng.uniform(-math.pi, math.pi)))
            mode = int(self.rng.choice(3, p=np.array(c.yaw_mode_probs) / sum(c.yaw_mode_probs)))
            self.yaw_mode[k] = mode
            self.yaw_param[k] = float(self.rng.uniform(-math.pi, math.pi)) if mode == 1 else \
                float(self.rng.choice([-0.6, 0.6]))
        starts_t = torch.tensor(starts, **self.kw)
        vel0 = torch.zeros(len(ids), 3, **self.kw)
        vel0[:, :2] = (torch.rand(len(ids), 2, generator=self.tgen, **self.kw) * 2 - 1) * c.reset_noise_vel
        self.vehicle.reset(ids, pos=starts_t, yaw=torch.tensor(yaws, **self.kw), vel=vel0)
        self.goal[ids] = torch.tensor(goals, **self.kw)
        self.t[ids] = 0
        self.prev_action[ids] = 0
        self.mem_valid[ids] = False
        self.range_hist[ids] = 1.0
        for k in self.ep_stats:
            self.ep_stats[k][ids] = 0
        self.ep_stats["min_clear"][ids] = 10.0
        self.prev_ctg[ids] = self._ctg_now()[ids]

    def _cost_to_go(self, s: int, goal_ij) -> np.ndarray:
        """Dijkstra cost-to-go over the *collision-free* mask (not the inflated one), so there is no
        reward cliff in the band between planning margin and real collision. Cells outside the mask
        get the value of their nearest reachable cell plus the distance to it (smooth, finite)."""
        nav = self.nav_np[s]
        field_ = DistanceField(nav, self._spec_of(s), goal_ij)
        d = field_.dist
        ok = np.isfinite(d)
        if not ok.all():
            dist, (ii, jj) = ndimage.distance_transform_edt(~ok, return_indices=True)
            d = np.where(ok, d, d[ii, jj] + dist * self.res)
        return d.astype(np.float32)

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
        yaw_sp, yaw_rate = self._yaw_command()
        self.vehicle.step(v_w, yaw_sp, yaw_rate, c.control_dt)
        self.t += c.control_dt

        pos = self.vehicle.pos
        coll, penetration, out_of_bounds = self._collision(pos)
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
            }
            self._reset(ids)
            self._sense(ids, fresh=True)
        return self._obs(), reward, done, extras

    def _yaw_command(self):
        nan = torch.full((self.n,), float("nan"), **self.kw)
        to_goal = torch.atan2(self.goal[:, 1] - self.vehicle.pos[:, 1], self.goal[:, 0] - self.vehicle.pos[:, 0])
        yaw_sp = torch.where(self.yaw_mode == 0, to_goal, torch.where(self.yaw_mode == 1, self.yaw_param, nan))
        yaw_rate = torch.where(self.yaw_mode == 2, self.yaw_param, torch.zeros_like(self.yaw_param))
        return yaw_sp, yaw_rate

    def _collision(self, pos: torch.Tensor):
        c = self.cfg
        ix, iy, inb = self._cell(pos[:, :2])
        cx = (ix[:, None] + self.body_offsets[None, :, 0]).clamp(0, self.grid_shape[0] - 1)
        cy = (iy[:, None] + self.body_offsets[None, :, 1]).clamp(0, self.grid_shape[1] - 1)
        h = self.height[self.scene_idx[:, None], cx, cy].max(1).values
        z_bottom = pos[:, 2] - c.body_half_height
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
        idx = torch.arange(self.n, device=self.device)
        horiz = self._lookup(self.ctg, idx, pos[:, :2], 50.0)
        return horiz + (self.goal[:, 2] - pos[:, 2]).abs()

    # ------------------------------------------------------------------ sensing
    def _sense(self, ids: torch.Tensor | None = None, fresh: bool = False):
        """Ray-cast the depth camera for envs `ids` (all if None), update their point memory and range
        history. `fresh=True` (after a reset): overwrite the current frame slot and fill the whole
        history with the new range map instead of pushing it."""
        c = self.cfg.camera
        all_ids = torch.arange(self.n, device=self.device)
        ids = all_ids if ids is None else ids
        if len(ids) == 0:
            return
        pos = self.vehicle.pos[ids]
        quat = self.vehicle.quat[ids]
        dirs = quat_rotate(quat[:, None, :].expand(-1, self.cam_dirs.shape[0], -1),
                           self.cam_dirs[None].expand(len(ids), -1, -1))          # full attitude
        dist = self._raycast(pos, dirs, self.cam_ts, self.t[ids], ids)
        hit = dist < self.cam_ts[-1] - 1e-6
        noise = torch.randn(dist.shape, generator=self.tgen, **self.kw) * (c.sigma_base + c.sigma_z2 * dist ** 2)
        dist = torch.where(hit, dist + noise, dist)
        valid_ray = torch.rand(dist.shape, generator=self.tgen, **self.kw) >= c.hole_prob
        valid = hit & (dist >= c.min_range) & valid_ray
        pts = pos[:, None, :] + dirs * dist[..., None]
        if not fresh:
            self._clear_memory(ids, pos, quat, dist, valid_ray)
            slot = self.mem_idx
        else:
            slot = (self.mem_idx - 1) % self.mem_frames
        self.mem_pts[ids, slot] = pts
        self.mem_valid[ids, slot] = valid
        if not fresh and len(ids) == self.n:
            self.mem_idx = (self.mem_idx + 1) % self.mem_frames
        rm = self._bin_memory(ids, pos, self.vehicle.yaw[ids])
        if fresh:
            self.range_hist[ids] = rm[:, None].expand(-1, self.schema.history, -1, -1)
        else:
            hist = self.range_hist[ids]
            self.range_hist[ids] = torch.cat([rm[:, None], hist[:, :-1]], dim=1)

    def _clear_memory(self, ids, pos, quat, dist, valid_ray, tol: float = 0.2):
        """Drop memory points that the new frame sees through: the nearest (valid) ray, within half a ray
        spacing of the point's bearing, measured clearly beyond it. (The real camera is dense, so its
        LocalObstacleMemory uses a fixed small cone; here the cone is the sparse sim ray spacing.)"""
        c = self.cfg.camera
        P = self.mem_pts[ids].reshape(len(ids), -1, 3)
        rel = P - pos[:, None, :]
        # world -> body -> camera (undo the mount pitch)
        b = quat_rotate_inv(quat[:, None, :].expand(-1, rel.shape[1], -1), rel)
        p = math.radians(-c.mount_pitch_deg)
        cx = math.cos(p) * b[..., 0] - math.sin(p) * b[..., 2]
        cz = math.sin(p) * b[..., 0] + math.cos(p) * b[..., 2]
        cy = b[..., 1]
        r = rel.norm(dim=-1)
        az = torch.atan2(cy, cx)
        el = torch.atan2(cz, torch.sqrt(cx ** 2 + cy ** 2))
        ha, hv = math.radians(c.hfov_deg) / 2, math.radians(c.vfov_deg) / 2
        ia = torch.round((ha - az) / (2 * ha) * (c.n_az - 1)).long()
        ie = torch.round((hv - el) / (2 * hv) * (c.n_el - 1)).long()
        inside = (cx > 0) & (ia >= 0) & (ia < c.n_az) & (ie >= 0) & (ie < c.n_el)
        ray = ie.clamp(0, c.n_el - 1) * c.n_az + ia.clamp(0, c.n_az - 1)
        half_az = 2 * ha / max(1, c.n_az - 1) / 2 + 1e-6
        half_el = 2 * hv / max(1, c.n_el - 1) / 2 + 1e-6
        close = ((az - self.cam_az[ray]).abs() <= half_az) & ((el - self.cam_el[ray]).abs() <= half_el)
        ray_d = torch.gather(dist, 1, ray)
        ray_ok = torch.gather(valid_ray, 1, ray)
        see_through = inside & close & ray_ok & (ray_d > r + tol)
        self.mem_valid[ids] &= ~see_through.reshape(len(ids), self.mem_frames, -1)

    def _bin_memory(self, ids, pos, yaw) -> torch.Tensor:
        rm = self.schema.range_map
        B = len(ids)
        P = self.mem_pts[ids].reshape(B, -1, 3)
        V = self.mem_valid[ids].reshape(B, -1)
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
        out = torch.full((B, rm.n_el * rm.n_az), rm.max_range, **self.kw)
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
        g = self.goal - pos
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
