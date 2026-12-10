"""Abstract search env (Tier 0, PLAN §3.5): decision-level, no physics, CPU only.

One `step` = one planner decision: the planner picks a candidate (or, for the
oracle, passes a `Goal`), the drone flies the shortest *true* free-space path
there at cruise speed (standing in for local nav + PX4) while the range sensors (AOS 7 rig),
the noisy-GT detector and the world model run every `sense_dt` seconds.

The planner only ever sees what a real drone would have (world-model-derived
candidates + features). Ground truth is used for flight, sensing and scoring,
and exposed via `privileged()` for oracles, critics and evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from dn_core.geometry import angle_diff, wrap_to_pi
from dn_core.grid import max_pool
from dn_core.interfaces import Goal
from dn_core.mapping.world_model import WorldModel, WorldModelConfig
from dn_core.planning.candidates import (
    GLOBAL_DIM,
    Candidate,
    CandidateConfig,
    CandidateGenerator,
    build_observation,
    min_view_distance,
)
from dn_core.planning.distance import DistanceField, nearest_free_cell, path_length, shortcut_path
from dn_core.planning.envelope import FlightEnvelope
from dn_core.raycast import line_of_sight
from dn_core.sensor_rig import SensorRigConfig
from dn_sim.scenes.indoor import IndoorSceneGenerator, Scene, SceneConfig
from dn_sim.scenes.solvability import check_solvability, generate_solvable
from dn_sim.sensors.depth import DepthCamera, DepthCameraConfig, camera_rotation
from dn_sim.sensors.detector import DetectorConfig, NoisyGTDetector
from dn_sim.sensors.range_rig import RangeRig


@dataclass
class SearchRewardConfig:
    found: float = 10.0
    false_confirm: float = -5.0
    seen_cell: float = 0.01
    time_per_s: float = -0.02
    all_found: float = 5.0


@dataclass
class SearchEnvConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    envelope: FlightEnvelope = field(default_factory=FlightEnvelope)
    # range sensing for mapping / coverage / occlusion (ADR 0010): "rig" = the AOS 7 sensor rig (policy sensors;
    # the front ToF at `rig_front_zones` resolution - the real 240x180 px image is dense, the 16x12 zones are
    # the local policy's binning), "camera" = the previous D435-like depth camera `depth` (ablation)
    sensing: str = "rig"
    rig_front_zones: tuple[int, int] = (48, 36)
    depth: DepthCameraConfig = field(default_factory=lambda: DepthCameraConfig(n_az=48, n_el=18))
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    # map bounds around the start (m). Must cover the largest scene from any start (scenes <= 16 x 13 m).
    map_half_extent: float = 20.0
    # ABLATION ONLY: size the map from the scene (privileged; the old behaviour). Never for real results.
    map_bounds_from_scene: bool = False
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    reward: SearchRewardConfig = field(default_factory=SearchRewardConfig)
    flight_resolution_factor: int = 2      # true flight map = scene res * factor
    speed: float = 1.5                     # m/s cruise (PLAN §8 decision 3)
    yaw_rate_max: float = 1.5              # rad/s
    sense_dt: float = 0.25                 # s between sensor frames
    time_budget: float = 300.0             # s
    max_leg_time: float = 12.0             # s; replanning period
    # Reachability is decided on the ground-truth flight map (a real drone only learns it by trying).
    # Charge a realistic discovery cost so the planner does not learn true reachability for free.
    unreachable_penalty_s: float = 4.0
    max_decisions: int = 300
    replan_on_new_hypothesis: bool = True
    found_match_radius: float = 0.7
    oracle_view_distance: tuple[float, float] = (0.8, 2.2)
    dwell_time: float = 0.5                # s hovering at the goal (look) before the next decision
    dwell_time_verify: float = 1.25        # longer look when verifying a detection
    require_solvable: bool = True
    exhausted_after: int = 6               # consecutive decisions without new information -> done


class AbstractSearchEnv:
    def __init__(self, cfg: SearchEnvConfig | None = None):
        self.cfg = cfg or SearchEnvConfig()
        c = self.cfg
        self.scene_gen = IndoorSceneGenerator(c.scene)
        self.camera = DepthCamera(c.depth)
        if c.sensing not in ("rig", "camera"):
            raise ValueError(f"sensing must be 'rig' or 'camera', got {c.sensing!r}")
        rig = SensorRigConfig()
        rig.sensors = [replace(s, n_az=c.rig_front_zones[0], n_el=c.rig_front_zones[1]) if s.name == "front_tof"
                       else s for s in rig.sensors]
        self.rig = RangeRig(rig)
        self.detector = NoisyGTDetector(c.detector)
        self.cand_gen = CandidateGenerator(c.candidates)
        self.scene: Scene = None  # type: ignore[assignment]  # set by reset()

    # ------------------------------------------------------------------ API
    def reset(self, seed: int, scene: Scene | None = None) -> dict:
        c = self.cfg
        self.episode_seed = seed
        self.rng = np.random.default_rng(seed + 7919)
        if scene is not None:
            self.scene = scene
        elif c.require_solvable:
            self.scene, _, _ = generate_solvable(self.scene_gen, seed, c.envelope)
        else:
            self.scene = self.scene_gen.generate(seed)
        sc = self.scene
        # ground-truth flight map (stands in for "local nav + PX4 get you there without collision")
        f = c.flight_resolution_factor
        self.flight_spec = sc.spec.coarsen(f)
        self.flight_free = c.envelope.free_mask(max_pool(sc.height, f, fill=sc.ceiling), self.flight_spec.resolution)

        if c.map_bounds_from_scene:
            self.wm = WorldModel(sc.spec.extent, c.envelope, c.world_model)
        else:
            self.wm = WorldModel.around(sc.start_position[:2], c.map_half_extent, c.envelope, c.world_model)
        self.cand_gen.reset()
        self.position = sc.start_position.copy()
        self.position[2] = c.envelope.cruise_z
        self.yaw = float(sc.start_yaw)
        self.time = 0.0
        self.decisions = 0
        self.path_travelled = 0.0
        self.found: dict[int, float] = {}
        self.false_confirms = 0
        self.duplicate_confirms = 0
        self.no_info_streak = 0
        self._det_queue: list[tuple] = []   # (deliver_time, cam_pos, cam_rot, detections, depth)
        self.trajectory = [self.position.copy()]
        self.wm.occ.mark_free_disk(self.position[:2], c.envelope.inflation_radius + 0.1)
        # initial look-around: one full turn on the spot (a real mission would do the same after takeoff)
        self._rotate_to(self.yaw + 2 * math.pi - 1e-3, full_turn=True)
        return self._observe()

    def step(self, action: int | Goal) -> tuple[dict, float, bool, dict]:
        c = self.cfg
        cand = None if isinstance(action, Goal) else self.candidates[self._check_index(int(action))]
        goal = action if isinstance(action, Goal) else self._goal_of(int(action))
        t0, seen0, found0, false0 = self.time, int(self.wm.coverage.seen.sum()), len(self.found), self.false_confirms
        known0 = int(self.wm.occ.known_mask().sum())
        fused0 = self.wm.belief.n_fused
        event = self._fly(goal)
        if cand is not None:
            self.cand_gen.feedback(cand, self.wm, event)
        if goal.scan_on_arrival and event == "arrived":
            self._rotate_to(self.yaw + 2 * math.pi - 1e-3, full_turn=True)
        self.decisions += 1
        new_seen = int(self.wm.coverage.seen.sum()) - seen0
        new_found = len(self.found) - found0
        new_false = self.false_confirms - false0
        new_known = int(self.wm.occ.known_mask().sum()) - known0
        r = c.reward
        reward = (r.found * new_found + r.false_confirm * new_false + r.seen_cell * new_seen
                  + r.time_per_s * (self.time - t0))
        all_found = len(self.found) == len(self.scene.objects)
        if all_found:
            reward += r.all_found
        progressed = new_seen > 0 or new_known > 0 or new_found > 0 or self.wm.belief.n_fused > fused0
        self.no_info_streak = 0 if progressed else self.no_info_streak + 1
        done_reason = None
        if all_found:
            done_reason = "all_found"
        elif self.time >= c.time_budget:
            done_reason = "time_budget"
        elif self.decisions >= c.max_decisions:
            done_reason = "max_decisions"
        elif self.no_info_streak >= c.exhausted_after:
            done_reason = "exhausted"
        obs = self._observe()
        info = {"event": event, "new_found": new_found, "new_seen": new_seen, "goal_kind": goal.kind,
                "time": self.time, "done_reason": done_reason}
        if done_reason:
            info["metrics"] = self.metrics()
        return obs, float(reward), done_reason is not None, info

    def metrics(self) -> dict:
        n = len(self.scene.objects)
        times = sorted(self.found.values())
        return {
            "seed": self.episode_seed, "scene_seed": self.scene.seed, "split": self.scene.split,
            "duplicate_confirms": self.duplicate_confirms,
            "n_objects": n, "n_found": len(self.found), "found_fraction": len(self.found) / max(1, n),
            "time_to_first": times[0] if times else None,
            "time_to_all": times[-1] if len(times) == n and n else None,
            "time": self.time, "path_length": self.path_travelled, "decisions": self.decisions,
            "false_confirms": self.false_confirms,
            "seen_fraction": self.wm.coverage.seen_fraction(),
            "known_fraction": self._known_fraction_of_scene(),
            "collisions": 0,   # abstract env flies collision-free paths by construction
        }

    def _known_fraction_of_scene(self) -> float:
        """Evaluation only (uses the scene): share of the scene's free floor the occupancy map knows."""
        occ = self.wm.occ
        ij = np.argwhere(np.ones(occ.spec.shape, dtype=bool))
        xy = occ.spec.cell_to_world(ij)
        sij = self.scene.spec.world_to_cell(xy)
        inside = self.scene.spec.in_bounds(sij)
        sc = self.scene.spec.clip(sij)
        free = inside & (self.scene.height[sc[:, 0], sc[:, 1]] < self.scene.ceiling - 1e-6)
        known = occ.known_mask().reshape(-1)
        return float((known & free).sum() / max(1, free.sum()))

    # ------------------------------------------------------------------ privileged info
    def privileged(self) -> dict:
        """Ground truth for oracles / critics / evaluation. Never feed this to an actor."""
        c = self.cfg
        unfound = [o.id for o in self.scene.objects if o.id not in self.found]
        start = nearest_free_cell(self.flight_free, self.flight_spec.world_to_cell(self.position[:2]), 10)
        views = {}
        if start is not None and unfound:
            field_ = DistanceField(self.flight_free, self.flight_spec, start)
            xx, yy = self.flight_spec.cell_centers()
            for oid in unfound:
                obj = self.scene.objects[oid]
                d = np.hypot(xx - obj.position[0], yy - obj.position[1])
                lo, hi = c.oracle_view_distance
                dz = c.envelope.cruise_z - obj.position[2]
                lo = max(lo, min_view_distance(dz, c.detector.mount_pitch_deg, c.detector.vfov_deg))
                # stay inside the belief's 3D confirmation range (same geometry rule as verify views)
                h3 = c.candidates.confirm_range ** 2 - dz ** 2
                hi = min(hi, math.sqrt(h3)) if h3 > 0 else lo
                ring = np.isfinite(field_.dist) & (d >= lo) & (d <= max(hi, lo + 0.2))
                if not ring.any():
                    continue
                cells = np.argwhere(ring)
                order = np.argsort(field_.dist[ring])
                if len(order) > 200:          # cheapest first, but spread over the whole ring
                    order = np.concatenate([order[:100], order[100::max(1, (len(order) - 100) // 100)]])
                cams = np.concatenate([self.flight_spec.cell_to_world(cells[order]),
                                       np.full((len(order), 1), c.envelope.cruise_z)], axis=1)
                los = line_of_sight(self.scene.height, self.scene.spec, cams, obj.position,
                                    end_tolerance=min(0.15, obj.size / 2), ceiling=self.scene.ceiling)
                if not los.any():
                    continue
                k = int(np.argmax(los))
                views[oid] = {"position": cams[k], "look_at": obj.position.copy(),
                              "path_cost": float(field_.dist[tuple(cells[order[k]])])}
        return {"unfound_objects": unfound, "object_views": views,
                "objects": [(o.id, o.position.copy()) for o in self.scene.objects]}

    # ------------------------------------------------------------------ internals
    def _observe(self) -> dict:
        cands, _ = self.cand_gen.generate(self.wm, self.position, self.yaw, self.rng)
        self.candidates: list[Candidate] = cands
        return build_observation(cands, self.wm, self.position, self.yaw, self.time, self.cfg.time_budget,
                                 self.cfg.candidates.max_candidates)

    def _check_index(self, idx: int) -> int:
        if not (0 <= idx < len(self.candidates)):
            raise IndexError(f"action {idx} out of range for {len(self.candidates)} candidates")
        return idx

    def _goal_of(self, idx: int) -> Goal:
        cd = self.candidates[self._check_index(idx)]
        return Goal(stamp=self.time, position=cd.position.copy(),
                    look_at=None if cd.look_at is None else cd.look_at.copy(), yaw=cd.yaw,
                    kind=cd.kind, candidate_id=cd.id, scan_on_arrival=False)

    def _fly(self, goal: Goal) -> str:
        c = self.cfg
        spec, free = self.flight_spec, self.flight_free
        start = nearest_free_cell(free, spec.world_to_cell(self.position[:2]), 10)
        target = nearest_free_cell(free, spec.world_to_cell(goal.position[:2]), 15)
        if start is None or target is None:
            self._penalty_ticks()
            return "unreachable"
        field_ = DistanceField(free, spec, start)
        cells = field_.path_to(target)
        if cells is None:
            self._penalty_ticks()
            return "unreachable"
        pts = spec.cell_to_world(cells)
        pts[0] = self.position[:2]
        pts = shortcut_path(free, spec, pts)
        total = path_length(pts)
        step = c.speed * c.sense_dt
        n = max(1, int(math.ceil(total / step))) if total > 1e-6 else 0
        seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        leg_start = self.time
        n_hyp0 = len(self.wm.belief.unresolved())
        for k in range(1, n + 1):
            s = min(total, k * step)
            j = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg_len) - 1)
            frac = (s - cum[j]) / max(seg_len[j], 1e-9)
            xy = pts[j] + (pts[j + 1] - pts[j]) * frac
            travel_dir = math.atan2(pts[j + 1][1] - pts[j][1], pts[j + 1][0] - pts[j][0])
            desired = self._desired_yaw(goal, xy, travel_dir, total - s)
            self.yaw = float(wrap_to_pi(self.yaw + np.clip(angle_diff(desired, self.yaw),
                                                           -c.yaw_rate_max * c.sense_dt, c.yaw_rate_max * c.sense_dt)))
            self.path_travelled += float(np.linalg.norm(xy - self.position[:2]))
            self.position = np.array([xy[0], xy[1], c.envelope.cruise_z])
            self.trajectory.append(self.position.copy())
            self._tick()
            if len(self.found) == len(self.scene.objects) or self.time >= c.time_budget:
                return "terminal"
            if c.replan_on_new_hypothesis and len(self.wm.belief.unresolved()) > n_hyp0 and goal.kind != "verify":
                return "new_hypothesis"
            if self.time - leg_start >= c.max_leg_time:
                return "leg_timeout"
        final_yaw = self._desired_yaw(goal, self.position[:2], self.yaw, 0.0)
        self._rotate_to(final_yaw)
        dwell = c.dwell_time_verify if goal.kind in ("verify", "oracle") else c.dwell_time
        for _ in range(max(1, int(round(dwell / c.sense_dt)))):
            if self.time >= c.time_budget or len(self.found) == len(self.scene.objects):
                break
            self._tick()
        return "arrived"

    def _desired_yaw(self, goal: Goal, xy, travel_dir: float, remaining: float) -> float:
        if goal.look_at is not None:
            d = goal.look_at[:2] - np.asarray(xy)[:2]
            if np.hypot(*d) > 0.2:
                return math.atan2(d[1], d[0])
        if goal.yaw is not None and remaining < 1.5:
            return float(goal.yaw)
        return travel_dir

    def _rotate_to(self, target_yaw: float, full_turn: bool = False):
        c = self.cfg
        max_step = c.yaw_rate_max * c.sense_dt
        if full_turn:
            remaining = 2 * math.pi
            while remaining > 1e-6 and self.time < c.time_budget:
                d = min(max_step, remaining)
                self.yaw = float(wrap_to_pi(self.yaw + d))
                remaining -= d
                self._tick()
            return
        for _ in range(int(math.ceil(math.pi / max_step)) + 1):
            d = float(angle_diff(target_yaw, self.yaw))
            if abs(d) < 1e-3 or self.time >= c.time_budget:
                break
            self.yaw = float(wrap_to_pi(self.yaw + np.clip(d, -max_step, max_step)))
            self._tick()

    def _penalty_ticks(self):
        for _ in range(max(1, int(round(self.cfg.unreachable_penalty_s / self.cfg.sense_dt)))):
            self._tick()

    def _tick(self):
        c = self.cfg
        self.time += c.sense_dt
        sc = self.scene
        rot_det = camera_rotation(self.yaw, c.detector.mount_pitch_deg)
        t_act = self.time if sc.dynamic_actors else None
        if c.sensing == "rig":
            # every rig sensor maps; coverage ('searched') counts returns inside the detection camera frustum;
            # the front ToF frame is the occlusion reference of the belief update
            frames = self.rig.capture(sc, self.position, self.yaw, stamp=self.time, rng=self.rng, t=t_act)
            for f in frames:
                self.wm.integrate(f, rot_det, [], None)
            depth = frames[0]
        else:
            rot_depth = camera_rotation(self.yaw, c.depth.mount_pitch_deg)
            depth = self.camera.capture(sc, self.position, self.yaw, stamp=self.time, rng=self.rng, t=t_act)
            self.wm.integrate(depth, rot_depth, [], None)
        dets = self.detector.detect(sc, self.position, self.yaw, stamp=self.time, rng=self.rng)
        self._det_queue.append((self.time + c.detector.latency, self.position.copy(), rot_det, dets, depth))
        while self._det_queue and self._det_queue[0][0] <= self.time + 1e-9:
            _, pos, rot, dets_, depth_ = self._det_queue.pop(0)
            confirmed = self.wm.belief.update(dets_, pos, rot, depth_)
            for hid in confirmed:
                self._score_confirmation(hid)

    def _score_confirmation(self, hid: int):
        h = self.wm.belief.hypotheses[hid]
        r = self.cfg.found_match_radius
        dists = {o.id: float(np.linalg.norm(o.position - h.position)) for o in self.scene.objects}
        unfound = [(d, oid) for oid, d in dists.items() if d < r and oid not in self.found]
        if unfound:
            self.found[min(unfound)[1]] = self.time
        elif any(d < r for d in dists.values()):
            self.duplicate_confirms += 1      # second hypothesis of an already found object: neutral
        else:
            self.false_confirms += 1


def run_episode(env: AbstractSearchEnv, planner, seed: int) -> dict:
    """Run one episode with a planner from dn_core.planning.planners. Returns the metrics dict."""
    from dn_core.planning.planners import OraclePlanner, PlannerContext

    env.reset(seed)
    planner.reset(np.random.default_rng(seed + 1))
    done, info = False, {}
    while not done:
        ctx = PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm,
                             env.privileged() if isinstance(planner, OraclePlanner) else None)
        if isinstance(planner, OraclePlanner):
            goal = planner.goal(ctx)
            if goal is None:           # nothing reachable left for the oracle: fall back to exploring
                goal = env._goal_of(0)
            _, _, done, info = env.step(goal)
        else:
            _, _, done, info = env.step(planner.select(ctx))
    m = info["metrics"]
    m["planner"] = planner.name
    m["done_reason"] = info["done_reason"]
    return m


__all__ = ["AbstractSearchEnv", "SearchEnvConfig", "run_episode", "GLOBAL_DIM", "check_solvability"]
