"""Abstract search env (Tier 0, PLAN §3.5): decision-level, no physics, CPU only.

One `step` = one planner decision: the planner picks a candidate (or, for the
oracle, passes a `Goal`), the drone flies the shortest *true* free-space path
there at cruise speed (standing in for local nav + PX4) while the range sensors (AOS 7 rig),
the noisy-GT detector and the world model run every `sense_dt` seconds.

The planner only ever sees what a real drone would have (world-model-derived
candidates + features, the belief grid). Ground truth is used for flight, sensing
and scoring, and exposed via `privileged()` / `teacher_costs()` for oracles,
teachers, critics and evaluation.

Search v2 (ADR 0012): bears are placed by `ScenePriorSpec` (placement prior), a
`BeliefGrid` is updated from the delayed detector frames, legs can fail with the
local-nav abort model (`NavModelConfig`), and the observation is
`dn_core.search.observation` (obs_version 2). obs_version 1 keeps the old
candidate-token observation for the v1 scorer.
"""
from __future__ import annotations

import dataclasses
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
from dn_core.search.belief_grid import BeliefGrid, BeliefGridConfig
from dn_core.search.observation import NavModelConfig, SearchObsBuilder, SearchV2Schema
from dn_core.search.priors import ScenePriorSpec, room_type_from_furniture
from dn_core.sensor_rig import SensorRigConfig
from dn_sim.scenes.indoor import CATALOG, IndoorSceneGenerator, Scene, SceneConfig, SceneObject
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
    # remote detector on first hardware: ~0.3 s from exposure to detection (ADR 0008 / 0012)
    detector: DetectorConfig = field(default_factory=lambda: DetectorConfig(latency=0.3))
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    # map bounds around the start (m). Must cover the largest scene from any start (scenes <= 16 x 13 m).
    map_half_extent: float = 20.0
    # ABLATION ONLY: size the map from the scene (privileged; the old behaviour). Never for real results.
    map_bounds_from_scene: bool = False
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    reward: SearchRewardConfig = field(default_factory=SearchRewardConfig)
    flight_resolution_factor: int = 2      # true flight map = scene res * factor
    speed: float = 1.25                    # m/s cruise; local-nav eval average (NavModelConfig)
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
    # --- search v2 (ADR 0012) ---
    obs_version: int = 2
    belief: BeliefGridConfig = field(default_factory=BeliefGridConfig)
    placement: ScenePriorSpec = field(default_factory=ScenePriorSpec)
    nav: NavModelConfig = field(default_factory=NavModelConfig)
    nav_failures: bool = True              # legs abort with the local-nav failure model
    map_size: int = 64                     # scorer map crop (cells of map_resolution)
    map_resolution: float = 0.4
    record_messages: bool = False          # keep the onboard sensor messages (tests: obs replay)
    teacher_view_radius: float = 1.5       # teacher: a bear counts as reached within this path distance


# curriculum stages (ADR 0012 §4): overrides on top of SearchEnvConfig
STAGES: dict[str, list[str]] = {
    "room": ["scene.size_x=[4.5, 6.5]", "scene.size_y=[4.0, 6.0]", "scene.max_rooms=1",
             "scene.furniture_per_room=[3, 6]", "scene.num_objects=[1, 3]", "time_budget=120"],
    "flat": [],
    "large": ["scene.size_x=[16.0, 22.0]", "scene.size_y=[12.0, 16.0]", "scene.max_rooms=9",
              "scene.num_objects=[4, 6]", "time_budget=480", "map_half_extent=24", "max_decisions=400"],
}


def stage_overrides(stage: str) -> list[str]:
    if stage not in STAGES:
        raise KeyError(f"unknown stage {stage!r}; known: {sorted(STAGES)}")
    return list(STAGES[stage])


# ----------------------------------------------------------------------------- placement prior (sim only)
def place_objects_with_prior(scene: Scene, spec: ScenePriorSpec, rng: np.random.Generator,
                             scene_cfg: SceneConfig) -> list[SceneObject] | None:
    """Re-place the scene's bears with the placement prior (same count). None if it fails."""
    n = len(scene.objects)
    kinds_by_room: dict[int, list[str]] = {r.id: [] for r in scene.rooms}
    for b in scene.boxes:
        kinds_by_room.setdefault(b.room, []).append(b.kind)
    rtype = {rid: room_type_from_furniture(k, rng, spec) for rid, k in kinds_by_room.items()}
    rw = {rid: spec.room_weight.get(t, 1.0) for rid, t in rtype.items()}
    supports_kind = {k.name for k in CATALOG if k.supports_objects}
    supports = [b for b in scene.boxes if b.kind in supports_kind and b.z1 <= spec.max_support_height]
    w_sup = np.array([spec.support_weight.get(b.kind, 0.5) * rw.get(b.room, 1.0) for b in supports])
    w_box = np.array([rw.get(b.room, 1.0) for b in scene.boxes])
    w_room = np.array([rw.get(r.id, 1.0) * r.area for r in scene.rooms])
    modes = ("on_furniture", "beside_furniture", "hidden", "open_floor")
    p = np.array([spec.p_on_furniture, spec.p_beside_furniture, spec.p_hidden, spec.p_open_floor], float)
    p /= p.sum()
    height, sspec = scene.height, scene.spec
    out: list[SceneObject] = []

    def solid_at(xy, z) -> bool:
        ij = sspec.world_to_cell(np.asarray(xy, float))
        if not sspec.in_bounds(ij):
            return True
        return bool(height[ij[0], ij[1]] > z)

    for _ in range(n * 80):
        if len(out) >= n:
            break
        size = float(rng.uniform(*scene_cfg.object_size))
        mode = modes[int(rng.choice(4, p=p))]
        pos, room = None, -1
        if mode == "on_furniture" and len(supports):
            b = supports[int(rng.choice(len(supports), p=w_sup / w_sup.sum()))]
            if b.x1 - b.x0 < size or b.y1 - b.y0 < size:
                continue
            pos = np.array([rng.uniform(b.x0 + size / 2, b.x1 - size / 2),
                            rng.uniform(b.y0 + size / 2, b.y1 - size / 2), b.z1 + size / 2])
            room = b.room
        elif mode in ("beside_furniture", "hidden") and len(scene.boxes):
            b = scene.boxes[int(rng.choice(len(scene.boxes), p=w_box / w_box.sum()))]
            for _try in range(8):
                side = int(rng.integers(4))
                off = size / 2 + float(rng.uniform(0.03, 0.2))
                normal = [np.array([0, -1.0]), np.array([0, 1.0]), np.array([-1.0, 0]), np.array([1.0, 0])][side]
                if side < 2:
                    xy = np.array([rng.uniform(b.x0, b.x1), (b.y0 - off) if side == 0 else (b.y1 + off)])
                else:
                    xy = np.array([(b.x0 - off) if side == 2 else (b.x1 + off), rng.uniform(b.y0, b.y1)])
                if mode == "hidden":
                    # partly hidden: a wall / other furniture within hidden_max_gap behind the bear
                    probe = [xy + normal * (size / 2 + g) for g in np.linspace(0.05, spec.hidden_max_gap, 6)]
                    if not any(solid_at(q, 0.5) for q in probe):
                        continue
                pos = np.array([xy[0], xy[1], size / 2])
                break
            room = b.room
        elif mode == "open_floor":
            r = scene.rooms[int(rng.choice(len(scene.rooms), p=w_room / w_room.sum()))]
            if r.x1 - r.x0 < 1.0 or r.y1 - r.y0 < 1.0:
                continue
            pos = np.array([rng.uniform(r.x0 + 0.4, r.x1 - 0.4), rng.uniform(r.y0 + 0.4, r.y1 - 0.4), size / 2])
            room = r.id
        if pos is None:
            continue
        half = size / 2
        corners = np.array([[pos[0] + dx, pos[1] + dy] for dx in (-half, 0, half) for dy in (-half, 0, half)])
        ij = sspec.world_to_cell(corners)
        if not sspec.in_bounds(ij).all():
            continue
        if (height[ij[:, 0], ij[:, 1]] > pos[2] - half + 1e-3).any():
            continue
        if any(np.linalg.norm(o.position[:2] - pos[:2]) < scene_cfg.object_min_separation for o in out):
            continue
        if np.linalg.norm(pos[:2] - scene.start_position[:2]) < 1.0:
            continue
        out.append(SceneObject(len(out), scene_cfg.object_class, pos.astype(float), size, mode, room))
    return out if len(out) == n else None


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
        self.schema = SearchV2Schema(max_candidates=c.candidates.max_candidates, map_size=c.map_size,
                                     map_resolution=c.map_resolution, planning_map_mode=c.belief.mode,
                                     prior_enabled=c.belief.prior.enabled)
        self.obs_builder = SearchObsBuilder(self.schema, dataclasses.replace(c.nav, speed=c.speed), c.time_budget)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int, scene: Scene | None = None) -> dict:
        c = self.cfg
        self.episode_seed = seed
        self.rng = np.random.default_rng(seed + 7919)
        self.nav_rng = np.random.default_rng(seed + 104729)
        if scene is not None:
            self.scene = scene
        elif c.require_solvable:
            self.scene, _, _ = generate_solvable(self.scene_gen, seed, c.envelope)
        else:
            self.scene = self.scene_gen.generate(seed)
        if scene is None and c.placement.enabled:
            self._apply_placement_prior(seed)
        sc = self.scene
        # ground-truth flight map (stands in for "local nav + PX4 get you there without collision")
        f = c.flight_resolution_factor
        self.flight_spec = sc.spec.coarsen(f)
        self.flight_free = c.envelope.free_mask(max_pool(sc.height, f, fill=sc.ceiling), self.flight_spec.resolution)
        self._teacher_fields: dict[int, DistanceField] = {}

        if c.map_bounds_from_scene:
            self.wm = WorldModel(sc.spec.extent, c.envelope, c.world_model)
        else:
            self.wm = WorldModel.around(sc.start_position[:2], c.map_half_extent, c.envelope, c.world_model)
        self.bgrid = BeliefGrid(self.wm.coverage.spec, c.belief)
        self.messages: list[tuple] = []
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
        self.nav_aborts = 0
        self.no_info_streak = 0
        self._det_queue: list[tuple] = []   # (deliver_time, cam_pos, cam_rot, detections, depth)
        self.trajectory = [self.position.copy()]
        r_free = c.envelope.inflation_radius + 0.1
        self.wm.occ.mark_free_disk(self.position[:2], r_free)
        self._log(("free_disk", self.position[:2].copy(), r_free))
        # initial look-around: one full turn on the spot (a real mission would do the same after takeoff)
        self._rotate_to(self.yaw + 2 * math.pi - 1e-3, full_turn=True)
        return self._observe()

    def _apply_placement_prior(self, seed: int):
        rng = np.random.default_rng(seed + 31337)
        original = self.scene.objects
        for _ in range(10):
            objs = place_objects_with_prior(self.scene, self.cfg.placement, rng, self.cfg.scene)
            if objs is None:
                continue
            self.scene.objects = objs
            if not self.cfg.require_solvable or check_solvability(self.scene, self.cfg.envelope).solvable:
                return
        self.scene.objects = original      # keep the generator's (solvable) placement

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
                "time": self.time, "dt": self.time - t0, "new_false": new_false, "done_reason": done_reason}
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
            "false_confirms": self.false_confirms, "nav_aborts": self.nav_aborts,
            "seen_fraction": self.wm.coverage.seen_fraction(),
            "known_fraction": self._known_fraction_of_scene(),
            "placements": [o.placement for o in self.scene.objects],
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

    def _bear_field(self, oid: int) -> DistanceField | None:
        """GT geodesic distance field from an object (cached per episode). Privileged."""
        if oid not in self._teacher_fields:
            obj = self.scene.objects[oid]
            src = nearest_free_cell(self.flight_free, self.flight_spec.world_to_cell(obj.position[:2]), 15)
            self._teacher_fields[oid] = (DistanceField(self.flight_free, self.flight_spec, src)
                                         if src is not None else None)  # type: ignore[assignment]
        return self._teacher_fields[oid]

    def teacher_costs(self, cands: list[Candidate] | None = None) -> np.ndarray:
        """PRIVILEGED teacher (ADR 0012 §4): estimated metres until an unfound bear is reached if the drone
        goes to candidate i first = known path cost to i + GT geodesic distance from i to the nearest
        unfound bear beyond the view radius, + a yaw term. Lower is better."""
        cands = self.candidates if cands is None else cands
        unfound = [o.id for o in self.scene.objects if o.id not in self.found]
        out = np.zeros(len(cands))
        for i, cd in enumerate(cands):
            cell = self.flight_spec.world_to_cell(cd.position[:2])
            best = 1e3
            for oid in unfound:
                f = self._bear_field(oid)
                if f is None:
                    continue
                d = float(f.distance_at(cell[None])[0])
                if not np.isfinite(d):
                    nf = nearest_free_cell(self.flight_free, cell, 6)
                    d = float(f.dist[nf]) if nf is not None else 1e3
                best = min(best, max(0.0, d - self.cfg.teacher_view_radius))
            dyaw = abs(float(angle_diff(cd.yaw, self.yaw)))
            out[i] = cd.path_cost + best + 0.3 * dyaw
        return out

    def critic_features(self) -> np.ndarray:
        """PRIVILEGED critic input (asymmetric PPO): GT progress state. Never for the actor."""
        n = len(self.scene.objects)
        unfound = [o.id for o in self.scene.objects if o.id not in self.found]
        cell = self.flight_spec.world_to_cell(self.position[:2])
        ds = []
        for oid in unfound:
            f = self._bear_field(oid)
            d = float(f.distance_at(cell[None])[0]) if f is not None else 50.0
            ds.append(min(50.0, d) if np.isfinite(d) else 50.0)
        ds = sorted(ds) + [0.0] * 6
        return np.array([len(unfound) / 6.0, n / 6.0, ds[0] / 20.0, ds[1] / 20.0, sum(ds) / 60.0,
                         self.time / self.cfg.time_budget, len(self.found) / 6.0, self.false_confirms / 3.0],
                        dtype=np.float32)

    # ------------------------------------------------------------------ internals
    def _log(self, msg: tuple):
        if self.cfg.record_messages:
            self.messages.append(msg)

    def _observe(self) -> dict:
        cands, _ = self.cand_gen.generate(self.wm, self.position, self.yaw, self.rng)
        self.candidates: list[Candidate] = cands
        if self.cfg.obs_version == 1:
            return build_observation(cands, self.wm, self.position, self.yaw, self.time, self.cfg.time_budget,
                                     self.cfg.candidates.max_candidates)
        obs = self.obs_builder.build(cands, self.wm, self.bgrid, self.position, self.yaw, self.time)
        for cd, g, gc in zip(cands, obs["belief_gain"], obs["belief_gain_confirm"]):
            cd.extra["belief_gain"] = float(g)
            cd.extra["belief_gain_confirm"] = float(gc)
        return obs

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
        # local-nav abort model: the leg fails part-way with the calibrated per-metre hazard
        abort_at = None
        if c.nav_failures and total > 1e-6 and self.nav_rng.random() < float(c.nav.p_fail(total)):
            abort_at = float(self.nav_rng.uniform(0.15, 0.95)) * total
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
            if abort_at is not None and s >= abort_at:
                self.nav_aborts += 1
                for _ in range(max(1, int(round(c.nav.recovery_s / c.sense_dt)))):
                    if self.time >= c.time_budget:
                        break
                    self._tick()
                return "nav_abort"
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
                self._log(("depth", f, rot_det))
            depth = frames[0]
        else:
            rot_depth = camera_rotation(self.yaw, c.depth.mount_pitch_deg)
            depth = self.camera.capture(sc, self.position, self.yaw, stamp=self.time, rng=self.rng, t=t_act)
            self.wm.integrate(depth, rot_depth, [], None)
            self._log(("depth", depth, rot_depth))
        dets = self.detector.detect(sc, self.position, self.yaw, stamp=self.time, rng=self.rng)
        self._det_queue.append((self.time + c.detector.latency, self.position.copy(), rot_det, dets, depth))
        while self._det_queue and self._det_queue[0][0] <= self.time + 1e-9:
            _, pos, rot, dets_, depth_ = self._det_queue.pop(0)
            confirmed = self.wm.belief.update(dets_, pos, rot, depth_)
            self.bgrid.update(depth_, pos, rot, dets_)
            self._log(("det", pos, rot, dets_, depth_))
            for hid in confirmed:
                self._score_confirmation(hid)
            if confirmed:
                found_pos = [self.wm.belief.hypotheses[h].position.copy() for h in confirmed]
                self.bgrid.mark_found(found_pos)
                self._log(("found", found_pos))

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


def replay_onboard(env: AbstractSearchEnv):
    """Rebuild the onboard world model + belief grid from the recorded sensor messages only (no scene).
    Used by tests to prove the observation is computable on the drone."""
    c = env.cfg
    wm = WorldModel.around(env.scene.start_position[:2], c.map_half_extent, c.envelope, c.world_model) \
        if not c.map_bounds_from_scene else WorldModel(env.scene.spec.extent, c.envelope, c.world_model)
    bg = BeliefGrid(wm.coverage.spec, c.belief)
    for msg in env.messages:
        if msg[0] == "free_disk":
            wm.occ.mark_free_disk(msg[1], msg[2])
        elif msg[0] == "depth":
            wm.integrate(msg[1], msg[2], [], None)
        elif msg[0] == "det":
            _, pos, rot, dets, depth = msg
            wm.belief.update(dets, pos, rot, depth)
            bg.update(depth, pos, rot, dets)
        elif msg[0] == "found":
            bg.mark_found(msg[1])
    return wm, bg


def run_episode(env: AbstractSearchEnv, planner, seed: int) -> dict:
    """Run one episode with a planner from dn_core.planning.planners. Returns the metrics dict."""
    from dn_core.planning.planners import OraclePlanner, PlannerContext

    obs = env.reset(seed)
    planner.reset(np.random.default_rng(seed + 1))
    done, info = False, {}
    privileged_planner = isinstance(planner, OraclePlanner) or getattr(planner, "privileged", False)
    while not done:
        ctx = PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm,
                             env.privileged() if isinstance(planner, OraclePlanner) else None,
                             search=env.bgrid, obs=obs, env=env if privileged_planner else None)
        if isinstance(planner, OraclePlanner):
            goal = planner.goal(ctx)
            if goal is None:           # nothing reachable left for the oracle: fall back to exploring
                goal = env._goal_of(0)
            obs, _, done, info = env.step(goal)
        else:
            obs, _, done, info = env.step(planner.select(ctx))
    m = info["metrics"]
    m["planner"] = planner.name
    m["done_reason"] = info["done_reason"]
    return m


__all__ = ["AbstractSearchEnv", "SearchEnvConfig", "run_episode", "GLOBAL_DIM", "check_solvability", "STAGES",
           "stage_overrides", "place_objects_with_prior", "replay_onboard"]
