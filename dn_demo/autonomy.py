"""Autonomy core of the demo (pure Python, ROS-free, unit-tested): module manager + behaviours.

    core = AutonomyCore()
    core.on_state(state)                 # StateEstimate in the PX4 local frame (ENU, origin = take-off spot)
    core.on_depth(frames)                # rig frame: list of per-sensor DepthPoints (or one cloud), same frame
    sp = core.step(now)                  # 20 Hz: VelocitySetpoint (world ENU) or None
    core.plan(now)                       # 1-2 Hz, may be slow (global path, search candidates)
    core.command({"op": "set_avoidance", "id": "vfh"})   # runtime switching (see dn_demo.modules)

Data flow per control step: range rig -> LocalObstacleMemory (per-zone clearing) -> 360 deg range map -> LocalNavObsBuilder
(the exact Tier-1 observation) -> avoidance layer -> heading-frame action -> world velocity. The sub-goal
comes from the behaviour: hold (P-controller, no avoidance needed), goto (A*-like path on the world
model with unknown = free, sub-goal <= `subgoal_dist` ahead) or search (classical planner candidates).
Safety-relevant hand-over/failsafe logic is NOT here: it lives in dn_ros.executive (bridge node).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from dn_core.geometry import angle_diff
from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints, Detection, Frame, StateEstimate, VelocitySetpoint
from dn_core.mapping.world_model import WorldModel
from dn_core.perception.range_map import LocalObstacleMemory
from dn_core.planning.candidates import Candidate, CandidateGenerator
from dn_core.planning.distance import DistanceField, clearance_map, nearest_free_cell, shortcut_path
from dn_core.planning.envelope import FlightEnvelope
from dn_core.planning.planners import ClassicalPlanner, PlannerContext
from dn_core.policy.local_nav_io import BaselineRuntime, LocalNavObsBuilder
from dn_demo.modules import BEHAVIOURS, list_avoidance, load_avoidance
from dn_demo.sensing import tier1_rig_config
from dn_sim.sensors.depth import camera_rotation
from dn_sim.sensors.detector import DetectorConfig

GCS_IFACE = 1          # major version of the GCS <-> drone ROS interface (docs/GCS_INTERFACE.md)


def plan_window(spec: GridSpec, a, b, margin: float):
    """Cell window ((i0, i1, j0, j1), sub-GridSpec) covering the bounding box of the points a, b plus
    `margin` m, clipped to the grid; None if it would be the whole grid anyway."""
    lo = np.minimum(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) - margin
    hi = np.maximum(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) + margin
    i0, j0 = (int(v) for v in np.maximum(spec.world_to_cell(lo), 0))
    i1, j1 = (int(v) + 1 for v in spec.world_to_cell(hi))
    i1, j1 = min(i1, spec.shape[0]), min(j1, spec.shape[1])
    if i0 >= i1 or j0 >= j1 or (i0 == 0 and j0 == 0 and i1 == spec.shape[0] and j1 == spec.shape[1]):
        return None
    sub = GridSpec((spec.origin[0] + i0 * spec.resolution, spec.origin[1] + j0 * spec.resolution),
                   spec.resolution, (i1 - i0, j1 - j0))
    return (i0, i1, j0, j1), sub


def segment_free(free: np.ndarray, spec: GridSpec, a, b, *, skip: float = 0.0, step: float = 0.05) -> bool:
    """True if the straight segment a -> b stays in `free` cells (outside the grid counts as free - the
    planner treats unknown as free), ignoring the first `skip` m (the drone itself may already be inside the
    inflated obstacle margin)."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = float(np.linalg.norm(b - a))
    if d <= skip:
        return True
    s = np.arange(skip, d + 1e-9, step)
    pts = a[None] + (b - a)[None] * (s / d)[:, None]
    ij = spec.world_to_cell(pts)
    inb = spec.in_bounds(ij)
    return bool(free[ij[inb, 0], ij[inb, 1]].all())


def body_rotation(q_wxyz) -> np.ndarray:
    """3x3 body->world rotation of a unit quaternion (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@dataclass
class AutonomyConfig:
    cruise_z: float = 1.3
    map_half_extent: float = 20.0
    subgoal_dist: float = 3.0
    subgoal_min: float = 0.6          # line-of-sight sub-goal: never closer than this along the path
    arrive_radius: float = 0.35
    hold_kp: float = 0.8
    hold_vmax: float = 0.6
    leg_timeout: float = 45.0
    look_time: float = 2.0            # search: dwell at a viewpoint, facing its look direction
    wm_period: float = 0.1            # integrate depth into the world model at <= 10 Hz
    min_map_z: float = 0.4            # m above the take-off spot
    max_state_age: float = 0.3
    yaw_slow_angle: float = 0.8       # slow down while the camera turns more than this towards travel
                                      # (the depth camera looks ahead ~+-43 deg: do not fly into unseen space)
    plan_margin: float = 4.0          # global path: search window = start/goal bounding box + this (m)
    path_comfort: float = 0.45        # global path: prefer this much more than the inflation radius ...
    path_comfort_cost: float = 4.0    # ... a cell at the inflation boundary costs (1 + this) x its length
    narrow_speed: float = 0.6         # m/s max closer than inflation + path_comfort to a mapped obstacle
    task: str = "local_nav"


class AutonomyCore:
    @property
    def behaviour(self) -> str:
        return self._behaviour

    @behaviour.setter
    def behaviour(self, name: str):
        if getattr(self, "_behaviour", None) != name:
            self.behaviour_since = time.time()
        self._behaviour = name

    def __init__(self, cfg: AutonomyConfig | None = None, *, loader=load_avoidance, clock=time.monotonic):
        self.cfg = cfg or AutonomyConfig()
        self.loader = loader
        self.clock = clock
        self.env = FlightEnvelope(cruise_z=self.cfg.cruise_z)
        self.builder = LocalNavObsBuilder()
        self.rig = tier1_rig_config()
        self.det_cfg = DetectorConfig()          # (remote) detection camera: coverage frustum
        self.lock = threading.RLock()
        self.events: deque[dict] = deque(maxlen=60)
        self.avoidance_id = "vfh"
        self.avoidance_path: str | None = None
        self.avoidance_error: str | None = None
        self.avoidance_source: str | None = None      # registry file the active policy was resolved to
        self.loading: str | None = None
        self.runtime = BaselineRuntime("vfh")
        self.behaviour = "hold"
        self.modules: list[dict] = []
        self.reset_map()
        self.state: StateEstimate | None = None
        self.hold_point: np.ndarray | None = None
        self.hold_yaw: float | None = None
        self.goal: np.ndarray | None = None
        self.goal_yaw: float | None = None
        self.goal_look_at: np.ndarray | None = None
        self.path: np.ndarray | None = None
        self.subgoal: np.ndarray | None = None
        self.candidate: Candidate | None = None
        self.leg_start = 0.0
        self.look_until: float | None = None
        self.n_candidates = 0
        self.last_v = np.zeros(3)
        self.last_action = np.zeros(3)
        self.step_count = 0
        self.last_plan_ms = 0.0
        self._last_wm = -1e9
        # GCS interface v1 extras (docs/GCS_INTERFACE.md): wall-clock "since" stamps, candidates, errors
        self.avoidance_since = time.time()
        self.last_candidates: list[dict] = []
        self.last_error: str | None = None

    # ------------------------------------------------------------------ inputs
    def reset_map(self):
        with self.lock:
            self.memory = LocalObstacleMemory.for_rig(self.builder.schema.range_map, self.rig.selected())
            self.wm = WorldModel.around((0.0, 0.0), self.cfg.map_half_extent, self.env)
            self.wm.occ.mark_free_disk((0.0, 0.0), self.env.inflation_radius + 0.1)
            self.cand_gen = CandidateGenerator()
            self.planner = ClassicalPlanner()
            self.rng = np.random.default_rng(0)
            self.builder.reset()
            self._plan_free = (None, None)       # planner free space of the last plan (sub-goal line of sight)
            self._plan_clearance = None          # distance to the nearest mapped obstacle (m) of the last plan

    def on_state(self, st: StateEstimate):
        with self.lock:
            first = self.state is None
            self.state = st
            if first:
                self._enter_hold("first state estimate")

    def on_depth(self, depth: DepthPoints | list[DepthPoints]):
        frames = list(depth) if isinstance(depth, (list, tuple)) else [depth]
        if not frames:
            return
        with self.lock:
            self.memory.insert_frame(frames)
            st = self.state
            stamp = max(d.stamp for d in frames)
            # no mapping while (nearly) on the floor: the sensors then see the floor at grazing angles and
            # the 2.5D map gets spurious obstacles
            if st is not None and st.position[2] > self.cfg.min_map_z and stamp - self._last_wm >= self.cfg.wm_period:
                self._last_wm = stamp
                # coverage ('searched') = returns inside the detection camera's frustum
                rot = camera_rotation(st.yaw, self.det_cfg.mount_pitch_deg, body_rotation(st.orientation))
                for d in frames:
                    self.wm.integrate(d, rot, [], None)

    def on_detections(self, detections: list[Detection]):
        """Fuse object detections into the belief map (`objects()` / the GCS "bear hypotheses" layer).
        Detections come from a sim-side node that checks "in the front camera's cone, in range and not
        obstructed" against the true scene (dn_sim.sensors.detector.NoisyGTDetector.visible, wired in by
        dn_ros.nodes.sim_depth_node) or, on the real drone, an onboard detector - AutonomyCore itself never
        sees a true bear position, only these Detection messages, same as a real YOLO backend would give it."""
        if not detections:
            return
        with self.lock:
            st = self.state
            if st is None:
                return
            rot = camera_rotation(st.yaw, self.det_cfg.mount_pitch_deg, body_rotation(st.orientation))
            info = self.wm.integrate(None, rot, detections, st.position, rot)
            for hid in info["confirmed"]:
                h = self.wm.belief.hypotheses.get(hid)
                if h is not None:
                    self._event(f"bear confirmed: #{hid} at ({h.position[0]:.1f}, {h.position[1]:.1f})")

    # ------------------------------------------------------------------ commands
    def command(self, cmd: dict) -> dict:
        op = cmd.get("op")
        if op == "set_avoidance":
            return self.set_avoidance(str(cmd["id"]), background=bool(cmd.get("background", True)))
        if op == "set_behaviour":
            return self.set_behaviour(str(cmd["name"]))
        if op == "goto":
            z = float(cmd.get("z", self.cfg.cruise_z))
            return self.set_goal(np.array([float(cmd["x"]), float(cmd["y"]), z]))
        if op == "reset_map":
            self.reset_map()
            self._event("world model reset")
            return {"ok": True}
        if op == "refresh_modules":
            return {"ok": True, "n": len(self.refresh_modules())}
        return {"ok": False, "error": f"unknown op {op!r}"}

    def set_behaviour(self, name: str) -> dict:
        if name not in BEHAVIOURS:
            return {"ok": False, "error": f"unknown behaviour {name!r}"}
        with self.lock:
            if name == "goto" and self.goal is None:
                return {"ok": False, "error": "click a goal on the map first"}
            self.behaviour = name
            if name == "hold":
                self.candidate, self.look_until = None, None
                self._enter_hold("behaviour hold")
            elif name == "search":
                self.candidate, self.goal, self.path, self.subgoal = None, None, None, None
                self.cand_gen.reset()
            self.leg_start = self.clock()
            self._event(f"behaviour -> {name}")
        return {"ok": True}

    def set_goal(self, goal: np.ndarray) -> dict:
        with self.lock:
            self.goal, self.goal_yaw, self.goal_look_at = np.asarray(goal, dtype=float), None, None
            self.path, self.subgoal = None, None
            self.behaviour = "goto"
            self.leg_start = self.clock()
            self._event(f"goto ({goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f})")
        return {"ok": True}

    def set_avoidance(self, module_id: str, background: bool = True) -> dict:
        def work():
            try:
                source = None
                if module_id.startswith("policy:"):
                    from dn_demo.modules import resolve_policy
                    source = str(resolve_policy(module_id[len("policy:"):], self.cfg.task))
                runtime, path = self.loader(module_id, task=self.cfg.task)
                with self.lock:
                    self.runtime = runtime
                    self.runtime.reset()
                    self.builder.reset()
                    self.avoidance_id, self.avoidance_path, self.avoidance_error = module_id, \
                        (str(path) if path else None), None
                    self.avoidance_source = source
                    self.avoidance_since = time.time()
                    self._event(f"avoidance -> {module_id}" + (f" ({path})" if path else ""))
            except Exception as err:  # noqa: BLE001 - report and keep the previous layer
                with self.lock:
                    self.avoidance_error = f"{module_id}: {err}"
                    self.last_error = self.avoidance_error
                    self._event(f"avoidance {module_id} NOT loaded: {err}")
            finally:
                with self.lock:
                    self.loading = None
        with self.lock:
            if self.loading:
                return {"ok": False, "error": f"still loading {self.loading}"}
            self.loading = module_id
        if background:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()
        return {"ok": True, "loading": module_id}

    def refresh_modules(self) -> list[dict]:
        """Rescan the run registry (new runs/exports appear without restarting). If the active layer
        follows a moving reference (policy:latest, policy:<run>:latest) and it now resolves to a different
        file, reload it."""
        mods = [m.as_dict() for m in list_avoidance(self.cfg.task)]
        with self.lock:
            self.modules = mods
            follow = self.avoidance_id.startswith("policy:") and self.avoidance_id.endswith("latest")
            current, loading = self.avoidance_source, self.loading
        if follow and not loading:
            from dn_demo.modules import resolve_policy
            try:
                p = resolve_policy(self.avoidance_id[len("policy:"):], self.cfg.task)
                if str(p) != current:
                    self._event(f"newer policy found: {p}")
                    self.set_avoidance(self.avoidance_id)
            except FileNotFoundError:
                pass
        return mods

    # ------------------------------------------------------------------ control (fast)
    def _enter_hold(self, why: str):
        st = self.state
        if st is not None:
            self.hold_point = np.array([st.position[0], st.position[1], max(st.position[2], 0.0)])
            self.hold_yaw = st.yaw
        self.behaviour = "hold"
        self._event(f"hold ({why})")

    def step(self, now: float) -> VelocitySetpoint | None:
        with self.lock:
            st = self.state
            if st is None:
                return None
            pos, yaw = np.asarray(st.position, dtype=float), st.yaw
            rm = self.memory.range_map(pos, yaw, st.stamp)
            self.builder.push_range(rm)
            self.step_count += 1
            if self.behaviour == "hold":
                return self._hold_sp(now, pos)
            if self.behaviour == "search" and self.candidate is None:
                return self._hold_sp(now, pos)          # waiting for the planner
            if self.goal is None:
                self._enter_hold("no goal")
                return self._hold_sp(now, pos)
            d_goal = float(np.linalg.norm(self.goal[:2] - pos[:2]))
            if d_goal < self.cfg.arrive_radius or self.look_until is not None:
                return self._arrived(now, pos, yaw)
            if self.clock() - self.leg_start > self.cfg.leg_timeout:
                return self._leg_failed(now, pos, "leg timeout")
            sub = self._current_subgoal(pos)
            self.subgoal = sub
            obs = self.builder.build(st, sub)
            action = np.asarray(self.runtime.act(obs), dtype=float)
            v = self.builder.action_to_velocity(action, yaw)
            self.last_action = action
            to_sub = math.atan2(sub[1] - pos[1], sub[0] - pos[0])
            yaw_sp = to_sub
            if self.goal_look_at is not None and d_goal < 1.5:
                yaw_sp = math.atan2(self.goal_look_at[1] - pos[1], self.goal_look_at[0] - pos[0])
            if abs(float(angle_diff(yaw_sp, yaw))) > self.cfg.yaw_slow_angle:
                v[:2] *= 0.3                           # let the camera look where we go first
            # narrow places (closer to a mapped obstacle than the comfort distance, e.g. doors): slow, so the
            # drone does not overshoot into the jamb
            c = self._clearance_at(pos)
            sp_xy = float(np.linalg.norm(v[:2]))
            if c is not None and c < self.env.inflation_radius + self.cfg.path_comfort \
                    and sp_xy > self.cfg.narrow_speed:
                v[:2] *= self.cfg.narrow_speed / sp_xy
            self.last_v = v
            return VelocitySetpoint(stamp=now, velocity=v, frame=Frame.WORLD, yaw=yaw_sp)

    def _hold_sp(self, now: float, pos: np.ndarray) -> VelocitySetpoint:
        if self.hold_point is None:
            self.hold_point, self.hold_yaw = pos.copy(), self.state.yaw if self.state else 0.0
        e = self.hold_point - pos
        v = self.cfg.hold_kp * e
        sp = float(np.linalg.norm(v))
        if sp > self.cfg.hold_vmax:
            v *= self.cfg.hold_vmax / sp
        self.builder.action_to_velocity(np.zeros(3), 0.0)      # prev_action = 0 for a later policy start
        self.last_v = v
        self.subgoal = None
        return VelocitySetpoint(stamp=now, velocity=v, frame=Frame.WORLD, yaw=self.hold_yaw)

    def _arrived(self, now, pos, yaw) -> VelocitySetpoint:
        if self.behaviour == "goto":
            self._event("goal reached")
            self.hold_point = np.array([self.goal[0], self.goal[1], self.goal[2]])
            self.hold_yaw = yaw
            self.behaviour = "hold"
            self.goal, self.path = None, None
            return self._hold_sp(now, pos)
        # search: look at the viewpoint's direction for a moment, then report and ask for the next one
        if self.look_until is None:
            self.look_until = now + self.cfg.look_time
            self.hold_point = np.array([pos[0], pos[1], self.cfg.cruise_z])
            if self.goal_look_at is not None:
                self.hold_yaw = math.atan2(self.goal_look_at[1] - pos[1], self.goal_look_at[0] - pos[0])
            elif self.goal_yaw is not None:
                self.hold_yaw = self.goal_yaw
        if now >= self.look_until:
            self.cand_gen.feedback(self.candidate, self.wm, "arrived")
            self._event(f"viewpoint {self.candidate.kind} reached")
            self.candidate, self.goal, self.path, self.look_until = None, None, None, None
        return self._hold_sp(now, pos)

    def _leg_failed(self, now, pos, why: str) -> VelocitySetpoint:
        self._event(f"{why}: giving up on the goal")
        if self.behaviour == "search" and self.candidate is not None:
            self.cand_gen.feedback(self.candidate, self.wm, "unreachable")
            self.candidate, self.goal, self.path = None, None, None
            return self._hold_sp(now, pos)
        self._enter_hold(why)
        self.goal, self.path = None, None
        return self._hold_sp(now, pos)

    def _clearance_at(self, pos: np.ndarray) -> float | None:
        clr, spec = self._plan_clearance, self._plan_free[1]
        if clr is None or spec is None:
            return None
        ij = spec.world_to_cell(np.asarray(pos, float)[:2])
        if not spec.in_bounds(ij):
            return None
        return float(clr[int(ij[0]), int(ij[1])])

    def _current_subgoal(self, pos: np.ndarray) -> np.ndarray:
        z = self.cfg.cruise_z if self.goal is None else float(self.goal[2])
        path = self.path
        if path is None or len(path) < 2:
            g = self.goal[:2] - pos[:2]
            d = float(np.linalg.norm(g))
            xy = pos[:2] + g * min(1.0, self.cfg.subgoal_dist / max(d, 1e-6))
            return np.array([xy[0], xy[1], z])
        # closest point on the path, then walk up to subgoal_dist further along it - but only as far as the
        # straight line from the drone stays in the planner's free space (no corner cutting at doors and
        # furniture: the local layer flies straight at the sub-goal)
        seg = np.diff(path, axis=0)
        L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        t = np.clip(np.einsum("ij,ij->i", pos[None, :2] - path[:-1], seg) / L ** 2, 0, 1)
        proj = path[:-1] + seg * t[:, None]
        k = int(np.argmin(np.linalg.norm(proj - pos[None, :2], axis=1)))
        cum = np.concatenate([[0.0], np.cumsum(L[k:])])

        def along(ahead: float) -> np.ndarray:
            s = float(t[k] * L[k]) + ahead
            j = int(np.searchsorted(cum, s, side="right")) - 1
            if j >= len(L) - k:
                return path[-1]
            return path[k + j] + seg[k + j] * ((s - cum[j]) / L[k + j])

        xy = along(self.cfg.subgoal_dist)
        free, spec = self._plan_free
        if free is not None and spec is not None:
            ahead = self.cfg.subgoal_dist
            while ahead > self.cfg.subgoal_min and not segment_free(free, spec, pos[:2], xy, skip=0.35):
                ahead -= 0.1
                xy = along(ahead)
        return np.array([xy[0], xy[1], z])

    # ------------------------------------------------------------------ planning (slow)
    def plan(self, now: float):
        t0 = time.perf_counter()
        with self.lock:
            st, behaviour = self.state, self.behaviour
            if st is None or behaviour == "hold":
                return
            pos, yaw = np.asarray(st.position, dtype=float), st.yaw
            occ = self.wm.occ
            free = occ.traversable(unknown_is_free=True).copy()
            occupied = occ.occupied_mask().copy()
            spec = occ.spec
            need_candidate = behaviour == "search" and self.candidate is None and self.look_until is None
        if need_candidate:
            with self.lock:
                cands, _ = self.cand_gen.generate(self.wm, pos, yaw, self.rng)
            cands = [c for c in cands if c.kind != "fallback"] or cands
            self.n_candidates = len(cands)
            self.last_candidates = [{"x": round(float(c.position[0]), 3), "y": round(float(c.position[1]), 3),
                                     "yaw": round(float(c.yaw), 3), "kind": c.kind, "selected": False}
                                    for c in cands[:40]]
            if not cands:
                with self.lock:
                    self._enter_hold("search: no candidates left")
                return
            idx = self.planner.select(PlannerContext(now, pos, yaw, cands, self.wm))
            cd = cands[idx]
            if idx < len(self.last_candidates):
                self.last_candidates[idx]["selected"] = True
            with self.lock:
                if self.behaviour != "search":
                    return
                self.candidate = cd
                self.goal = np.array([cd.position[0], cd.position[1], self.cfg.cruise_z])
                self.goal_yaw = cd.yaw
                self.goal_look_at = None if cd.look_at is None else np.asarray(cd.look_at, dtype=float)
                self.leg_start = self.clock()
                self._event(f"search: {cd.kind} viewpoint at ({cd.position[0]:.1f}, {cd.position[1]:.1f}), "
                            f"{len(cands)} candidates")
        with self.lock:
            goal = None if self.goal is None else self.goal.copy()
        if goal is None:
            return
        clearance = clearance_map(occupied, spec.resolution)
        path = self._global_path(free, spec, pos[:2], goal[:2], clearance=clearance)
        with self.lock:
            if self.goal is not None and np.allclose(self.goal, goal):
                self.path = path
            # the sub-goal's line of sight is checked against the comfortable free space (see _global_path)
            comfy = free & (clearance >= self.env.inflation_radius + self.cfg.path_comfort)
            self._plan_free = (comfy, spec)
            self._plan_clearance = clearance
            self.last_plan_ms = 1000 * (time.perf_counter() - t0)

    def _global_path(self, free: np.ndarray, spec, start_xy, goal_xy,
                     clearance: np.ndarray | None = None) -> np.ndarray | None:
        """Shortest path on the world model (unknown = free), first inside a window around start and goal
        (`plan_margin` m around their bounding box - a full-map Dijkstra on the 40 x 40 m map took 0.7-0.8 s
        under load and, every 0.5 s, starved the status/command callbacks and the control step), then on
        the whole map if the window has no path.

        With `clearance` (m from every cell to the nearest occupied cell) the path keeps a comfort distance
        where there is room: cells closer than inflation + `path_comfort` cost up to 1 + `path_comfort_cost`
        times more, and the path is only shortcut through cells with that comfort distance (a shortest path
        hugs the inflated obstacle boundary at exactly robot radius + 0.1 m, which the SIH estimator error
        and the tracking overshoot ate up: GT clearance < 0 next to furniture)."""
        m = self.cfg.plan_margin
        win = plan_window(spec, start_xy, goal_xy, m) if m > 0 else None
        comfort = self.env.inflation_radius + self.cfg.path_comfort
        for w in ([win] if win is not None else []) + [None]:
            if w is None:
                f, s, c = free, spec, clearance
            else:
                (i0, i1, j0, j1), s = w
                f = free[i0:i1, j0:j1]
                c = None if clearance is None else clearance[i0:i1, j0:j1]
            start = nearest_free_cell(f, s.world_to_cell(np.asarray(start_xy)), 8)
            target = nearest_free_cell(f, s.world_to_cell(np.asarray(goal_xy)), 10)
            if start is None or target is None:
                continue
            weights = soft = None
            if c is not None and self.cfg.path_comfort > 0:
                lack = np.clip((comfort - c) / self.cfg.path_comfort, 0.0, 1.0)
                weights = 1.0 + self.cfg.path_comfort_cost * lack
                soft = f & (c >= comfort)
            cells = DistanceField(f, s, start, weights=weights).path_to(target)
            if cells is not None and len(cells) >= 2:
                pts = s.cell_to_world(np.asarray(cells))
                pts[0] = start_xy
                pts[-1] = goal_xy
                return shortcut_path(f if soft is None else soft, s, pts)
        return None

    # ------------------------------------------------------------------ status
    def _event(self, text: str):
        self.events.append({"t": time.time(), "text": text})

    def status(self) -> dict:
        with self.lock:
            st = self.state
            r = lambda a: None if a is None else [round(float(x), 3) for x in np.asarray(a).reshape(-1)]  # noqa: E731
            path = None if self.path is None else [r(p) for p in self.path[:: max(1, len(self.path) // 60)]]
            return {
                "behaviour": self.behaviour, "avoidance": self.avoidance_id, "avoidance_path": self.avoidance_path,
                "avoidance_error": self.avoidance_error, "loading": self.loading,
                "position": r(st.position) if st else None, "yaw": None if st is None else float(st.yaw),
                "goal": r(self.goal), "subgoal": r(self.subgoal), "hold_point": r(self.hold_point),
                "path": path, "candidate_kind": None if self.candidate is None else self.candidate.kind,
                "n_candidates": self.n_candidates, "v_cmd": r(self.last_v), "action": r(self.last_action),
                "known_area_m2": round(float(self.wm.occ.known_area()), 1), "plan_ms": round(self.last_plan_ms, 1),
                "events": list(self.events)[-25:],
                # GCS interface v1 (additive, docs/GCS_INTERFACE.md)
                "iface": GCS_IFACE, "behaviour_since": self.behaviour_since, "avoidance_since": self.avoidance_since,
                "behaviours": list(BEHAVIOURS), "candidates": list(self.last_candidates),
                "seen_area_m2": round(float(self.wm.coverage.seen.sum()) * self.wm.coverage.spec.resolution ** 2, 1),
                "shield": {"interventions": getattr(self.runtime, "interventions", None),
                           "steps": getattr(self.runtime, "steps", None)},
                "last_error": self.last_error,
            }

    def coverage_grid(self, factor: int = 1) -> dict:
        """Coverage for display (GCS interface v1): int8 grid, row-major over (ix, iy): -1 = no depth
        surface known, 0 = surface known but not yet seen by the RGB camera within detection range,
        100 = seen."""
        with self.lock:
            cov = self.wm.coverage
            seen, surface, spec = cov.seen.copy(), cov.surface.copy(), cov.spec
        nx, ny = seen.shape[0] // factor, seen.shape[1] // factor
        s = seen[:nx * factor, :ny * factor].reshape(nx, factor, ny, factor).any(axis=(1, 3))
        k = surface[:nx * factor, :ny * factor].reshape(nx, factor, ny, factor).any(axis=(1, 3))
        g = np.full((nx, ny), -1, dtype=np.int8)
        g[k] = 0
        g[s] = 100
        return {"origin": [float(spec.extent[0]), float(spec.extent[1])], "resolution": spec.resolution * factor,
                "shape": [nx, ny], "data": g}

    def objects(self) -> list[dict]:
        """Object (bear) belief hypotheses, with everything the belief map keeps about each one (GCS
        interface v1: the operator's "registered / written down" view, vs the GT-only "should have seen"
        layer the GCS computes itself). Empty until `on_detections` has fused at least one detection."""
        with self.lock:
            hyps = list(self.wm.belief.hypotheses.values())
        return [{"id": int(h.id), "class": h.class_name, "position": [round(float(v), 3) for v in h.position],
                 "confidence": round(float(h.confidence), 3), "confirmed": bool(h.confirmed),
                 "n_detections": int(h.n_detections), "n_close": int(h.n_close),
                 "closest_view_m": None if not math.isfinite(h.closest_view) else round(float(h.closest_view), 2)}
                for h in hyps]

    def map_grid(self, factor: int = 2) -> dict:
        """Occupancy for display: int8 grid (-1 unknown, 0 free, 100 occupied), row-major over (ix, iy)
        coarsened by `factor` (max-pooled occupancy)."""
        with self.lock:
            occ = self.wm.occ
            s = occ.state()
            spec = occ.spec
        nx, ny = s.shape[0] // factor, s.shape[1] // factor
        s = s[:nx * factor, :ny * factor].reshape(nx, factor, ny, factor)
        occupied = (s == occ.OCCUPIED).any(axis=(1, 3))
        free = (s == occ.FREE).any(axis=(1, 3))
        g = np.full((nx, ny), -1, dtype=np.int8)
        g[free] = 0
        g[occupied] = 100
        x0, y0 = spec.extent[0], spec.extent[1]
        return {"origin": [float(x0), float(y0)], "resolution": spec.resolution * factor, "shape": [nx, ny],
                "data": g}
