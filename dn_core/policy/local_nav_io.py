"""Deployable local-nav policy I/O: observation builder + action decoding + policy runtimes.

Pure numpy (+ optional onnxruntime). This is the ONE place that defines how a local-nav policy sees the
world outside the training env: Tier 2 (Pegasus + PX4 SITL), the demo stack and the real drone all use
it. `tests/test_policy_io.py` checks that it reproduces `dn_sim.tasks.local_nav.LocalNavEnv._obs`
exactly, so a policy trained in Tier 1 gets bit-identical inputs at deployment (lesson #5).

    builder = LocalNavObsBuilder(schema)
    builder.push_range(memory.range_map(pos, yaw, t))       # every depth frame (memory = LocalObstacleMemory)
    obs = builder.build(state, subgoal_world)                # (obs_dim,) float32
    action = runtime.act(obs)                                # (3,) in [-1, 1], heading frame
    v_world = builder.action_to_velocity(action, state.yaw)  # -> PX4 TrajectorySetpoint velocity (ENU)
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

from dn_core.interfaces import RangeMap, StateEstimate
from dn_core.schemas import LocalNavSchema


def gravity_body(q_wxyz: np.ndarray) -> np.ndarray:
    """Unit gravity (0, 0, -1) expressed in the body frame (q: body->world, wxyz)."""
    w, x, y, z = q_wxyz
    # third row of R^T times -1 = -(R[2,:]) ... R^T g with g = (0,0,-1) -> -R[2, :]
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return -np.array([r20, r21, r22])


class LocalNavObsBuilder:
    def __init__(self, schema: LocalNavSchema | None = None):
        self.schema = schema or LocalNavSchema()
        self.reset()

    def reset(self):
        self.hist: deque[np.ndarray] = deque(maxlen=self.schema.history)
        self.prev_action = np.zeros(self.schema.action_dim, dtype=np.float32)

    def push_range(self, rm: RangeMap):
        """Add the current 360 deg range map (heading frame). The first push fills the whole history
        (same as the env right after a reset)."""
        spec = self.schema.range_map
        r = np.where(rm.valid, rm.ranges, spec.max_range)
        r = np.clip(r, 0.0, spec.max_range) / spec.max_range
        assert r.shape == (spec.n_el, spec.n_az), f"range map shape {r.shape} != schema {(spec.n_el, spec.n_az)}"
        if not self.hist:
            for _ in range(self.schema.history):
                self.hist.appendleft(r.astype(np.float32))
        else:
            self.hist.appendleft(r.astype(np.float32))

    def build(self, state: StateEstimate, subgoal_world: np.ndarray) -> np.ndarray:
        sch = self.schema
        if not self.hist:
            raise RuntimeError("push_range() before build()")
        yaw = state.yaw
        cy, sy = math.cos(yaw), math.sin(yaw)
        v = np.asarray(state.velocity, dtype=float)
        vh = np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1], v[2]])
        g = np.asarray(subgoal_world, dtype=float) - np.asarray(state.position, dtype=float)
        gh = np.array([cy * g[0] + sy * g[1], -sy * g[0] + cy * g[1], g[2]])
        dist = float(np.linalg.norm(gh))
        gh_clip = gh * min(sch.subgoal_clip / max(dist, 1e-6), 1.0)
        proprio = np.concatenate([
            vh[:2] / sch.v_max_xy, vh[2:3] / sch.v_max_z,
            gravity_body(np.asarray(state.orientation, dtype=float)),
            gh_clip[:2] / sch.subgoal_clip, gh_clip[2:3] / 1.0, [min(dist, sch.subgoal_clip) / sch.subgoal_clip],
            [float(state.angular_velocity[2]) / 2.0],
            self.prev_action,
        ]).astype(np.float32)
        assert proprio.shape[0] == sch.proprio_dim
        ranges = np.stack(list(self.hist)).reshape(-1)
        return np.concatenate([ranges, proprio]).astype(np.float32)

    def action_to_velocity(self, action: np.ndarray, yaw: float) -> np.ndarray:
        """Policy action (heading frame, [-1, 1]) -> world ENU velocity setpoint; remembers the action
        for the next observation (prev_action), exactly like LocalNavEnv.step."""
        sch = self.schema
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.prev_action = a.copy()
        v_h = a.astype(float) * np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z])
        sp = float(np.linalg.norm(v_h[:2]))
        if sp > sch.v_max_xy:
            v_h[:2] *= sch.v_max_xy / sp
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array([cy * v_h[0] - sy * v_h[1], sy * v_h[0] + cy * v_h[1], v_h[2]])


class OnnxPolicyRuntime:
    """Recurrent policy exported by dn_learning.export (inputs obs, h; outputs action, h_out). Refuses
    models whose schema fingerprint differs from the builder's schema."""

    def __init__(self, path: str | Path, schema: LocalNavSchema | None = None):
        import onnxruntime as ort
        self.schema = schema or LocalNavSchema()
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        fp = meta.get("dn_schema_fingerprint")
        if fp != self.schema.fingerprint():
            raise ValueError(f"policy schema {fp} != runtime schema {self.schema.fingerprint()}")
        h_shape = [d if isinstance(d, int) else 1 for d in self.sess.get_inputs()[1].shape]
        self.h0 = np.zeros(h_shape, dtype=np.float32)
        self.reset()

    def reset(self):
        self.h = self.h0.copy()

    def act(self, obs: np.ndarray) -> np.ndarray:
        a, self.h = self.sess.run(None, {"obs": obs[None].astype(np.float32), "h": self.h})
        return np.asarray(a[0], dtype=np.float32)


class BaselineRuntime:
    """Classical local planners behind the same interface (VFH+ or straight-line, both with the CBF
    shield) - the default the learned policy has to beat (lesson #5) and the demo fallback."""

    def __init__(self, kind: str = "vfh", schema: LocalNavSchema | None = None):
        assert kind in ("vfh", "straight_shield")
        self.kind = kind
        self.schema = schema or LocalNavSchema()

    def reset(self):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        from dn_core.planning.local_baselines import straight_with_shield, vfh_plus
        sch, spec = self.schema, self.schema.range_map
        ranges = obs[:spec.n_el * spec.n_az].reshape(spec.n_el, spec.n_az) * spec.max_range
        pro = dict(zip(sch.proprio_fields, obs[sch.range_dim:]))
        rm = RangeMap(0.0, ranges, ranges < spec.max_range - 1e-4, np.array(spec.az_edges()),
                      np.array(spec.el_edges()), spec.max_range)
        goal = np.array([pro["subgoal_heading_x"] * sch.subgoal_clip, pro["subgoal_heading_y"] * sch.subgoal_clip,
                         pro["subgoal_dz"]])
        v = straight_with_shield(rm, goal) if self.kind == "straight_shield" else vfh_plus(rm, goal)
        return np.clip(v / np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z]), -1, 1).astype(np.float32)


def _current_range_map(obs: np.ndarray, schema: LocalNavSchema) -> RangeMap:
    spec = schema.range_map
    ranges = obs[:spec.n_el * spec.n_az].reshape(spec.n_el, spec.n_az) * spec.max_range
    return RangeMap(0.0, ranges, ranges < spec.max_range - 1e-4, np.array(spec.az_edges()),
                    np.array(spec.el_edges()), spec.max_range)


class ShieldedRuntime:
    """Any runtime's action passed through the CBF velocity shield on the current range map (the deployed
    safety layer, PLAN §3.2). Counts interventions (a key health metric)."""

    def __init__(self, inner, schema: LocalNavSchema | None = None, shield_cfg=None):
        self.inner = inner
        self.schema = schema or getattr(inner, "schema", None) or LocalNavSchema()
        self.shield_cfg = shield_cfg
        self.steps = 0
        self.interventions = 0

    def reset(self):
        self.inner.reset()

    def act(self, obs: np.ndarray) -> np.ndarray:
        from dn_core.planning.shield import shield_velocity
        sch = self.schema
        scale = np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z])
        a = np.clip(np.asarray(self.inner.act(obs), dtype=float), -1, 1)
        res = shield_velocity(a * scale, _current_range_map(obs, sch), self.shield_cfg)
        self.steps += 1
        self.interventions += int(res.intervened)
        return np.clip(res.velocity / scale, -1, 1).astype(np.float32)


__all__ = ["LocalNavObsBuilder", "OnnxPolicyRuntime", "BaselineRuntime", "ShieldedRuntime", "gravity_body"]
