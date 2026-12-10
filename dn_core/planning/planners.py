"""Search planners over candidates: classical (default), random and oracle baselines.

Lesson #5: baselines from day one. Any learned scorer has to beat
`ClassicalPlanner`; `RandomPlanner` and `OraclePlanner` bracket the env
(if the oracle cannot solve it, the env is broken; lesson #4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.geometry import angle_diff
from dn_core.interfaces import Goal
from dn_core.planning.candidates import Candidate
from dn_core.planning.tsp import open_tour


@dataclass
class PlannerContext:
    """Everything a planner may use. `privileged` is only for oracles / critics / evaluation."""
    time: float
    position: np.ndarray
    yaw: float
    candidates: list[Candidate]
    world_model: object = None
    privileged: dict | None = None
    search: object = None             # onboard BeliefGrid (search v2)
    obs: dict | None = None           # the env's current observation (v2: map/tokens/mask/global)
    env: object = None                # PRIVILEGED: only passed to planners with `privileged = True` (teachers)


def goal_from_candidate(cd: Candidate, stamp: float, scan: bool = False) -> Goal:
    return Goal(stamp=stamp, position=cd.position.copy(),
                look_at=None if cd.look_at is None else cd.look_at.copy(),
                yaw=cd.yaw, scan_on_arrival=scan, kind=cd.kind, candidate_id=cd.id)


class Planner:
    name = "base"

    def reset(self, rng: np.random.Generator):
        self.rng = rng

    def select(self, ctx: PlannerContext) -> int:
        """Return the index of the chosen candidate."""
        raise NotImplementedError


class RandomPlanner(Planner):
    name = "random"

    def select(self, ctx: PlannerContext) -> int:
        return int(self.rng.integers(len(ctx.candidates)))


@dataclass
class ClassicalConfig:
    verify_bonus: float = 60.0       # gain-equivalent of resolving a hypothesis (scaled by confidence)
    yaw_cost: float = 0.5            # metres of travel per radian of yaw change
    cost_offset: float = 1.0
    use_tsp: bool = True
    tsp_top_k: int = 6
    detour_factor: float = 1.3       # Euclid -> path cost guess between candidates for TSP
    tsp_min_rel_utility: float = 0.5 # only candidates with utility >= this fraction of the best enter the tour
    verify_first_confidence: float = 0.5


class ClassicalPlanner(Planner):
    """FUEL / Nova-2 flavoured: utility = value / cost, optionally refined by an open TSP tour
    over the top-k candidates (pick the first stop of the cheapest tour that visits them)."""
    name = "classical"

    def __init__(self, cfg: ClassicalConfig | None = None):
        self.cfg = cfg or ClassicalConfig()

    def utilities(self, ctx: PlannerContext) -> np.ndarray:
        c = self.cfg
        u = np.zeros(len(ctx.candidates))
        for i, cd in enumerate(ctx.candidates):
            value = cd.gain + (c.verify_bonus * (0.5 + cd.confidence) if cd.kind == "verify" else 0.0)
            if cd.kind == "fallback":
                value = 1e-3
            cost = cd.path_cost + c.yaw_cost * abs(float(angle_diff(cd.yaw, ctx.yaw))) + c.cost_offset
            u[i] = value / cost
        return u

    def select(self, ctx: PlannerContext) -> int:
        u = self.utilities(ctx)
        verify = [i for i, cd in enumerate(ctx.candidates)
                  if cd.kind == "verify" and cd.confidence >= self.cfg.verify_first_confidence]
        if verify:                                  # resolve likely detections first (cheap, high value)
            return max(verify, key=lambda i: u[i])
        if not self.cfg.use_tsp or len(ctx.candidates) <= 2:
            return int(np.argmax(u))
        # TSP over the candidates whose utility is close to the best one only (otherwise the tour's
        # first stop is just "the nearest of the top k", regardless of value)
        good = [i for i in np.argsort(-u) if u[i] >= self.cfg.tsp_min_rel_utility * u.max()]
        top = good[:self.cfg.tsp_top_k]
        if len(top) <= 1:
            return int(np.argmax(u))
        pts = np.array([ctx.position[:2]] + [ctx.candidates[i].position[:2] for i in top])
        cost = np.linalg.norm(pts[:, None] - pts[None], axis=-1) * self.cfg.detour_factor
        for k, i in enumerate(top):                 # exact path cost from the drone
            cost[0, k + 1] = cost[k + 1, 0] = ctx.candidates[i].path_cost
        tour = open_tour(cost, 0)
        return int(top[tour[1] - 1])


@dataclass
class BeliefClassicalConfig(ClassicalConfig):
    belief_weight: float = 400.0      # coverage-cell equivalents per expected bear detection
    confirm_weight: float = 400.0     # extra for expected detections inside the confirmation range


class BeliefClassicalPlanner(ClassicalPlanner):
    """Classical NBV with the v2 belief: value = coverage gain + w * expected detections under the belief
    (+ verify bonus), cost = path + yaw. Same TSP refinement as ClassicalPlanner. Needs the v2 env
    (candidate.extra['belief_gain'])."""
    name = "classical_belief"

    def __init__(self, cfg: BeliefClassicalConfig | None = None):
        super().__init__(cfg or BeliefClassicalConfig())

    def utilities(self, ctx: PlannerContext) -> np.ndarray:
        c = self.cfg
        assert isinstance(c, BeliefClassicalConfig)
        u = np.zeros(len(ctx.candidates))
        for i, cd in enumerate(ctx.candidates):
            value = (cd.gain + c.belief_weight * cd.extra.get("belief_gain", 0.0)
                     + c.confirm_weight * cd.extra.get("belief_gain_confirm", 0.0))
            if cd.kind == "verify":
                value += c.verify_bonus * (0.5 + cd.confidence)
            if cd.kind == "fallback":
                value = 1e-3
            cost = cd.path_cost + c.yaw_cost * abs(float(angle_diff(cd.yaw, ctx.yaw))) + c.cost_offset
            u[i] = value / cost
        return u


class TeacherPlanner(Planner):
    """PRIVILEGED teacher for imitation (ADR 0012 §4): picks the candidate with the lowest
    `env.teacher_costs()` (path to the candidate + GT geodesic distance on to the nearest unfound bear).
    Restricted to the deployable candidate set, so the student can in principle imitate it."""
    name = "teacher"
    privileged = True

    def select(self, ctx: PlannerContext) -> int:
        if ctx.env is None:
            raise RuntimeError("TeacherPlanner needs the env (privileged) in the context")
        return int(np.argmin(ctx.env.teacher_costs(ctx.candidates)))


class ScorerPlanner(Planner):
    """Deployable learned planner: `score_fn(obs) -> logits (K,)` over the v2 observation (torch model or
    ONNX runtime); argmax over the valid candidates."""

    def __init__(self, score_fn, name: str = "learned"):
        self.score_fn = score_fn
        self.name = name

    def select(self, ctx: PlannerContext) -> int:
        if ctx.obs is None or "map" not in ctx.obs:
            raise RuntimeError("ScorerPlanner needs the v2 observation in the context")
        logits = np.asarray(self.score_fn(ctx.obs), dtype=np.float64)[:len(ctx.candidates)]
        return int(np.argmax(logits))


class OraclePlanner(Planner):
    """Privileged: knows where the unfound objects are and flies to a confirming view of the next
    object of a TSP tour over them. Upper bound for the planner layer; not deployable."""
    name = "oracle"

    def select(self, ctx: PlannerContext) -> int:
        raise RuntimeError("OraclePlanner produces goals directly; use goal()")

    def goal(self, ctx: PlannerContext) -> Goal | None:
        priv = ctx.privileged or {}
        targets = priv.get("unfound_objects", [])
        views = priv.get("object_views", {})
        if not targets:
            return None
        ids = [t for t in targets if t in views]
        if not ids:
            return None
        pts = np.array([ctx.position[:2]] + [views[t]["position"][:2] for t in ids])
        cost = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        for k, t in enumerate(ids):
            cost[0, k + 1] = cost[k + 1, 0] = views[t]["path_cost"]
        tour = open_tour(cost, 0)
        t = ids[tour[1] - 1]
        v = views[t]
        return Goal(stamp=ctx.time, position=np.asarray(v["position"], dtype=float),
                    look_at=np.asarray(v["look_at"], dtype=float), kind="oracle")


def yaw_towards(src, dst) -> float:
    return math.atan2(dst[1] - src[1], dst[0] - src[0])
