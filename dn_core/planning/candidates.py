"""Candidate generation for the search planner (PLAN §3.5).

Candidates are *meaningful and reachable* viewpoints (lesson §6: the action
space carries most of the difficulty):
  * frontier   - a reachable viewpoint next to a frontier cluster, facing the unknown
  * nbv        - sampled reachable viewpoints ranked by expected unseen surface (info gain)
  * verify     - a viewpoint 1-2 m from an unresolved object hypothesis, looking at it
  * fallback   - a short hop in the most open direction (only if nothing else exists)

Reachability uses one Dijkstra field from the drone over *known free* space, so
every candidate comes with its true travel cost (v0 used straight-line checks,
which rejected almost everything behind a corner).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dn_core.geometry import angle_diff, wrap_to_pi
from dn_core.mapping.world_model import WorldModel
from dn_core.planning.distance import DistanceField, nearest_free_cell
from dn_core.raycast import raycast_2d

KINDS = ("frontier", "nbv", "verify", "fallback")


def min_view_distance(dz: float, mount_pitch_deg: float, vfov_deg: float, margin_deg: float = 4.0) -> float:
    """Smallest horizontal distance at which a point `dz` metres below the camera is inside the
    vertical FOV of a camera pitched by `mount_pitch_deg` (negative = down)."""
    lowest = math.radians(-mount_pitch_deg + vfov_deg / 2 - margin_deg)   # depression angle of the lower edge
    if dz <= 0 or lowest >= math.pi / 2:
        return 0.0
    return dz / math.tan(max(lowest, 1e-3))


@dataclass
class Candidate:
    id: int
    kind: str
    position: np.ndarray          # (3,) world
    yaw: float
    path_cost: float              # metres along the free-space path
    gain: float                   # expected newly seen coverage cells
    look_at: np.ndarray | None = None
    hypothesis_id: int = -1
    confidence: float = 0.0
    cell: tuple[int, int] = (0, 0)
    extra: dict = field(default_factory=dict)


@dataclass
class CandidateConfig:
    max_candidates: int = 32
    min_frontier_cluster: int = 4
    frontier_chunk: float = 2.0
    frontier_view_radius: float = 1.5   # how far from the cluster the viewpoint may be
    n_nbv_samples: int = 48
    n_nbv_keep: int = 8
    nbv_max_path: float = 15.0
    n_yaws: int = 8
    verify_distance: tuple[float, float] = (1.0, 2.0)   # horizontal; also bounded by confirm_range in 3D
    verify_min_confidence: float = 0.35
    verify_min_detections: int = 2     # single (often false-positive) detections are only verified ...
    cheap_verify_path: float = 4.0     # ... when the verify view is at most this far along the path
    confirm_range: float = 2.3         # must stay below BeliefConfig.confirm_range (2.5) with a margin
    dedupe_radius: float = 0.6
    min_hop: float = 0.4               # candidates closer than this to the drone are useless
    max_verify_attempts: int = 3       # give up on a hypothesis after this many verify visits
    used_view_radius: float = 0.7      # no new NBV sample this close to an already used view
    camera_pitch_deg: float = -15.0    # RGB camera mount (for verify-view geometry)
    camera_vfov_deg: float = 42.0


class CandidateGenerator:
    """Stateful per mission: remembers dead-end frontiers, used-up views and verification attempts
    (otherwise unobservable unknown space, e.g. behind a wardrobe, stays a frontier forever and the
    planner oscillates; same failure as v0's forced single candidate)."""

    def __init__(self, cfg: CandidateConfig | None = None):
        self.cfg = cfg or CandidateConfig()
        self.reset()

    def reset(self):
        self.dead_frontier: np.ndarray | None = None
        self.used_views: list[np.ndarray] = []
        self.verify_attempts: dict[int, int] = {}

    def feedback(self, cand: Candidate, wm: WorldModel, event: str):
        """Call after the local layer executed `cand` (event as returned by the executor)."""
        if event == "unreachable":
            # the believed map disagrees with reality: do not offer this place again
            self.used_views.append(cand.position[:2].copy())
            if cand.kind == "verify":
                self.verify_attempts[cand.hypothesis_id] = self.verify_attempts.get(cand.hypothesis_id, 0) + 1
            if cand.kind == "frontier" and "cells" in cand.extra:
                if self.dead_frontier is None or self.dead_frontier.shape != wm.occ.spec.shape:
                    self.dead_frontier = np.zeros(wm.occ.spec.shape, dtype=bool)
                cells = cand.extra["cells"]
                self.dead_frontier[cells[:, 0], cells[:, 1]] = True
            return
        if event != "arrived":
            return
        if cand.kind == "frontier" and "cells" in cand.extra:
            if self.dead_frontier is None or self.dead_frontier.shape != wm.occ.spec.shape:
                self.dead_frontier = np.zeros(wm.occ.spec.shape, dtype=bool)
            cells = cand.extra["cells"]
            still = wm.occ.frontier_mask()[cells[:, 0], cells[:, 1]]
            self.dead_frontier[cells[still, 0], cells[still, 1]] = True
        elif cand.kind == "nbv":
            self.used_views.append(cand.position[:2].copy())
        elif cand.kind == "verify":
            self.verify_attempts[cand.hypothesis_id] = self.verify_attempts.get(cand.hypothesis_id, 0) + 1

    def generate(self, wm: WorldModel, position: np.ndarray, yaw: float,
                 rng: np.random.Generator) -> tuple[list[Candidate], DistanceField | None]:
        c = self.cfg
        occ = wm.occ
        spec = occ.spec
        free = occ.traversable()
        start = nearest_free_cell(free, spec.world_to_cell(position[:2]), 8)
        if start is None:
            return self._fallback(wm, position, yaw, None), None
        field_ = DistanceField(free, spec, start)
        dist = field_.dist
        reach = np.isfinite(dist)
        z = wm.envelope.cruise_z
        out: list[Candidate] = []
        blocked2d = occ.occupied_mask()

        # --- verify views for unresolved hypotheses ----------------------------------
        xx, yy = spec.cell_centers()
        for h in wm.belief.unresolved(c.verify_min_confidence):
            if self.verify_attempts.get(h.id, 0) >= c.max_verify_attempts:
                continue
            weak = h.n_detections < c.verify_min_detections   # single sightings: only verify if it is cheap
            d = np.hypot(xx - h.position[0], yy - h.position[1])
            dz = z - h.position[2]
            # horizontal distance band: inside the vertical FOV (lo) and within confirm range in 3D (hi)
            lo = max(c.verify_distance[0], min_view_distance(dz, c.camera_pitch_deg, c.camera_vfov_deg))
            hi3 = c.confirm_range ** 2 - dz ** 2
            hi = min(c.verify_distance[1], math.sqrt(hi3)) if hi3 > 0 else -1.0
            if hi < lo:
                continue                      # cannot be confirmed from cruise height
            ring = reach & (d >= lo) & (d <= hi)
            if not ring.any():
                continue
            cells = np.argwhere(ring)
            # prefer the middle of the band (well inside FOV and confirm range), then short paths
            target = 0.5 * (lo + hi)
            score = dist[ring] + 2.0 * np.abs(d[ring] - target)
            order = np.argsort(score)[:30]
            chosen = None
            for k in order:
                p = spec.cell_to_world(cells[k])
                ang = math.atan2(h.position[1] - p[1], h.position[0] - p[0])
                rng_hit, hit = raycast_2d(blocked2d, spec, p, np.array([ang]), float(d[tuple(cells[k])]))
                if not hit[0] or rng_hit[0] >= d[tuple(cells[k])] - 0.3:
                    chosen = (cells[k], p, ang)
                    break
            if chosen is None:
                continue                      # no line of sight from any ring cell right now
            cell, p, ang = chosen
            if weak and dist[tuple(cell)] > c.cheap_verify_path:
                continue
            out.append(Candidate(-1, "verify", np.array([p[0], p[1], z]), ang, float(dist[tuple(cell)]), 0.0,
                                 look_at=h.position.copy(), hypothesis_id=h.id, confidence=h.confidence,
                                 cell=(int(cell[0]), int(cell[1]))))

        # --- frontier viewpoints ----------------------------------------------------
        yaws = np.linspace(-math.pi, math.pi, c.n_yaws, endpoint=False)
        exclude = self.dead_frontier if (self.dead_frontier is not None
                                         and self.dead_frontier.shape == spec.shape) else None
        views = []
        for cluster in occ.frontier_clusters(c.min_frontier_cluster, c.frontier_chunk, exclude):
            centroid = spec.cell_to_world(cluster.mean(axis=0))
            d = np.hypot(xx - centroid[0], yy - centroid[1])
            near = reach & (d <= c.frontier_view_radius)
            if not near.any():
                continue
            cells = np.argwhere(near)
            k = int(np.argmin(dist[near] + 0.5 * d[near]))
            views.append((cells[k], spec.cell_to_world(cells[k]), centroid, cluster))
        if views:
            gains_all = wm.coverage.view_gain_batch(blocked2d, spec, np.array([v[1] for v in views]), yaws)
            for (cell, p, centroid, cluster), gains in zip(views, gains_all):
                j = int(np.argmax(gains))
                if gains[j] <= 0:
                    j = int(np.argmin(np.abs(angle_diff(yaws, math.atan2(centroid[1] - p[1], centroid[0] - p[0])))))
                out.append(Candidate(-1, "frontier", np.array([p[0], p[1], z]), float(yaws[j]),
                                     float(dist[tuple(cell)]), float(gains[j]), cell=(int(cell[0]), int(cell[1])),
                                     extra={"cluster_size": len(cluster), "cells": cluster}))

        # --- next-best-view samples ---------------------------------------------------
        pool_mask = reach & (dist <= c.nbv_max_path)
        for v in self.used_views:
            pool_mask &= np.hypot(xx - v[0], yy - v[1]) > c.used_view_radius
        pool = np.argwhere(pool_mask)
        if len(pool):
            pick = pool[rng.choice(len(pool), size=min(c.n_nbv_samples, len(pool)), replace=False)]
            pts = spec.cell_to_world(pick)
            gains = wm.coverage.view_gain_batch(blocked2d, spec, pts, yaws)          # (P, Y)
            best_j = np.argmax(gains, axis=1)
            best_g = gains[np.arange(len(pick)), best_j]
            util = best_g / (1.0 + dist[pick[:, 0], pick[:, 1]])
            for k in np.argsort(-util)[:c.n_nbv_keep]:
                if best_g[k] <= 0:
                    continue
                cell = pick[k]
                out.append(Candidate(-1, "nbv", np.array([pts[k][0], pts[k][1], z]), float(yaws[best_j[k]]),
                                     float(dist[tuple(cell)]), float(best_g[k]), cell=(int(cell[0]), int(cell[1]))))

        out = [cd for cd in out if cd.kind == "verify" or
               np.linalg.norm(cd.position[:2] - position[:2]) >= c.min_hop or cd.gain > 0]
        out = self._dedupe(out)
        if not out:
            out = self._fallback(wm, position, yaw, field_)
        out = self._truncate(out)
        for i, cd in enumerate(out):
            cd.id = i
        return out, field_

    def _dedupe(self, cands: list[Candidate]) -> list[Candidate]:
        prio = {"verify": 0, "frontier": 1, "nbv": 2, "fallback": 3}
        cands = sorted(cands, key=lambda cd: (prio[cd.kind], -cd.gain))
        kept: list[Candidate] = []
        for cd in cands:
            if cd.kind != "verify" and any(
                    np.linalg.norm(cd.position[:2] - k.position[:2]) < self.cfg.dedupe_radius
                    and abs(float(angle_diff(cd.yaw, k.yaw))) < math.pi / 4 for k in kept):
                continue
            kept.append(cd)
        return kept

    def _truncate(self, cands: list[Candidate]) -> list[Candidate]:
        if len(cands) <= self.cfg.max_candidates:
            return cands
        verify = [cd for cd in cands if cd.kind == "verify"]
        rest = sorted([cd for cd in cands if cd.kind != "verify"], key=lambda cd: -cd.gain / (1.0 + cd.path_cost))
        return (verify + rest)[:self.cfg.max_candidates]

    def _fallback(self, wm: WorldModel, position, yaw, field_) -> list[Candidate]:
        """Turn on the spot toward the most open direction (also forces new depth data)."""
        occ = wm.occ
        angles = wrap_to_pi(yaw + np.linspace(0, 2 * math.pi, 8, endpoint=False))
        rng_, _ = raycast_2d(occ.occupied_mask(), occ.spec, position, angles, 3.0)
        k = int(np.argmax(rng_))
        hop = min(1.0, max(0.0, float(rng_[k]) - wm.envelope.inflation_radius))
        p = position[:2] + hop * np.array([math.cos(angles[k]), math.sin(angles[k])])
        return [Candidate(0, "fallback", np.array([p[0], p[1], wm.envelope.cruise_z]), float(angles[k]),
                          hop, 0.0)]


# ----------------------------------------------------------------------------- features
FEATURE_NAMES = (
    "dx_heading", "dy_heading", "dist_euclid", "path_cost", "detour_ratio",
    "gain", "yaw_change_sin", "yaw_change_cos", "confidence",
    "is_frontier", "is_nbv", "is_verify", "is_fallback",
    "local_unknown_frac", "local_seen_frac",
)
FEATURE_DIM = len(FEATURE_NAMES)
FEATURE_SCHEMA_VERSION = 1


def candidate_features(cands: list[Candidate], wm: WorldModel, position: np.ndarray, yaw: float,
                       *, dist_scale: float = 10.0, gain_scale: float = 100.0, local_radius: float = 2.0) -> np.ndarray:
    """(N, FEATURE_DIM) float32 token features. Only uses data available on the real drone."""
    feats = np.zeros((len(cands), FEATURE_DIM), dtype=np.float32)
    known = wm.occ.known_mask()
    cov = wm.coverage
    c, s = math.cos(yaw), math.sin(yaw)
    for i, cd in enumerate(cands):
        d = cd.position[:2] - position[:2]
        dx, dy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        de = float(np.hypot(*d))
        dyaw = float(angle_diff(cd.yaw, yaw))
        ij = wm.occ.spec.world_to_cell(cd.position[:2])
        r = int(local_radius / wm.occ.spec.resolution)
        win = known[max(0, ij[0] - r):ij[0] + r + 1, max(0, ij[1] - r):ij[1] + r + 1]
        ij2 = cov.spec.world_to_cell(cd.position[:2])
        r2 = int(local_radius / cov.spec.resolution)
        win2 = cov.seen[max(0, ij2[0] - r2):ij2[0] + r2 + 1, max(0, ij2[1] - r2):ij2[1] + r2 + 1]
        feats[i] = [
            dx / dist_scale, dy / dist_scale, de / dist_scale, cd.path_cost / dist_scale,
            min(3.0, cd.path_cost / max(de, 0.1)) if de > 0.1 else 1.0,
            cd.gain / gain_scale, math.sin(dyaw), math.cos(dyaw), cd.confidence,
            cd.kind == "frontier", cd.kind == "nbv", cd.kind == "verify", cd.kind == "fallback",
            1.0 - float(win.mean()) if win.size else 1.0,
            float(win2.mean()) if win2.size else 0.0,
        ]
    return feats


GLOBAL_FEATURE_NAMES = ("time_frac", "n_confirmed_scaled", "known_frac", "seen_frac", "n_candidates_frac",
                        "n_unresolved_scaled")
GLOBAL_DIM = len(GLOBAL_FEATURE_NAMES)


def global_features(wm: WorldModel, time: float, time_budget: float, n_candidates: int,
                    max_candidates: int) -> np.ndarray:
    return np.array([
        time / time_budget,
        len(wm.belief.confirmed()) / 10.0,
        wm.occ.known_area() / 200.0,      # explored m^2 (map-size independent; no building size known)
        wm.coverage.seen_fraction(),
        n_candidates / max_candidates,
        len(wm.belief.unresolved()) / 10.0,
    ], dtype=np.float32)


def build_observation(cands: list[Candidate], wm: WorldModel, position: np.ndarray, yaw: float, time: float,
                      time_budget: float, max_candidates: int) -> dict:
    """The scorer observation, identical in the abstract env, Isaac and on the drone."""
    tokens = np.zeros((max_candidates, FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(max_candidates, dtype=bool)
    n = min(len(cands), max_candidates)
    if n:
        tokens[:n] = candidate_features(cands[:n], wm, position, yaw)
        mask[:n] = True
    return {"tokens": tokens, "mask": mask,
            "global": global_features(wm, time, time_budget, n, max_candidates)}
