"""Object belief map: per-class 3D hypotheses with log-odds (PLAN §3.3).

Successor of v0's ObjectSlotTracker with two fixes:
  * a *miss* only counts when the hypothesis was actually observable this frame
    (inside the RGB frustum, in range and not occluded according to the depth
    frame), instead of "the drone passed nearby";
  * confirmation needs a close view (`confirm_range`) *and* repeated
    detections, so a single far false positive cannot be counted as a find.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.interfaces import DepthPoints, Detection, ObjectHypothesis


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


@dataclass
class BeliefConfig:
    target_classes: tuple[str, ...] = ("teddy_bear",)
    association_radius: float = 0.8
    prior: float = 0.25
    det_gain: float = 1.0           # log-odds per detection, scaled by (0.5 + 0.5 * confidence)
    miss_gain: float = -0.25        # log-odds per observable miss (small: partial occlusion is common)
    confirm_confidence: float = 0.9
    confirm_range: float = 2.5
    confirm_min_detections: int = 3
    # alternative confirmation for partially occluded objects (misses are expected there): many
    # consistent close-range detections at the same place. Random false positives never accumulate this.
    confirm_close_detections: int = 5
    confirm_close_min_confidence: float = 0.6
    prune_log_odds: float = -2.5
    max_hypotheses: int = 64
    hfov_deg: float = 69.0
    vfov_deg: float = 42.0
    observe_range: float = 3.0       # misses only count when the hypothesis is closer than this
    occlusion_tolerance: float = 0.3


class ObjectBeliefMap:
    def __init__(self, cfg: BeliefConfig | None = None):
        self.cfg = cfg or BeliefConfig()
        self.hypotheses: dict[int, ObjectHypothesis] = {}
        self._next_id = 0
        self.n_fused = 0            # total detections fused (progress signal for mission executives)

    # ------------------------------------------------------------------ update
    def update(self, detections: list[Detection], cam_pos: np.ndarray, cam_rot: np.ndarray,
               depth: DepthPoints | None = None) -> list[int]:
        """Fuse one frame. Returns ids of hypotheses that became confirmed in this call."""
        c = self.cfg
        cam_pos = np.asarray(cam_pos, dtype=float)
        touched: set[int] = set()
        for det in detections:
            if det.class_name not in c.target_classes or det.position is None:
                continue
            hid = self._associate(det.class_name, det.position)
            dist = float(np.linalg.norm(det.position - cam_pos))
            if hid is None:
                hid = self._spawn(det.class_name, det.position, protect=touched)
            h = self.hypotheses[hid]
            n = h.n_detections
            # range-weighted running mean: close views count more
            w_new = 1.0 / max(0.25, dist) ** 2
            h.position = (h.position * h.weight + det.position * w_new) / (h.weight + w_new)
            h.weight += w_new
            h.log_odds += c.det_gain * (0.5 + 0.5 * float(det.confidence))
            h.n_detections = n + 1
            self.n_fused += 1
            h.closest_view = min(h.closest_view, dist)
            if dist <= c.confirm_range:
                h.n_close += 1
            touched.add(hid)

        for hid, h in list(self.hypotheses.items()):
            if hid in touched or h.confirmed:
                continue
            if self._observable(h.position, cam_pos, cam_rot, depth):
                h.log_odds += c.miss_gain
            if h.log_odds < c.prune_log_odds:
                del self.hypotheses[hid]

        newly = []
        for hid in touched:
            h = self.hypotheses.get(hid)
            if h is None or h.confirmed:
                continue
            strong = h.confidence >= c.confirm_confidence and h.n_detections >= c.confirm_min_detections
            repeated = h.n_close >= c.confirm_close_detections and h.confidence >= c.confirm_close_min_confidence
            if h.closest_view <= c.confirm_range and (strong or repeated):
                h.confirmed = True
                newly.append(hid)
        return newly

    def _observable(self, p, cam_pos, cam_rot, depth: DepthPoints | None) -> bool:
        c = self.cfg
        rel = (p - cam_pos) @ cam_rot
        dist = float(np.linalg.norm(rel))
        if rel[0] <= 0 or dist > c.observe_range:
            return False
        az = math.atan2(rel[1], rel[0])
        el = math.atan2(rel[2], math.hypot(rel[0], rel[1]))
        if abs(az) > math.radians(c.hfov_deg) / 2 or abs(el) > math.radians(c.vfov_deg) / 2:
            return False
        if depth is None or len(depth.points) == 0:
            return True
        # occlusion test against the depth frame: nearest depth ray in angle
        vec = depth.points - depth.origin
        rng_ = np.linalg.norm(vec, axis=1)
        dirs = vec / np.maximum(rng_[:, None], 1e-9)
        target_dir = (p - depth.origin) / max(1e-9, float(np.linalg.norm(p - depth.origin)))
        k = int(np.argmax(dirs @ target_dir))
        if float(dirs[k] @ target_dir) < math.cos(math.radians(4.0)):
            return False    # no depth ray close enough in angle -> unknown, do not penalise
        return bool(rng_[k] >= np.linalg.norm(p - depth.origin) - c.occlusion_tolerance)

    def _associate(self, cls: str, pos) -> int | None:
        best, best_d = None, self.cfg.association_radius
        for hid, h in self.hypotheses.items():
            if h.class_name != cls:
                continue
            d = float(np.linalg.norm(h.position - pos))
            if d < best_d:
                best, best_d = hid, d
        return best

    def _spawn(self, cls: str, pos, protect: set[int] | None = None) -> int:
        if len(self.hypotheses) >= self.cfg.max_hypotheses:
            protect = protect or set()
            weakest = min((h for h in self.hypotheses.values() if not h.confirmed and h.id not in protect),
                          key=lambda h: h.log_odds, default=None)
            if weakest is not None:
                del self.hypotheses[weakest.id]
        hid = self._next_id
        self._next_id += 1
        self.hypotheses[hid] = ObjectHypothesis(hid, cls, np.asarray(pos, dtype=float).copy(),
                                                _logit(self.cfg.prior))
        return hid

    # ------------------------------------------------------------------ queries
    def confirmed(self) -> list[ObjectHypothesis]:
        return [h for h in self.hypotheses.values() if h.confirmed]

    def unresolved(self, min_confidence: float = 0.2) -> list[ObjectHypothesis]:
        return [h for h in self.hypotheses.values() if not h.confirmed and h.confidence >= min_confidence]
