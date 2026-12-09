"""Policy-facing depth representation, computed identically on sim and real data.

`LocalObstacleMemory` keeps recent depth returns (world frame, voxel-downsampled,
time-limited) and re-bins them around the *current* pose every step. That gives
the 360 deg, ego-motion-compensated "sector memory" of v0 (which carried over,
lessons §10) from a forward-facing camera. Points that a newer frame sees
through are removed (dynamic obstacles leave the memory).
"""
from __future__ import annotations

import math

import numpy as np

from dn_core.interfaces import DepthPoints, RangeMap
from dn_core.schemas import RangeMapSpec


def bin_points(rel_heading: np.ndarray, spec: RangeMapSpec) -> tuple[np.ndarray, np.ndarray]:
    """Min-range binning of points given relative to the drone in the heading frame (N,3).
    Returns (ranges (n_el, n_az), valid (n_el, n_az))."""
    ranges = np.full((spec.n_el, spec.n_az), spec.max_range, dtype=np.float32)
    valid = np.zeros((spec.n_el, spec.n_az), dtype=bool)
    if len(rel_heading) == 0:
        return ranges, valid
    r = np.linalg.norm(rel_heading, axis=1)
    az = np.arctan2(rel_heading[:, 1], rel_heading[:, 0])
    el = np.arctan2(rel_heading[:, 2], np.hypot(rel_heading[:, 0], rel_heading[:, 1]))
    ia = np.clip(((az + math.pi) / (2 * math.pi) * spec.n_az).astype(int), 0, spec.n_az - 1)
    lo, hi = math.radians(spec.el_min_deg), math.radians(spec.el_max_deg)
    ie = np.floor((el - lo) / (hi - lo) * spec.n_el).astype(int)
    ok = (ie >= 0) & (ie < spec.n_el) & (r < spec.max_range)
    np.minimum.at(ranges, (ie[ok], ia[ok]), r[ok].astype(np.float32))
    valid[ie[ok], ia[ok]] = True
    return ranges, valid


def to_heading_frame(points_world: np.ndarray, position: np.ndarray, yaw: float) -> np.ndarray:
    rel = points_world - position
    c, s = math.cos(yaw), math.sin(yaw)
    out = rel.copy()
    out[:, 0] = c * rel[:, 0] + s * rel[:, 1]
    out[:, 1] = -s * rel[:, 0] + c * rel[:, 1]
    return out


class LocalObstacleMemory:
    def __init__(self, spec: RangeMapSpec, voxel: float = 0.1, max_points: int = 20000):
        self.spec = spec
        self.voxel = voxel
        self.max_points = max_points
        self.points = np.zeros((0, 3))
        self.stamps = np.zeros(0)

    def insert(self, depth: DepthPoints, clear_through: bool = True):
        pts = depth.points[depth.hit]
        if clear_through and len(self.points):
            self._clear(depth)
        if len(pts):
            self.points = np.concatenate([self.points, pts])
            self.stamps = np.concatenate([self.stamps, np.full(len(pts), depth.stamp)])
        keep = self.stamps >= depth.stamp - self.spec.memory_s
        self.points, self.stamps = self.points[keep], self.stamps[keep]
        if len(self.points):
            key = np.floor(self.points / self.voxel).astype(np.int64)
            # keep the newest point per voxel
            order = np.argsort(-self.stamps, kind="stable")
            _, first = np.unique(key[order], axis=0, return_index=True)
            sel = order[first]
            self.points, self.stamps = self.points[sel], self.stamps[sel]
        if len(self.points) > self.max_points:
            newest = np.argsort(-self.stamps)[:self.max_points]
            self.points, self.stamps = self.points[newest], self.stamps[newest]

    def _clear(self, depth: DepthPoints, tol: float = 0.2, cone_deg: float = 2.5):
        """Drop memory points that the new frame sees through (a ray passes beyond them)."""
        vec = depth.points - depth.origin
        rng = np.linalg.norm(vec, axis=1)
        ok = rng > 1e-6
        if not ok.any():
            return
        dirs = vec[ok] / rng[ok, None]
        rng = rng[ok]
        mv = self.points - depth.origin
        mr = np.linalg.norm(mv, axis=1)
        md = mv / np.maximum(mr[:, None], 1e-9)
        cosang = md @ dirs.T                               # (M, R)
        k = np.argmax(cosang, axis=1)
        close = cosang[np.arange(len(k)), k] >= math.cos(math.radians(cone_deg))
        seen_through = close & (rng[k] > mr + tol)
        self.points, self.stamps = self.points[~seen_through], self.stamps[~seen_through]

    def range_map(self, position: np.ndarray, yaw: float, stamp: float) -> RangeMap:
        rel = to_heading_frame(self.points, position, yaw) if len(self.points) else np.zeros((0, 3))
        ranges, valid = bin_points(rel, self.spec)
        return RangeMap(stamp=stamp, ranges=ranges, valid=valid, az_edges=np.array(self.spec.az_edges()),
                        el_edges=np.array(self.spec.el_edges()), max_range=self.spec.max_range)
