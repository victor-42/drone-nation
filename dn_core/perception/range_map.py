"""Policy-facing depth representation, computed identically on sim and real data.

`LocalObstacleMemory` keeps recent depth returns (world frame, voxel-downsampled,
time-limited) and re-bins them around the *current* pose every step. That gives
the 360 deg, ego-motion-compensated "sector memory" of v0 (which carried over,
lessons §10) from the range sensors (AOS 7 rig: front ToF + 3 multizone ToF, ADR 0008/0010). Points that a newer frame sees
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
    """Recent depth returns (world frame) re-binned around the current pose.

    Two clearing modes for points a newer frame sees through:
      * zone mode (multizone range rig, ADR 0010): frames carry `sensor`, `rotation` and `zone`
        (dn_core.sensor_rig.zones_to_depth_points); a memory point is dropped if it lies inside a zone of a
        sensor in this frame whose measured range is > its distance + tol (same rule as the Tier-1 env,
        per sensor with its own origin and zone widths);
      * cone mode (dense depth images, legacy): nearest ray within `cone_deg` measured beyond the point.
    `for_rig()` builds the memory exactly like the Tier-1 env keeps it (no voxel downsampling), so the
    deployable range map equals the training one (tests/test_policy_io.py)."""

    def __init__(self, spec: RangeMapSpec, voxel: float | None = 0.1, max_points: int = 20000,
                 sensors: list | None = None, tol: float = 0.2, cone_deg: float = 2.5):
        self.spec = spec
        self.voxel = voxel
        self.max_points = max_points
        self.sensors = {s.name: s for s in (sensors or [])}
        self.tol = tol
        self.cone_deg = cone_deg
        self.points = np.zeros((0, 3))
        self.stamps = np.zeros(0)

    @classmethod
    def for_rig(cls, spec: RangeMapSpec, sensors: list, max_points: int = 20000) -> LocalObstacleMemory:
        return cls(spec, voxel=None, max_points=max_points, sensors=sensors)

    def insert(self, depth: DepthPoints | list[DepthPoints], clear_through: bool = True):
        self.insert_frame(depth if isinstance(depth, (list, tuple)) else [depth], clear_through)

    def insert_frame(self, frames: list[DepthPoints], clear_through: bool = True):
        """One sensing step (all sensors at the same time): clear with every frame first, then add all
        returns, so one sensor never clears another sensor's simultaneous returns."""
        if not frames:
            return
        if clear_through and len(self.points):
            see = np.zeros(len(self.points), dtype=bool)
            for d in frames:
                see |= self._see_through(d)
            self.points, self.stamps = self.points[~see], self.stamps[~see]
        for d in frames:
            pts = np.asarray(d.points, dtype=float).reshape(-1, 3)[np.asarray(d.hit, dtype=bool)]
            if len(pts):
                self.points = np.concatenate([self.points, pts])
                self.stamps = np.concatenate([self.stamps, np.full(len(pts), d.stamp)])
        now = max(d.stamp for d in frames)
        keep = self.stamps >= now - self.spec.memory_s - 1e-6
        self.points, self.stamps = self.points[keep], self.stamps[keep]
        if self.voxel and len(self.points):
            key = np.floor(self.points / self.voxel).astype(np.int64)
            # keep the newest point per voxel
            order = np.argsort(-self.stamps, kind="stable")
            _, first = np.unique(key[order], axis=0, return_index=True)
            sel = order[first]
            self.points, self.stamps = self.points[sel], self.stamps[sel]
        if len(self.points) > self.max_points:
            newest = np.argsort(-self.stamps, kind="stable")[:self.max_points]
            self.points, self.stamps = self.points[newest], self.stamps[newest]

    def _see_through(self, depth: DepthPoints) -> np.ndarray:
        if len(self.points) == 0:
            return np.zeros(0, dtype=bool)
        spec = self.sensors.get(depth.sensor) if depth.sensor is not None else None
        if spec is not None and depth.rotation is not None and depth.zone is not None:
            return self._see_through_zones(depth, spec)
        return self._see_through_cone(depth)

    def _see_through_zones(self, depth: DepthPoints, s) -> np.ndarray:
        from dn_core.sensor_rig import zone_index
        origin = np.asarray(depth.origin, dtype=float)
        zr = np.full(s.n_zones, -np.inf)
        if len(depth.points):
            zr[np.asarray(depth.zone, dtype=np.int64)] = np.linalg.norm(np.asarray(depth.points) - origin, axis=1)
        ps = (self.points - origin) @ np.asarray(depth.rotation, dtype=float)       # world -> sensor frame
        z, inside = zone_index(s, ps)
        return inside & (zr[z] > np.linalg.norm(ps, axis=1) + self.tol)

    def _see_through_cone(self, depth: DepthPoints) -> np.ndarray:
        """Drop memory points that the new frame sees through (a ray passes beyond them)."""
        out = np.zeros(len(self.points), dtype=bool)
        vec = np.asarray(depth.points, dtype=float).reshape(-1, 3) - depth.origin
        rng = np.linalg.norm(vec, axis=1)
        ok = rng > 1e-6
        if not ok.any():
            return out
        dirs = vec[ok] / rng[ok, None]
        rng = rng[ok]
        mv = self.points - depth.origin
        mr = np.linalg.norm(mv, axis=1)
        md = mv / np.maximum(mr[:, None], 1e-9)
        cosang = md @ dirs.T                               # (M, R)
        k = np.argmax(cosang, axis=1)
        close = cosang[np.arange(len(k)), k] >= math.cos(math.radians(self.cone_deg))
        return close & (rng[k] > mr + self.tol)

    def range_map(self, position: np.ndarray, yaw: float, stamp: float) -> RangeMap:
        rel = to_heading_frame(self.points, position, yaw) if len(self.points) else np.zeros((0, 3))
        ranges, valid = bin_points(rel, self.spec)
        return RangeMap(stamp=stamp, ranges=ranges, valid=valid, az_edges=np.array(self.spec.az_edges()),
                        el_edges=np.array(self.spec.el_edges()), max_range=self.spec.max_range)
