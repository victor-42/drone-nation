"""Slab occupancy map: a 2D log-odds grid of the horizontal slab the drone flies in.

Fed with `DepthPoints` (sim ray-casts or a real depth camera). Only the part of
each ray inside the slab [z_lo, z_hi] carries information: samples inside the
slab before the return are free, a return inside the slab is occupied. A ray
that ends on the floor or on low furniture still clears the slab cells it
crossed. This is the 2.5D stand-in for an nvblox-style voxel map (PLAN §3.3);
the interface (update / free / frontier) is what the planner depends on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints
from dn_core.planning.distance import clearance_map
from dn_core.planning.envelope import FlightEnvelope


@dataclass
class OccupancyConfig:
    resolution: float = 0.1
    l_free: float = -0.4
    l_occ: float = 0.85
    l_min: float = -2.0
    l_max: float = 3.5
    occ_threshold: float = 0.6
    free_threshold: float = -0.6
    slab_above: float = 0.4          # slab top = cruise_z + slab_above


class SlabOccupancyMap:
    UNKNOWN, FREE, OCCUPIED = 0, 1, 2

    def __init__(self, spec: GridSpec, envelope: FlightEnvelope, cfg: OccupancyConfig | None = None):
        self.cfg = cfg or OccupancyConfig()
        self.spec = spec
        self.env = envelope
        self.log_odds = np.zeros(spec.shape, dtype=np.float32)
        self.z_lo = envelope.obstacle_z
        self.z_hi = envelope.cruise_z + self.cfg.slab_above
        self._free_cache = None

    # ------------------------------------------------------------------ update
    def update(self, depth: DepthPoints) -> int:
        """Integrate one depth frame. Returns the number of cells that became known."""
        if len(depth.points) == 0:
            return 0
        was_known = self.known_mask()
        o = depth.origin
        pts = depth.points
        vec = pts - o
        length = np.linalg.norm(vec, axis=1)
        ok = length > 1e-6
        vec, length, pts, hit = vec[ok], length[ok], pts[ok], depth.hit[ok]
        dirs = vec / length[:, None]
        step = 0.5 * self.spec.resolution
        ts = np.arange(0.0, float(length.max()) + 1e-9, step)
        samples = o[None, None, :] + dirs[:, None, :] * ts[None, :, None]          # (R,S,3)
        before_end = ts[None, :] < (length[:, None] - self.spec.resolution)
        # 2.5D free-space evidence: a ray sample at height z proves the cell's top is below z. Only
        # samples at or below obstacle_z (= z_lo) prove the cell is free for the drone; samples higher up
        # say nothing about furniture between z_lo and the ray (reviewer finding: rays passing over a
        # 1.25 m cabinet used to erase it).
        low_enough = (samples[..., 2] <= self.z_lo) & (samples[..., 2] >= 0.02)
        free_ij = self.spec.world_to_cell(samples[before_end & low_enough][:, :2])
        occ_sel = hit & (pts[:, 2] >= self.z_lo) & (pts[:, 2] <= self.z_hi)
        occ_ij = self.spec.world_to_cell(pts[occ_sel][:, :2])
        # occupied evidence wins over free evidence for the same cell in the same frame
        if len(occ_ij) and len(free_ij):
            occ_lin = set((occ_ij[:, 0] * self.spec.shape[1] + occ_ij[:, 1]).tolist())
            lin = free_ij[:, 0] * self.spec.shape[1] + free_ij[:, 1]
            free_ij = free_ij[~np.isin(lin, list(occ_lin))]
        self._apply(free_ij, self.cfg.l_free)
        self._apply(occ_ij, self.cfg.l_occ)
        self._free_cache = None
        return int((self.known_mask() & ~was_known).sum())

    def _apply(self, ij: np.ndarray, delta: float):
        if len(ij) == 0:
            return
        ij = ij[self.spec.in_bounds(ij)]
        lin = np.unique(ij[:, 0] * self.spec.shape[1] + ij[:, 1])
        flat = self.log_odds.reshape(-1)
        flat[lin] = np.clip(flat[lin] + delta, self.cfg.l_min, self.cfg.l_max)

    def mark_free_disk(self, xy, radius: float):
        """Mark the drone's own footprint as free (it is standing there)."""
        xx, yy = self.spec.cell_centers()
        m = (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= radius ** 2
        self.log_odds[m] = np.minimum(self.log_odds[m], self.cfg.free_threshold - 0.1)
        self._free_cache = None

    # ------------------------------------------------------------------ queries
    def state(self) -> np.ndarray:
        s = np.zeros(self.spec.shape, dtype=np.int8)
        s[self.log_odds <= self.cfg.free_threshold] = self.FREE
        s[self.log_odds >= self.cfg.occ_threshold] = self.OCCUPIED
        return s

    def known_mask(self) -> np.ndarray:
        return (self.log_odds <= self.cfg.free_threshold) | (self.log_odds >= self.cfg.occ_threshold)

    def occupied_mask(self) -> np.ndarray:
        return self.log_odds >= self.cfg.occ_threshold

    def known_free_mask(self) -> np.ndarray:
        return self.log_odds <= self.cfg.free_threshold

    def traversable(self, *, unknown_is_free: bool = False) -> np.ndarray:
        """Cells where the drone centre may go: known free (or unknown, optimistic), inflated by envelope."""
        key = bool(unknown_is_free)
        if self._free_cache is not None and key in self._free_cache:
            return self._free_cache[key]
        # only real obstacles are inflated; unknown space is either excluded or allowed
        clear = clearance_map(self.occupied_mask(), self.spec.resolution) >= self.env.inflation_radius
        out = clear if unknown_is_free else clear & self.known_free_mask()
        self._free_cache = self._free_cache or {}
        self._free_cache[key] = out
        return out

    def frontier_mask(self) -> np.ndarray:
        """Known-free cells with at least one unknown 4-neighbour."""
        unknown = ~self.known_mask()
        nb = np.zeros_like(unknown)
        nb[1:, :] |= unknown[:-1, :]
        nb[:-1, :] |= unknown[1:, :]
        nb[:, 1:] |= unknown[:, :-1]
        nb[:, :-1] |= unknown[:, 1:]
        return self.known_free_mask() & nb

    def frontier_clusters(self, min_size: int = 3, max_cluster_extent: float = 2.0,
                          exclude: np.ndarray | None = None) -> list[np.ndarray]:
        """Connected frontier components, split into chunks no larger than `max_cluster_extent`
        (a ring-shaped frontier would otherwise become one useless cluster; v0 lesson).
        `exclude`: bool mask of frontier cells known to be dead ends (unobservable unknown space)."""
        mask = self.frontier_mask()
        if exclude is not None:
            mask &= ~exclude
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        clusters = []
        chunk = max(1, int(round(max_cluster_extent / self.spec.resolution)))
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < min_size:
                continue
            keys = cells // chunk
            _, inv = np.unique(keys[:, 0] * 100003 + keys[:, 1], return_inverse=True)
            for g in range(inv.max() + 1):
                part = cells[inv == g]
                if len(part) >= min_size:
                    clusters.append(part)
        return clusters

    def known_area(self) -> float:
        """Explored area in m^2 (independent of the map bounds)."""
        return float(self.known_mask().sum()) * self.spec.resolution ** 2

    def known_fraction(self) -> float:
        return float(self.known_mask().mean())
