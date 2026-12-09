"""Coverage map: which floor / furniture surfaces have been *seen by the RGB camera*
within detection range. Different from occupancy (PLAN §3.3): a bear behind a
sofa is in known free space but not seen.

Uses depth returns that fall into the RGB frustum, so it is computable on the
real drone (depth + RGB extrinsics), not only in sim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints


@dataclass
class CoverageConfig:
    resolution: float = 0.2
    seen_range: float = 3.5        # a surface counts as searched only if seen from at most this distance
    hfov_deg: float = 69.0         # RGB frustum
    vfov_deg: float = 42.0


class CoverageMap:
    def __init__(self, spec: GridSpec, cfg: CoverageConfig | None = None):
        self.cfg = cfg or CoverageConfig()
        self.spec = spec
        self.seen = np.zeros(spec.shape, dtype=bool)
        self.surface = np.zeros(spec.shape, dtype=bool)      # any depth return ever landed here

    def update(self, depth: DepthPoints, cam_rot: np.ndarray) -> int:
        """Mark cells hit by depth returns inside the RGB frustum and range. Returns #newly seen cells."""
        if len(depth.points) == 0:
            return 0
        pts = depth.points[depth.hit]
        if len(pts) == 0:
            return 0
        ij_all = self.spec.world_to_cell(pts[:, :2])
        inb = self.spec.in_bounds(ij_all)
        self.surface[ij_all[inb, 0], ij_all[inb, 1]] = True
        rel = (pts - depth.origin) @ cam_rot
        dist = np.linalg.norm(rel, axis=1)
        az = np.arctan2(rel[:, 1], rel[:, 0])
        el = np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))
        ok = (rel[:, 0] > 0) & (np.abs(az) <= math.radians(self.cfg.hfov_deg) / 2) \
            & (np.abs(el) <= math.radians(self.cfg.vfov_deg) / 2) & (dist <= self.cfg.seen_range) & inb
        ij = ij_all[ok]
        before = int(self.seen.sum())
        self.seen[ij[:, 0], ij[:, 1]] = True
        return int(self.seen.sum()) - before

    def seen_fraction(self, searchable: np.ndarray | None = None) -> float:
        mask = self.surface if searchable is None else searchable
        n = int(mask.sum())
        return float((self.seen & mask).sum() / n) if n else 0.0

    def view_gain(self, occ_blocked: np.ndarray, occ_spec: GridSpec, xy, yaws: np.ndarray,
                  *, n_rays: int = 15, unseen_weight: np.ndarray | None = None) -> np.ndarray:
        """Estimated number of not-yet-seen coverage cells visible from xy for each yaw in `yaws`."""
        return self.view_gain_batch(occ_blocked, occ_spec, np.asarray(xy, dtype=float)[None, :2], yaws,
                                    n_rays=n_rays, unseen_weight=unseen_weight)[0]

    def view_gain_batch(self, occ_blocked: np.ndarray, occ_spec: GridSpec, xys: np.ndarray, yaws: np.ndarray,
                        *, n_rays: int = 15, unseen_weight: np.ndarray | None = None) -> np.ndarray:
        """(P, Y) gains for P positions x Y yaws in one vectorised pass.

        2D approximation: rays fan over the RGB hfov and stop at occupied cells of the occupancy map
        (unknown counts as transparent = optimistic, standard for NBV). Each coverage cell is counted
        once per (position, yaw) even if several rays cross it.
        """
        xys = np.atleast_2d(np.asarray(xys, dtype=float))[:, :2]
        yaws = np.atleast_1d(np.asarray(yaws, dtype=float))
        P, Y = len(xys), len(yaws)
        half = math.radians(self.cfg.hfov_deg) / 2
        rel = np.linspace(-half, half, n_rays)
        ang = (yaws[:, None] + rel[None, :]).reshape(-1)                     # (Y*R,)
        dirs = np.stack([np.cos(ang), np.sin(ang)], -1)
        step = 0.5 * min(occ_spec.resolution, self.spec.resolution)
        ts = np.arange(step, self.cfg.seen_range + 1e-9, step)                 # (S,)
        pts = xys[:, None, None, :] + dirs[None, :, None, :] * ts[None, None, :, None]   # (P, YR, S, 2)
        # stop each ray at the first occupied cell of the occupancy map
        oij = occ_spec.world_to_cell(pts)
        oin = occ_spec.in_bounds(oij)
        oc = occ_spec.clip(oij)
        solid = occ_blocked[oc[..., 0], oc[..., 1]] | ~oin
        # the first blocked sample is still visible (that is the surface the camera sees)
        visible = (np.cumsum(solid, axis=-1) - solid) == 0
        cij = self.spec.world_to_cell(pts)
        cin = self.spec.in_bounds(cij) & visible
        weight = (~self.seen).astype(float) if unseen_weight is None else unseen_weight
        ncell = self.spec.shape[0] * self.spec.shape[1]
        lin = cij[..., 0] * self.spec.shape[1] + cij[..., 1]
        group = (np.arange(P)[:, None, None] * Y + (np.arange(Y * n_rays) // n_rays)[None, :, None])
        key = np.broadcast_to(group, lin.shape)[cin].astype(np.int64) * ncell + lin[cin]
        uniq = np.unique(key)
        w = weight.reshape(-1)[uniq % ncell]
        gains = np.bincount(uniq // ncell, weights=w, minlength=P * Y)
        return gains.reshape(P, Y)
