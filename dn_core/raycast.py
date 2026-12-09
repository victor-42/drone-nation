"""Vectorised ray marching on 2.5D height fields and 2D occupancy grids (numpy).

A 2.5D height field stores, per cell, the top height of whatever solid stands
on the floor there (0 = bare floor). A point (x, y, z) is inside an obstacle if
z < height[cell]. The ceiling (if given) is a solid plane at z = ceiling.

Marching uses a fixed step of `step_frac * resolution`. With the default 0.5,
obstacles at least two cells thick cannot be skipped; scene generators must
keep walls >= 2 cells thick (checked in dn_sim.scenes).
"""
from __future__ import annotations

import numpy as np

from dn_core.grid import GridSpec


def raymarch_heightfield(
    height: np.ndarray,
    spec: GridSpec,
    origins: np.ndarray,
    dirs: np.ndarray,
    max_range: float,
    *,
    ceiling: float | None = None,
    step_frac: float = 0.5,
    out_of_bounds_solid: bool = True,
    extra_solid=None,
) -> tuple[np.ndarray, np.ndarray]:
    """March rays through a height field.

    origins: (R,3) or (3,), dirs: (R,3) unit vectors.
    extra_solid: optional callable(points (R,S,3)) -> bool (R,S) for dynamic
        obstacles (e.g. walking people), OR-ed with the height field.
    Returns (distance (R,), hit (R,) bool). Rays without a hit return max_range.
    """
    dirs = np.asarray(dirs, dtype=float).reshape(-1, 3)
    origins = np.broadcast_to(np.asarray(origins, dtype=float), dirs.shape)
    step = step_frac * spec.resolution
    ts = np.arange(step, max_range + 1e-9, step)                      # (S,)
    pts = origins[:, None, :] + dirs[:, None, :] * ts[None, :, None]  # (R,S,3)
    ij = spec.world_to_cell(pts[..., :2])
    inb = spec.in_bounds(ij)
    ijc = spec.clip(ij)
    h = height[ijc[..., 0], ijc[..., 1]]
    solid = pts[..., 2] < h
    solid |= pts[..., 2] <= 0.0
    if ceiling is not None:
        solid |= pts[..., 2] >= ceiling
    if out_of_bounds_solid:
        solid |= ~inb
    else:
        solid &= inb
    if extra_solid is not None:
        solid |= extra_solid(pts)
    any_hit = solid.any(axis=1)
    first = np.argmax(solid, axis=1)
    dist = np.where(any_hit, ts[first], max_range)
    return dist, any_hit


def line_of_sight(
    height: np.ndarray,
    spec: GridSpec,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    end_tolerance: float = 0.15,
    ceiling: float | None = None,
) -> np.ndarray:
    """True where the segment p0 -> p1 is free (ignores the last `end_tolerance` metres,
    so an object resting on a surface does not occlude itself). p0, p1: (N,3) or (3,)."""
    p0 = np.atleast_2d(np.asarray(p0, dtype=float))
    p1 = np.atleast_2d(np.asarray(p1, dtype=float))
    p0, p1 = np.broadcast_arrays(p0, p1)
    seg = p1 - p0
    length = np.linalg.norm(seg, axis=1)
    out = np.ones(len(p0), dtype=bool)
    ok = length > end_tolerance + 1e-6
    if not ok.any():
        return out
    dirs = seg[ok] / length[ok, None]
    dist, hit = raymarch_heightfield(height, spec, p0[ok], dirs, float(length[ok].max()), ceiling=ceiling)
    out[ok] = ~(hit & (dist < length[ok] - end_tolerance))
    return out


def raycast_2d(
    occupied: np.ndarray,
    spec: GridSpec,
    origin_xy: np.ndarray,
    angles: np.ndarray,
    max_range: float,
    *,
    step_frac: float = 0.5,
    out_of_bounds_solid: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """2D ray march on a boolean occupancy grid. Returns (distance (R,), hit (R,))."""
    angles = np.asarray(angles, dtype=float).reshape(-1)
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    step = step_frac * spec.resolution
    ts = np.arange(step, max_range + 1e-9, step)
    pts = np.asarray(origin_xy, dtype=float)[None, None, :2] + dirs[:, None, :] * ts[None, :, None]
    ij = spec.world_to_cell(pts)
    inb = spec.in_bounds(ij)
    ijc = spec.clip(ij)
    solid = occupied[ijc[..., 0], ijc[..., 1]] & inb
    if out_of_bounds_solid:
        solid |= ~inb
    any_hit = solid.any(axis=1)
    first = np.argmax(solid, axis=1)
    return np.where(any_hit, ts[first], max_range), any_hit


def cells_along_rays_2d(
    spec: GridSpec,
    origin_xy: np.ndarray,
    angles: np.ndarray,
    lengths: np.ndarray,
    *,
    step_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Cells visited by rays from origin up to per-ray `lengths` (exclusive of the end cell).
    Returns (ij (K,2) unique in-bounds cells, ray_index (K,) of first ray that visited it)."""
    angles = np.asarray(angles, dtype=float).reshape(-1)
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    if angles.size == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    step = step_frac * spec.resolution
    ts = np.arange(0.0, float(lengths.max()) + 1e-9, step)
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    pts = np.asarray(origin_xy, dtype=float)[None, None, :2] + dirs[:, None, :] * ts[None, :, None]
    valid = ts[None, :] < lengths[:, None]
    ij = spec.world_to_cell(pts)
    valid &= spec.in_bounds(ij)
    ray_idx = np.broadcast_to(np.arange(len(angles))[:, None], valid.shape)
    flat = ij[valid]
    if flat.size == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    lin = flat[:, 0] * spec.shape[1] + flat[:, 1]
    uniq, first = np.unique(lin, return_index=True)
    return flat[first], ray_idx[valid][first]
