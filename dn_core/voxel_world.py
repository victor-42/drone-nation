"""3D occupancy world as per-cell voxel columns (sim-v2, ADR 0013).

Every 2D cell (the scene's `GridSpec`, 5 cm) stores a 63-bit column: bit k set = the voxel
[k*dz, (k+1)*dz) is solid (dz = 5 cm -> 0 .. 3.15 m, above every generated ceiling). This represents
overhangs (table tops, wall cabinets, door lintels, hanging lamps), thin legs and shelves with gaps, and is
cheap on the GPU: a point query is one gather + one shift; coarsening is a bitwise OR (conservative);
a drone cylinder vs voxels is one AND with a z-band mask per body cell.

The ceiling is a separate plane (scene.ceiling) as before; the floor is z <= 0.

Compatibility (2.5D): `from_heightfield` builds the column `z < height` (quantised up to dz), and
`projected_height` derives a 2.5D height map for legacy consumers (see its doc).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.grid import GridSpec

DZ = 0.05
NZ = 63                      # bits used (int64, sign bit never set)


def z_index(z, dz: float = DZ):
    return np.floor(np.asarray(z, dtype=float) / dz + 1e-9).astype(np.int64)


def band_mask(z0: float, z1: float, dz: float = DZ) -> int:
    """Bit mask of all voxels overlapping the open band (z0, z1)."""
    k0 = max(0, int(math.floor(z0 / dz + 1e-9)))
    k1 = min(NZ - 1, int(math.ceil(z1 / dz - 1e-9)) - 1)
    if k1 < k0:
        return 0
    return ((1 << (k1 + 1)) - 1) ^ ((1 << k0) - 1)


def column_bits(z0: float, z1: float, dz: float = DZ) -> int:
    """Bits of a solid spanning [z0, z1): voxels whose centre lies inside, at least one voxel
    (thin parts like table tops or shelf boards keep one voxel)."""
    k0 = max(0, int(math.floor(z0 / dz + 0.5 - 1e-9)))
    k1 = min(NZ, int(math.floor(z1 / dz + 0.5 + 1e-9)))
    if k1 <= k0:
        k1 = min(NZ, k0 + 1)
    return ((1 << k1) - 1) ^ ((1 << k0) - 1)


@dataclass
class VoxelWorld:
    spec: GridSpec
    bits: np.ndarray            # (nx, ny) int64 voxel columns
    ceiling: float
    dz: float = DZ

    # ------------------------------------------------------------------ construction
    @classmethod
    def empty(cls, spec: GridSpec, ceiling: float, dz: float = DZ) -> VoxelWorld:
        return cls(spec, np.zeros(spec.shape, dtype=np.int64), float(ceiling), dz)

    @classmethod
    def from_heightfield(cls, height: np.ndarray, spec: GridSpec, ceiling: float, dz: float = DZ) -> VoxelWorld:
        """2.5D -> voxels: solid where z < height (heights quantised up to dz, capped at NZ voxels)."""
        k = np.clip(np.ceil(np.asarray(height, dtype=float) / dz - 1e-6), 0, NZ).astype(np.int64)
        bits = np.where(k >= NZ, (1 << NZ) - 1, (np.left_shift(np.int64(1), k) - 1)).astype(np.int64)
        return cls(spec, bits, float(ceiling), dz)

    def cell_range(self, x0, y0, x1, y1):
        s = self.spec
        i0 = max(0, int(math.floor((x0 - s.origin[0]) / s.resolution + 1e-9)))
        j0 = max(0, int(math.floor((y0 - s.origin[1]) / s.resolution + 1e-9)))
        i1 = min(s.shape[0], int(math.ceil((x1 - s.origin[0]) / s.resolution - 1e-9)))
        j1 = min(s.shape[1], int(math.ceil((y1 - s.origin[1]) / s.resolution - 1e-9)))
        return i0, j0, max(i0, i1), max(j0, j1)

    def add_box(self, x0, y0, x1, y1, z0, z1, *, min_cells: int = 1):
        """Solid axis-aligned box. Footprints thinner than a cell still occupy `min_cells` cells."""
        i0, j0, i1, j1 = self.cell_range(x0, y0, x1, y1)
        i1, j1 = max(i1, min(self.spec.shape[0], i0 + min_cells)), max(j1, min(self.spec.shape[1], j0 + min_cells))
        if i1 <= i0 or j1 <= j0:
            return
        self.bits[i0:i1, j0:j1] |= np.int64(column_bits(z0, z1, self.dz))

    def clear_box(self, x0, y0, x1, y1, z0, z1):
        i0, j0, i1, j1 = self.cell_range(x0, y0, x1, y1)
        if i1 <= i0 or j1 <= j0:
            return
        self.bits[i0:i1, j0:j1] &= ~np.int64(band_mask(z0 - 1e-6, z1 + 1e-6, self.dz))

    def add_mask(self, mask: np.ndarray, z0: float, z1: float):
        self.bits[mask] |= np.int64(column_bits(z0, z1, self.dz))

    # ------------------------------------------------------------------ queries
    def solid(self, pts: np.ndarray, *, out_of_bounds_solid: bool = True) -> np.ndarray:
        """(...,3) world points -> bool solid (voxels, floor z <= 0, ceiling, outside the grid)."""
        pts = np.asarray(pts, dtype=float)
        ij = self.spec.world_to_cell(pts[..., :2])
        inb = self.spec.in_bounds(ij)
        ijc = self.spec.clip(ij)
        col = self.bits[ijc[..., 0], ijc[..., 1]]
        k = z_index(pts[..., 2], self.dz)
        kc = np.clip(k, 0, NZ - 1)
        vox = ((np.right_shift(col, kc) & 1) == 1) & (k >= 0) & (k < NZ)
        out = vox | (pts[..., 2] <= 0.0) | (pts[..., 2] >= self.ceiling)
        return out | ~inb if out_of_bounds_solid else out & inb

    def blocking(self, z0: float, z1: float) -> np.ndarray:
        """(nx, ny) cells with any solid voxel in the band (z0, z1)."""
        return (self.bits & np.int64(band_mask(z0, z1, self.dz))) != 0

    def top_height(self) -> np.ndarray:
        """Top of the highest solid voxel per cell (0 = empty)."""
        b = self.bits.copy()
        top = np.zeros(b.shape, dtype=np.float32)
        for k in range(NZ):
            top = np.where((np.right_shift(b, k) & 1) == 1, (k + 1) * self.dz, top)
        return top.astype(np.float32)

    def projected_height(self, z_cap: float = 2.0) -> np.ndarray:
        """2.5D height for legacy consumers: top of the highest solid voxel below `z_cap`; cells solid all
        the way from below z_cap up to the top voxel under the ceiling (walls) get the ceiling. Overhangs
        above z_cap (door lintels, high wall cabinets) are dropped; lower overhangs become columns
        (conservative for free space, wrong for 'hidden under' visibility - use the voxel queries there)."""
        kc = min(NZ, int(math.floor(z_cap / self.dz + 1e-9)))
        low = self.bits & np.int64((1 << kc) - 1)
        top = np.zeros(self.bits.shape, dtype=np.float32)
        for k in range(kc):
            top = np.where((np.right_shift(low, k) & 1) == 1, (k + 1) * self.dz, top)
        kceil = min(NZ, int(math.floor(self.ceiling / self.dz + 1e-9)))
        full = band_mask(z_cap - self.dz / 2, kceil * self.dz - 1e-6, self.dz)
        wall = (self.bits & np.int64(full)) == np.int64(full)
        top = np.where(wall & (top >= z_cap - self.dz - 1e-6), self.ceiling, top)
        return top.astype(np.float32)

    def coarsen(self, factor: int) -> VoxelWorld:
        """OR-pool by `factor` (conservative: a coarse voxel is solid if any fine voxel is)."""
        nx, ny = self.bits.shape
        px, py = (-nx) % factor, (-ny) % factor
        b = np.pad(self.bits, ((0, px), (0, py)), constant_values=0) if (px or py) else self.bits
        b = b.reshape(b.shape[0] // factor, factor, b.shape[1] // factor, factor)
        out = np.bitwise_or.reduce(np.bitwise_or.reduce(b, axis=3), axis=1)
        return VoxelWorld(self.spec.coarsen(factor), out.astype(np.int64), self.ceiling, self.dz)

    # ------------------------------------------------------------------ ray casting (numpy)
    def raymarch(self, origins: np.ndarray, dirs: np.ndarray, max_range: float, *, step: float | None = None,
                 extra_solid=None) -> tuple[np.ndarray, np.ndarray]:
        """Like dn_core.raycast.raymarch_heightfield on the voxel world. Returns (dist (R,), hit (R,))."""
        dirs = np.asarray(dirs, dtype=float).reshape(-1, 3)
        origins = np.broadcast_to(np.asarray(origins, dtype=float), dirs.shape)
        step = step or 0.5 * min(self.spec.resolution, self.dz)
        ts = np.arange(step, max_range + 1e-9, step)
        pts = origins[:, None, :] + dirs[:, None, :] * ts[None, :, None]
        solid = self.solid(pts)
        if extra_solid is not None:
            solid |= extra_solid(pts)
        hit = solid.any(axis=1)
        first = np.argmax(solid, axis=1)
        return np.where(hit, ts[first], max_range), hit

    def line_of_sight(self, p0, p1, *, end_tolerance: float = 0.15, step: float | None = None) -> np.ndarray:
        """True where the segment p0 -> p1 is free (ignoring the last `end_tolerance` m)."""
        p0 = np.atleast_2d(np.asarray(p0, dtype=float))
        p1 = np.atleast_2d(np.asarray(p1, dtype=float))
        p0, p1 = np.broadcast_arrays(p0, p1)
        seg = p1 - p0
        length = np.linalg.norm(seg, axis=1)
        out = np.ones(len(p0), dtype=bool)
        ok = length > end_tolerance + 1e-6
        if not ok.any():
            return out
        d, hit = self.raymarch(p0[ok], seg[ok] / length[ok, None], float(length[ok].max()), step=step)
        out[ok] = ~(hit & (d < length[ok] - end_tolerance))
        return out


# ---------------------------------------------------------------------- torch helpers (GPU, CUDA-graph safe)
def torch_solid(bits, scene_idx, pts, res: float, shape: tuple[int, int], ceiling, dz: float = DZ,
                oob_solid: bool = True):
    """bits (S, NX, NY) int64; scene_idx broadcastable to pts[..., 0]; pts (..., 3) world; ceiling (S,).
    Returns bool solid (voxel, floor, ceiling, out of the grid unless oob_solid=False). Pure tensor ops."""
    import torch

    ix = torch.floor(pts[..., 0] / res).long()
    iy = torch.floor(pts[..., 1] / res).long()
    inb = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
    col = bits[scene_idx, ix.clamp(0, shape[0] - 1), iy.clamp(0, shape[1] - 1)]
    z = pts[..., 2]
    k = torch.floor(z / dz + 1e-6).long()
    vox = ((torch.bitwise_right_shift(col, k.clamp(0, NZ - 1)) & 1) == 1) & (k >= 0) & (k < NZ)
    if not oob_solid:
        return (vox & inb) | (z <= 0.0) | (z >= ceiling[scene_idx])
    return vox | (z <= 0.0) | (z >= ceiling[scene_idx]) | ~inb


def torch_band_mask(z0, z1, dz: float = DZ):
    """Per-element int64 masks of voxels overlapping (z0, z1) (tensors)."""
    import torch

    k0 = torch.floor(z0 / dz + 1e-6).long().clamp(0, NZ)
    k1 = (torch.ceil(z1 / dz - 1e-6).long()).clamp(0, NZ)       # exclusive
    one = torch.ones_like(k0)
    hi = torch.bitwise_left_shift(one, k1) - 1
    lo = torch.bitwise_left_shift(one, k0) - 1
    return torch.where(k1 > k0, hi ^ lo, torch.zeros_like(k0))
