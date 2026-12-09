"""Regular 2D grid geometry shared by scenes, maps and planners.

Index convention: arrays are indexed [ix, iy] (x first), cell (ix, iy) covers
[origin_x + ix*res, origin_x + (ix+1)*res) x [origin_y + iy*res, ...).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    origin: tuple[float, float]
    resolution: float
    shape: tuple[int, int]          # (nx, ny)

    @classmethod
    def from_bounds(cls, x_min: float, y_min: float, x_max: float, y_max: float, resolution: float) -> GridSpec:
        nx = int(np.ceil((x_max - x_min) / resolution - 1e-9))
        ny = int(np.ceil((y_max - y_min) / resolution - 1e-9))
        return cls((float(x_min), float(y_min)), float(resolution), (nx, ny))

    @property
    def extent(self) -> tuple[float, float, float, float]:
        x0, y0 = self.origin
        return x0, y0, x0 + self.shape[0] * self.resolution, y0 + self.shape[1] * self.resolution

    def world_to_cell(self, xy) -> np.ndarray:
        """(...,2) world -> (...,2) int cell indices (may be out of bounds)."""
        xy = np.asarray(xy, dtype=float)
        out = np.floor((xy[..., :2] - np.asarray(self.origin)) / self.resolution)
        return out.astype(np.int64)

    def cell_to_world(self, ij) -> np.ndarray:
        """(...,2) cell indices -> (...,2) world cell centres."""
        ij = np.asarray(ij, dtype=float)
        return np.asarray(self.origin) + (ij + 0.5) * self.resolution

    def in_bounds(self, ij) -> np.ndarray:
        ij = np.asarray(ij)
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])

    def clip(self, ij) -> np.ndarray:
        ij = np.asarray(ij)
        return np.stack([np.clip(ij[..., 0], 0, self.shape[0] - 1), np.clip(ij[..., 1], 0, self.shape[1] - 1)], axis=-1)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.origin[0] + (np.arange(self.shape[0]) + 0.5) * self.resolution
        ys = self.origin[1] + (np.arange(self.shape[1]) + 0.5) * self.resolution
        return np.meshgrid(xs, ys, indexing="ij")

    def coarsen(self, factor: int) -> GridSpec:
        return GridSpec(self.origin, self.resolution * factor,
                        (int(np.ceil(self.shape[0] / factor)), int(np.ceil(self.shape[1] / factor))))


def max_pool(arr: np.ndarray, factor: int, fill: float = 0) -> np.ndarray:
    """Coarsen a 2D array by `factor` taking the max of each block (pads with `fill`)."""
    nx, ny = arr.shape
    px, py = (-nx) % factor, (-ny) % factor
    if px or py:
        arr = np.pad(arr, ((0, px), (0, py)), constant_values=fill)
    nx2, ny2 = arr.shape[0] // factor, arr.shape[1] // factor
    return arr.reshape(nx2, factor, ny2, factor).max(axis=(1, 3))


def disk_kernel(radius_cells: float) -> np.ndarray:
    r = int(np.ceil(radius_cells))
    ii, jj = np.mgrid[-r:r + 1, -r:r + 1]
    return (ii * ii + jj * jj) <= radius_cells * radius_cells + 1e-9
