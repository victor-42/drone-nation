"""Grid distance fields, inflation and shortest paths (scipy, no Python loops in the hot path)."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from dn_core.grid import GridSpec

_SQ2 = math.sqrt(2.0)
_NEIGHBOURS = [(1, 0, 1.0), (0, 1, 1.0), (1, 1, _SQ2), (1, -1, _SQ2)]


def clearance_map(occupied: np.ndarray, resolution: float) -> np.ndarray:
    """Euclidean distance (m) from every cell centre to the nearest occupied cell centre."""
    if not occupied.any():
        return np.full(occupied.shape, np.inf)
    return ndimage.distance_transform_edt(~occupied) * resolution


def inflate(occupied: np.ndarray, radius: float, resolution: float) -> np.ndarray:
    """Cells whose centre is closer than `radius` to an occupied cell (plus the occupied cells)."""
    return clearance_map(occupied, resolution) < radius


def grid_graph(free: np.ndarray, resolution: float, *, weights: np.ndarray | None = None) -> csr_matrix:
    """8-connected graph over free cells. Diagonal moves need both side cells free (no corner cutting).

    weights: optional per-cell multiplicative cost (>= 1), averaged over the two cells of an edge.
    """
    nx, ny = free.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    for dx, dy, base in _NEIGHBOURS:
        xs0, xs1 = max(0, -dx), nx - max(0, dx)
        ys0, ys1 = max(0, -dy), ny - max(0, dy)
        a = (slice(xs0, xs1), slice(ys0, ys1))
        b = (slice(xs0 + dx, xs1 + dx), slice(ys0 + dy, ys1 + dy))
        ok = free[a] & free[b]
        if dx != 0 and dy != 0:
            ok &= free[xs0 + dx:xs1 + dx, ys0:ys1] & free[xs0:xs1, ys0 + dy:ys1 + dy]
        w = np.full(ok.shape, base * resolution)
        if weights is not None:
            w = w * 0.5 * (weights[a] + weights[b])
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
        vals.append(w[ok])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(vals)
    n = nx * ny
    return csr_matrix((np.concatenate([v, v]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n))


class DistanceField:
    """Single-source shortest path distances over a free-space grid, with path extraction."""

    def __init__(self, free: np.ndarray, spec: GridSpec, source_ij, *, weights: np.ndarray | None = None,
                 graph: csr_matrix | None = None):
        self.free = free
        self.spec = spec
        self.source_ij = tuple(int(v) for v in source_ij)
        self.graph = graph if graph is not None else grid_graph(free, spec.resolution, weights=weights)
        src = self.source_ij[0] * spec.shape[1] + self.source_ij[1]
        if not free[self.source_ij]:
            self.dist = np.full(free.shape, np.inf)
            self.pred = np.full(free.size, -9999, dtype=np.int64)
            return
        d, p = dijkstra(self.graph, directed=False, indices=src, return_predecessors=True)
        self.dist = d.reshape(free.shape)
        self.pred = p

    def distance_at(self, ij) -> np.ndarray:
        ij = np.asarray(ij)
        out = np.full(ij.shape[:-1], np.inf)
        inb = self.spec.in_bounds(ij)
        c = self.spec.clip(ij)
        out[inb] = self.dist[c[inb][:, 0], c[inb][:, 1]]
        return out

    def path_to(self, target_ij) -> np.ndarray | None:
        """Cell path source -> target as (K,2) int array, or None if unreachable."""
        tx, ty = int(target_ij[0]), int(target_ij[1])
        if not np.isfinite(self.dist[tx, ty]):
            return None
        ny = self.spec.shape[1]
        node = tx * ny + ty
        src = self.source_ij[0] * ny + self.source_ij[1]
        out = [node]
        while node != src:
            node = int(self.pred[node])
            if node < 0:
                return None
            out.append(node)
        out.reverse()
        arr = np.array(out, dtype=np.int64)
        return np.stack([arr // ny, arr % ny], axis=1)


def nearest_free_cell(free: np.ndarray, ij, max_radius_cells: int = 20) -> tuple[int, int] | None:
    """Closest free cell to ij (by Euclidean cell distance) within a window, or None."""
    i, j = int(ij[0]), int(ij[1])
    nx, ny = free.shape
    if 0 <= i < nx and 0 <= j < ny and free[i, j]:
        return i, j
    i0, i1 = max(0, i - max_radius_cells), min(nx, i + max_radius_cells + 1)
    j0, j1 = max(0, j - max_radius_cells), min(ny, j + max_radius_cells + 1)
    if i0 >= i1 or j0 >= j1:
        return None
    win = free[i0:i1, j0:j1]
    if not win.any():
        return None
    ii, jj = np.nonzero(win)
    d2 = (ii + i0 - i) ** 2 + (jj + j0 - j) ** 2
    k = int(np.argmin(d2))
    if d2[k] > max_radius_cells ** 2:
        return None
    return int(ii[k] + i0), int(jj[k] + j0)


def segment_free(free: np.ndarray, spec: GridSpec, a_xy, b_xy) -> bool:
    """True if the straight segment a->b only crosses free cells (sampled at res/2)."""
    a = np.asarray(a_xy, dtype=float)[:2]
    b = np.asarray(b_xy, dtype=float)[:2]
    length = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(length / (0.5 * spec.resolution))) + 1)
    pts = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n)[:, None]
    ij = spec.world_to_cell(pts)
    if not spec.in_bounds(ij).all():
        return False
    return bool(free[ij[:, 0], ij[:, 1]].all())


def shortcut_path(free: np.ndarray, spec: GridSpec, path_xy: np.ndarray) -> np.ndarray:
    """Greedy line-of-sight shortcutting of a polyline (keeps first and last point)."""
    if len(path_xy) <= 2:
        return path_xy
    out = [path_xy[0]]
    i = 0
    while i < len(path_xy) - 1:
        j = len(path_xy) - 1
        while j > i + 1 and not segment_free(free, spec, path_xy[i], path_xy[j]):
            j -= 1
        out.append(path_xy[j])
        i = j
    return np.asarray(out)


def path_length(path_xy: np.ndarray) -> float:
    if path_xy is None or len(path_xy) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path_xy, axis=0), axis=1).sum())
