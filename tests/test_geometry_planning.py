import math

import numpy as np

from dn_core.grid import GridSpec
from dn_core.planning.distance import (
    DistanceField,
    inflate,
    nearest_free_cell,
    path_length,
    segment_free,
    shortcut_path,
)
from dn_core.raycast import cells_along_rays_2d, line_of_sight, raycast_2d, raymarch_heightfield


def _room():
    spec = GridSpec.from_bounds(0, 0, 5, 5, 0.05)
    h = np.zeros(spec.shape, dtype=np.float32)
    h[60:62, :] = 2.5           # wall at x = 3.0 .. 3.1
    h[20:30, 20:30] = 0.8       # low box at x,y 1.0..1.5
    return spec, h


def test_raymarch_hits_wall_at_right_distance():
    spec, h = _room()
    d, hit = raymarch_heightfield(h, spec, np.array([1.0, 3.0, 1.3]), np.array([[1.0, 0, 0]]), 6.0, ceiling=2.5)
    assert hit[0] and abs(d[0] - 2.0) <= 0.03


def test_raymarch_floor_ceiling_and_low_box():
    spec, h = _room()
    o = np.array([1.25, 1.25, 1.3])
    d, hit = raymarch_heightfield(h, spec, o, np.array([[0, 0, -1.0], [0, 0, 1.0]]), 3.0, ceiling=2.5)
    assert abs(d[0] - 0.5) < 0.03 and abs(d[1] - 1.2) < 0.03     # box top at 0.8, ceiling at 2.5
    # horizontal ray over the low box does not hit it
    d, hit = raymarch_heightfield(h, spec, np.array([0.5, 1.25, 1.3]), np.array([[1.0, 0, 0]]), 2.0)
    assert not hit[0]


def test_line_of_sight_blocked_by_wall_but_not_by_own_support():
    spec, h = _room()
    assert not line_of_sight(h, spec, [1.0, 3.0, 1.3], [4.0, 3.0, 1.3])[0]
    assert line_of_sight(h, spec, [1.0, 3.0, 1.3], [2.5, 3.0, 0.2])[0]
    # object resting on the low box is visible from above
    assert line_of_sight(h, spec, [1.25, 2.5, 1.3], [1.25, 1.25, 0.9])[0]


def test_raycast_2d_and_cells():
    spec, h = _room()
    occ = h > 1.0
    d, hit = raycast_2d(occ, spec, np.array([1.0, 2.0]), np.array([0.0, math.pi]), 5.0)
    assert hit[0] and abs(d[0] - 2.0) < 0.03
    assert hit[1] and abs(d[1] - 1.0) < 0.03        # out of bounds counts as solid
    ij, _ = cells_along_rays_2d(spec, np.array([1.0, 2.0]), np.array([0.0]), np.array([1.0]))
    assert len(ij) == 20 and (ij[:, 1] == 40).all()


def test_distance_field_path_and_no_corner_cutting():
    spec = GridSpec.from_bounds(0, 0, 1, 1, 0.1)
    free = np.ones(spec.shape, dtype=bool)
    free[5, :8] = False                       # wall with a gap at the top
    f = DistanceField(free, spec, (2, 2))
    path = f.path_to((8, 2))
    assert path is not None and path[0].tolist() == [2, 2] and path[-1].tolist() == [8, 2]
    assert all(free[tuple(c)] for c in path)
    assert f.dist[8, 2] > 0.6                 # had to go around
    # diagonal squeeze between two blocked cells is not allowed
    free2 = np.ones((3, 3), dtype=bool)
    free2[1, 0] = free2[0, 1] = False
    g = DistanceField(free2, GridSpec((0, 0), 1.0, (3, 3)), (0, 0))
    assert not np.isfinite(g.dist[1, 1])


def test_inflate_nearest_segment_shortcut():
    spec = GridSpec.from_bounds(0, 0, 2, 2, 0.1)
    occ = np.zeros(spec.shape, dtype=bool)
    occ[10, 10] = True
    inf = inflate(occ, 0.25, 0.1)
    assert inf[10, 12] and not inf[10, 13]
    free = ~inf
    assert nearest_free_cell(free, (10, 10), 5) is not None
    assert not segment_free(free, spec, [0.2, 1.05], [1.9, 1.05])
    assert segment_free(free, spec, [0.2, 0.2], [1.9, 0.2])
    pts = np.array([[0.15, 0.15], [0.55, 0.15], [0.95, 0.15], [1.35, 0.15]])
    sc = shortcut_path(free, spec, pts)
    assert len(sc) == 2 and math.isclose(path_length(sc), 1.2)
