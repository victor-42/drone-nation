"""Pure functions of tools/gcs_goto_test.py (Task D go-to test metrics)."""
import numpy as np

from tools.gcs_goto_test import (
    gui_gotos,
    judge,
    local_to_scene,
    max_stuck_time,
    segment_min_clearance,
    target_metrics,
)


class _Spec:
    """1 cm-free 10 x 10 m grid at 0.1 m (cell centres at (i + 0.5) * 0.1)."""
    resolution = 0.1
    shape = (100, 100)

    def world_to_cell(self, xy):
        return np.floor(np.asarray(xy, float) / self.resolution).astype(int)

    def in_bounds(self, ij):
        ij = np.atleast_2d(ij)
        return (ij[:, 0] >= 0) & (ij[:, 0] < 100) & (ij[:, 1] >= 0) & (ij[:, 1] < 100)

    def clip(self, ij):
        return np.clip(np.atleast_2d(ij), 0, 99)


def _dist_wall_at_x5():
    """Centre distance to a wall at x = 5 m (cells with x index 50)."""
    x = (np.arange(100) + 0.5) * 0.1
    d = np.abs(x - 5.05)
    return np.repeat(d[:, None], 100, axis=1)


def _gt(points, dt=0.05, v=None):
    return [{"t": 100.0 + k * dt, "p": [p[0], p[1], 1.3], **({"v": v[k]} if v is not None else {})}
            for k, p in enumerate(points)]


def test_max_stuck_time():
    t = np.arange(0, 10, 0.1)
    sp = np.full_like(t, 0.5)
    sp[(t >= 2.0) & (t < 4.0)] = 0.05            # 1.9 s stretch (samples 2.0 .. 3.9)
    sp[(t >= 6.0) & (t <= 9.95)] = 0.0           # until the end
    assert abs(max_stuck_time(t, sp) - 3.9) < 1e-6
    assert max_stuck_time(t, np.ones_like(t)) == 0.0


def test_segment_min_clearance_blocked_and_free():
    spec, d = _Spec(), _dist_wall_at_x5()
    assert segment_min_clearance(d, spec, (1.0, 1.0), (9.0, 1.0)) < 0       # crosses the wall
    c = segment_min_clearance(d, spec, (1.0, 1.0), (1.0, 8.0))               # parallel, 4 m away
    assert 3.4 < c < 3.8


def test_target_metrics_straight_flight():
    # 4 m straight at 1 m/s along y, then hover; arrival at t = 4 s
    n = 101
    pts = [(1.0, 4.0 * k / (n - 1)) for k in range(n)] + [(1.0, 4.0)] * 40
    v = [[0.0, 1.0, 0.0]] * n + [[0.0, 0.0, 0.0]] * 40
    gt = _gt(pts, dt=0.04, v=v)
    spec, d = _Spec(), _dist_wall_at_x5()
    m = target_metrics(gt, target=(1.0, 4.1), t_sent=100.0, t_arrived=104.0, t_end=105.5, dist_map=d, spec=spec,
                       avoidance="vfh", est_at_arrival=(1.0, 3.8))
    assert m["arrived"] and m["pass"]
    assert abs(m["time_s"] - 4.0) < 1e-6
    assert abs(m["path_m"] - 4.0) < 0.01 and abs(m["straight_m"] - 4.1) < 0.01
    assert abs(m["avg_speed_mps"] - 1.0) < 0.01
    assert m["max_stuck_s"] == 0.0
    assert abs(m["gt_error_at_arrival_m"] - 0.1) < 0.01 and abs(m["est_error_at_arrival_m"] - 0.3) < 0.01
    assert 3.4 < m["min_clearance_m"] < 3.8


def test_judge_criteria():
    ok = {"arrived": True, "time_s": 10.0, "path_m": 4.0, "max_stuck_s": 1.0, "min_clearance_m": 0.1}
    assert judge(ok, "vfh")["pass"]
    assert not judge({**ok, "time_s": 13.1}, "vfh")["pass"]                  # > 4 / 0.5 + 5
    assert not judge({**ok, "max_stuck_s": 5.5}, "vfh")["pass"]
    r = judge({**ok, "max_stuck_s": 3.5}, "vfh")
    assert r["pass"] and r["stuck_episode_gt_3s"]
    assert not judge({**ok, "min_clearance_m": -0.05}, "vfh")["pass"]
    assert judge({**ok, "min_clearance_m": -0.05}, "none")["pass"]         # no avoidance: reported only
    assert not judge({**ok, "arrived": False}, "none")["pass"]


def test_not_arrived_uses_end_time():
    gt = _gt([(1.0, 0.0)] * 200, dt=0.05, v=[[0.0, 0.0, 0.0]] * 200)
    m = target_metrics(gt, target=(1.0, 3.0), t_sent=100.0, t_arrived=None, t_end=109.0, avoidance="vfh")
    assert not m["arrived"] and not m["pass"]
    assert m["max_stuck_s"] > 8.5 and "not arrived" in m["fail_reasons"]


def test_gui_gotos_from_status():
    st = [{"t": 1.0, "behaviour": "hold", "goal": None, "hold_point": [0, 0, 1.3]},
          {"t": 2.0, "behaviour": "goto", "goal": [3.0, 1.0, 1.3]},
          {"t": 5.0, "behaviour": "goto", "goal": [3.0, 1.0, 1.3]},
          {"t": 6.0, "behaviour": "hold", "goal": None, "hold_point": [3.0, 1.0, 1.3], "position": [2.8, 1.0, 1.3]},
          {"t": 9.0, "behaviour": "goto", "goal": [0.0, 4.0, 1.3]},
          {"t": 10.0, "behaviour": "goto", "goal": [1.0, 4.0, 1.3]},           # re-click elsewhere
          {"t": 30.0, "behaviour": "hold", "goal": None, "hold_point": [0.5, 3.0, 1.3]}]   # gave up
    g = gui_gotos(st)
    assert [x["outcome"] for x in g] == ["arrived", "replaced", "gave_up"]
    assert g[0]["t_ack"] == 2.0 and g[0]["t_reached"] == 6.0 and g[0]["position_at_reached"] == [2.8, 1.0, 1.3]


def test_local_to_scene():
    assert local_to_scene([1.0, 2.0, 1.3], [4.225, 2.325], [0.5, -0.2]) == [4.725, 4.525]
