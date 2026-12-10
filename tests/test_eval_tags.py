"""eval_local_nav helpers: VFH variants and per-episode door / passage-width tags."""
from types import SimpleNamespace

import numpy as np
import torch

from dn_learning.eval_local_nav import episode_tags, subset_report, vfh_variant


def test_vfh_variant_parses_clearance_and_widen():
    a = vfh_variant("0.7")
    assert a.name == "vfh_c0.7_w1" and a.vfh.clearance == 0.7 and a.vfh.widen == 1
    b = vfh_variant("0.6:0")
    assert b.name == "vfh_c0.6_w0" and b.vfh.widen == 0


def _fake_env():
    """Two rooms (x < 2 m / x > 2.1 m) split by a wall at x = 2.0-2.1 m with a 0.8 m door; 0.1 m cells."""
    res, nx, ny = 0.1, 50, 30
    blocked = np.zeros((nx, ny), dtype=bool)
    blocked[20, :] = True
    blocked[20, 10:18] = False                 # door: y in [1.0, 1.8) = 0.8 m
    ij = np.argwhere(blocked)
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    d = np.min(np.hypot(xx[..., None] - ij[:, 0], yy[..., None] - ij[:, 1]), axis=-1) * res
    d[0, :] = d[-1, :] = d[:, 0] = d[:, -1] = 0.0  # outer walls count as obstacles only at the border cells
    scene = SimpleNamespace(room_at=lambda xy: -1 if abs(xy[0] - 2.05) < 0.06 else int(xy[0] > 2.05))
    return SimpleNamespace(clear2d=torch.tensor(d[None]), res=res, grid_shape=(nx, ny), scenes=[scene],
                           cfg=SimpleNamespace(envelope=SimpleNamespace(robot_radius=0.24)))


def test_episode_tags_door_and_width():
    env = _fake_env()
    plan = {"n": 2, "scene": np.array([0, 0]),
            "start": np.array([[1.0, 1.4, 1.0], [0.6, 1.5, 1.0]]),
            "goal": np.array([[3.0, 1.4, 1.0], [1.4, 1.5, 1.0]])}
    t = episode_tags(env, plan)
    assert t["door"].tolist() == [True, False]
    assert 0.6 <= t["width_m"][0] < 1.0 and t["narrow"][0]       # limited by the 0.8 m door (grid-quantised)
    assert t["width_m"][1] >= 1.0 and not t["narrow"][1]           # same room, open floor
    raw = {"a": {k: np.array([1.0, 0.0]) for k in ("success", "collision", "timeout")},
           "b": {k: np.array([0.0, 0.0]) for k in ("success", "collision", "timeout")}}
    rep = subset_report(raw, t)
    assert rep["door"]["episodes"] == 1 and rep["door"]["actors"]["a"]["success"][0] == 1.0
    assert "a - b" in rep["narrow"]["paired"]
