import math

import numpy as np
import pytest

from dn_core.config import apply_overrides, config_hash, from_dict, load_config, save_config, to_dict
from dn_core.geometry import (
    angle_diff,
    body_yaw_to_world,
    euler_to_quat,
    gravity_in_body,
    quat_to_euler,
    quat_to_rotmat,
    world_to_body_yaw,
    wrap_to_pi,
)
from dn_core.grid import GridSpec, disk_kernel, max_pool
from dn_core.stats import bootstrap_ci, paired_difference_ci
from dn_sim.tasks.search_abstract import SearchEnvConfig


def test_wrap_and_diff():
    assert math.isclose(float(wrap_to_pi(3 * math.pi)), -math.pi)
    assert math.isclose(float(angle_diff(0.1, 2 * math.pi - 0.1)), 0.2, abs_tol=1e-12)


@pytest.mark.parametrize("rpy", [(0, 0, 0), (0.3, -0.2, 1.0), (-0.5, 0.4, -2.5)])
def test_euler_quat_roundtrip(rpy):
    q = euler_to_quat(*rpy)
    assert np.allclose(quat_to_euler(q), rpy, atol=1e-9)
    R = quat_to_rotmat(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_heading_frame_roundtrip():
    v = np.array([1.0, 2.0, 0.5])
    assert np.allclose(body_yaw_to_world(world_to_body_yaw(v, 0.7), 0.7), v)
    assert np.allclose(world_to_body_yaw(np.array([0.0, 1.0, 0.0]), math.pi / 2), [1, 0, 0], atol=1e-12)


def test_gravity_in_body_level():
    assert np.allclose(gravity_in_body(euler_to_quat(0, 0, 1.2)), [0, 0, -1])


def test_grid_roundtrip():
    spec = GridSpec.from_bounds(-1, -2, 3, 4, 0.25)
    assert spec.shape == (16, 24)
    ij = spec.world_to_cell(np.array([[0.1, 0.1], [-0.99, -1.99]]))
    assert np.allclose(spec.cell_to_world(ij), [[0.125, 0.125], [-0.875, -1.875]])
    assert max_pool(np.arange(9.0).reshape(3, 3), 2).shape == (2, 2)
    assert disk_kernel(1.0).sum() == 5


def test_config_overrides_and_roundtrip(tmp_path):
    cfg = load_config(SearchEnvConfig, None, ["speed=2.5", "scene.num_objects=[2, 2]", "reward.found=3"])
    assert cfg.speed == 2.5 and cfg.scene.num_objects == (2, 2) and cfg.reward.found == 3.0
    save_config(cfg, tmp_path / "c.yaml")
    again = load_config(SearchEnvConfig, tmp_path / "c.yaml")
    assert to_dict(again) == to_dict(cfg)
    assert config_hash(again) == config_hash(cfg)
    with pytest.raises(KeyError):
        from_dict(SearchEnvConfig, {"not_a_key": 1})
    with pytest.raises(ValueError):
        apply_overrides({}, ["missing_equals"])


def test_config_include(tmp_path):
    (tmp_path / "base.yaml").write_text("speed: 1.0\nreward: {found: 7}\n")
    (tmp_path / "run.yaml").write_text("_include: base.yaml\nspeed: 2.0\n")
    cfg = load_config(SearchEnvConfig, tmp_path / "run.yaml")
    assert cfg.speed == 2.0 and cfg.reward.found == 7.0


def test_bootstrap():
    m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert lo <= m <= hi and m == 3
    assert bootstrap_ci([None, float("nan")]) == (None, None, None)
    d, lo, hi = paired_difference_ci([2, 3, 4], [1, 2, 3])
    assert d == 1 and lo == hi == 1


def test_config_coercion_edge_cases():
    from dn_core.config import ConfigTypeError
    from dn_learning.train_local_nav import TrainLocalNavConfig
    cfg = load_config(TrainLocalNavConfig, None, ["ppo.lr=1e-3", "env.num_envs=8.0", "stages.0.iterations=3"])
    assert cfg.ppo.lr == 1e-3 and isinstance(cfg.ppo.lr, float)
    assert cfg.env.num_envs == 8 and isinstance(cfg.env.num_envs, int)
    assert cfg.stages[0].iterations == 3
    with pytest.raises(ConfigTypeError):
        load_config(TrainLocalNavConfig, None, ["env.num_envs=3.5"])
    with pytest.raises(ConfigTypeError):
        load_config(TrainLocalNavConfig, None, ["env.subgoal_dist=[1.0]"])
