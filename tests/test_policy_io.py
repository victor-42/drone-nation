"""The deployable local-nav I/O must reproduce the training env's observation exactly."""
import math

import numpy as np
import pytest
import torch

from dn_core.interfaces import RangeMap, StateEstimate
from dn_core.policy.local_nav_io import BaselineRuntime, LocalNavObsBuilder, gravity_body
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from dn_sim.vehicle.torch_math import quat_rotate_inv
from tests.conftest import small_scene_config


def _state(env, i=0) -> StateEstimate:
    v = env.vehicle
    return StateEstimate(stamp=float(env.t[i]), position=v.pos[i].numpy().astype(float),
                         velocity=v.vel[i].numpy().astype(float), orientation=v.quat[i].numpy().astype(float),
                         angular_velocity=v.omega[i].numpy().astype(float))


def _rm(env, i=0) -> RangeMap:
    spec = env.schema.range_map
    r = env.range_hist[i, 0].numpy() * spec.max_range
    return RangeMap(0.0, r, r < spec.max_range - 1e-6, np.array(spec.az_edges()), np.array(spec.el_edges()),
                    spec.max_range)


def test_gravity_body_matches_torch():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    ref = quat_rotate_inv(torch.tensor(q, dtype=torch.float64),
                          torch.tensor([[0.0, 0.0, -1.0]] * 5, dtype=torch.float64)).numpy()
    for k in range(5):
        assert np.allclose(gravity_body(q[k]), ref[k], atol=1e-9)


def test_builder_reproduces_env_observation():
    cfg = LocalNavConfig(num_envs=1, n_scenes=1, scene=small_scene_config(), vehicle_model="px4_like")
    env = LocalNavEnv(cfg)
    obs = env.reset_all()["policy"][0].numpy()
    b = LocalNavObsBuilder(env.schema)
    b.push_range(_rm(env))
    goal = env.goal[0].numpy()
    assert np.allclose(b.build(_state(env), goal), obs, atol=1e-5)
    rng = np.random.default_rng(1)
    for _ in range(25):
        a = rng.uniform(-1, 1, size=3).astype(np.float32)
        v_cmd = b.action_to_velocity(a, _state(env).yaw)
        obs_t, _, done, _ = env.step(torch.tensor(a)[None])
        if bool(done[0]):
            break
        b.push_range(_rm(env))
        built = b.build(_state(env), env.goal[0].numpy())
        assert np.allclose(built, obs_t["policy"][0].numpy(), atol=1e-5), \
            np.abs(built - obs_t["policy"][0].numpy()).max()
        assert v_cmd.shape == (3,) and np.linalg.norm(v_cmd[:2]) <= env.schema.v_max_xy + 1e-6


def test_action_to_velocity_rotates_heading_frame():
    b = LocalNavObsBuilder()
    v = b.action_to_velocity(np.array([0.5, 0.0, 0.0]), math.pi / 2)
    assert np.allclose(v, [0.0, 0.5 * b.schema.v_max_xy, 0.0], atol=1e-9)
    assert np.allclose(b.prev_action, [0.5, 0, 0])


def test_baseline_runtime_heads_to_goal_in_free_space():
    b = LocalNavObsBuilder()
    spec = b.schema.range_map
    free = RangeMap(0.0, np.full((spec.n_el, spec.n_az), spec.max_range), np.zeros((spec.n_el, spec.n_az), bool),
                    np.array(spec.az_edges()), np.array(spec.el_edges()), spec.max_range)
    b.push_range(free)
    st = StateEstimate(0.0, np.array([0, 0, 1.3]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
    a = BaselineRuntime("vfh").act(b.build(st, np.array([4.0, 0.0, 1.3])))
    assert a[0] > 0.3 and abs(a[1]) < 0.2


def test_onnx_runtime_refuses_schema_mismatch(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from dn_core.policy.local_nav_io import OnnxPolicyRuntime
    from dn_core.schemas import LocalNavSchema
    from dn_learning.export import export_onnx
    from dn_learning.models import LocalNavActorCritic
    sch = LocalNavSchema()
    pol = LocalNavActorCritic(sch, sch.obs_dim + 23)
    path = export_onnx(pol, tmp_path / "p.onnx")
    rt = OnnxPolicyRuntime(path, sch)
    a = rt.act(np.zeros(sch.obs_dim, dtype=np.float32))
    assert a.shape == (3,)
    with pytest.raises(ValueError):
        OnnxPolicyRuntime(path, LocalNavSchema(history=2))
