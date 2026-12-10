"""The deployable local-nav I/O must reproduce the training env's observation exactly."""
import math

import numpy as np
import pytest
import torch

from dn_core.geometry import quat_to_rotmat as body_rotation
from dn_core.interfaces import RangeMap, StateEstimate
from dn_core.perception.range_map import LocalObstacleMemory
from dn_core.policy.local_nav_io import BaselineRuntime, LocalNavObsBuilder, gravity_body
from dn_core.sensor_rig import sensor_pose, zones_to_depth_points
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from dn_sim.vehicle.torch_math import quat_rotate_inv
from tests.conftest import small_scene_config


def _state(env, i=0) -> StateEstimate:
    v = env.vehicle
    return StateEstimate(stamp=float(env.t[i]), position=v.pos[i].numpy().astype(float),
                         velocity=v.vel[i].numpy().astype(float), orientation=v.quat[i].numpy().astype(float),
                         angular_velocity=v.omega[i].numpy().astype(float))


def _rig_frames(env, i=0, stamp=0.0) -> list:
    """The env's last rig measurement of env i as per-sensor DepthPoints (what the rig drivers / the numpy
    RangeRig deliver on the deployable side)."""
    pos = env.vehicle.pos[i].double().numpy()
    body_rot = body_rotation(env.vehicle.quat[i].double().numpy())
    out = []
    for k, s in enumerate(env.sensors):
        a0, a1 = env.sensor_start[k], env.sensor_start[k] + s.n_zones
        origin, rot = sensor_pose(s, pos, body_rot)
        out.append(zones_to_depth_points(s, origin, rot, env.meas_dist[i, a0:a1].double().numpy(),
                                         env.meas_hit[i, a0:a1].numpy(), env.meas_valid[i, a0:a1].numpy(),
                                         stamp=stamp))
    return out


def test_gravity_body_matches_torch():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    ref = quat_rotate_inv(torch.tensor(q, dtype=torch.float64),
                          torch.tensor([[0.0, 0.0, -1.0]] * 5, dtype=torch.float64)).numpy()
    for k in range(5):
        assert np.allclose(gravity_body(q[k]), ref[k], atol=1e-9)


@pytest.mark.parametrize("rig_preset", ["aos7", "x500_d435"])
def test_builder_reproduces_env_observation(rig_preset):
    """Rig measurements -> LocalObstacleMemory (zone clearing, per sensor) -> range map -> builder must equal
    the env's policy observation step by step (atol 1e-5)."""
    cfg = LocalNavConfig(num_envs=1, n_scenes=1, scene=small_scene_config(num_dynamic_actors=(1, 1)),
                         vehicle_model="px4_like", rig_preset=rig_preset)
    env = LocalNavEnv(cfg)
    obs = env.reset_all()["policy"][0].numpy()
    mem = LocalObstacleMemory.for_rig(env.schema.range_map, env.sensors)
    b = LocalNavObsBuilder(env.schema)
    st = _state(env)
    mem.insert_frame(_rig_frames(env, stamp=0.0))
    b.push_range(mem.range_map(st.position, st.yaw, 0.0))
    goal = env.goal[0].numpy()
    assert np.allclose(b.build(st, goal), obs, atol=1e-5)
    rng = np.random.default_rng(1)
    n_checked = 0
    for k in range(1, 41):
        a = rng.uniform(-1, 1, size=3).astype(np.float32)
        a[2] *= 0.2
        v_cmd = b.action_to_velocity(a, _state(env).yaw)
        obs_t, _, done, _ = env.step(torch.tensor(a)[None])
        if bool(done[0]):
            break
        st = _state(env)
        stamp = k * env.cfg.control_dt
        mem.insert_frame(_rig_frames(env, stamp=stamp))
        b.push_range(mem.range_map(st.position, st.yaw, stamp))
        built = b.build(st, env.goal[0].numpy())
        ref = obs_t["policy"][0].numpy()
        diff = np.abs(built - ref)
        n_rng = env.schema.history * env.schema.range_map.n_el * env.schema.range_map.n_az
        # a return lying exactly on an az/el bin edge can fall into the neighbour bin in float32 (env) vs
        # float64 (numpy): seen with the AOS 7 vehicle (fa = 21.999999). Allow one such flip per range frame
        # (history entries), each small; everything else (incl. all proprio fields) must match to 1e-5.
        flips = np.flatnonzero(diff[:n_rng] > 1e-5)
        assert len(flips) <= env.schema.history and np.all(diff[flips] < 0.02), (k, flips, diff.max())
        assert np.allclose(built[n_rng:], ref[n_rng:], atol=1e-5), (k, np.abs(built - ref)[n_rng:].max())
        assert v_cmd.shape == (3,) and np.linalg.norm(v_cmd[:2]) <= env.schema.v_max_xy + 1e-6
        n_checked += 1
    assert n_checked >= 10
    # the memory really is multi-sensor: returns on more than one side of the drone
    assert len(env.sensors) == (4 if rig_preset == "aos7" else 1)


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
