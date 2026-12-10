"""sim-v2 (ADR 0013): voxel world, flat generator, voxel local-nav env, sensor realism, VIO drift."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dn_core.grid import GridSpec
from dn_core.raycast import raymarch_heightfield
from dn_core.schemas import LocalNavSchema
from dn_core.voxel_world import NZ, VoxelWorld, band_mask, torch_band_mask, torch_solid
from dn_sim.scenes.flat_v2 import FlatConfig, FlatSceneGenerator, flat_summary
from dn_sim.sensors.realism import SensorRealismConfig, VioDriftConfig
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv


def _quantised_heightfield(seed=0):
    rng = np.random.default_rng(seed)
    spec = GridSpec((0.0, 0.0), 0.05, (60, 50))
    h = np.zeros(spec.shape, np.float32)
    for _ in range(8):
        i, j = rng.integers(0, 50), rng.integers(0, 40)
        h[i:i + 8, j:j + 6] = np.round(rng.uniform(0.2, 2.0) / 0.05) * 0.05
    h[:2], h[-2:], h[:, :2], h[:, -2:] = 2.6, 2.6, 2.6, 2.6
    return h, spec


def test_voxels_from_heightfield_match_heightfield_raycast():
    h, spec = _quantised_heightfield()
    vw = VoxelWorld.from_heightfield(h, spec, ceiling=2.6)
    rng = np.random.default_rng(1)
    d = rng.normal(size=(300, 3))
    d[:, 2] *= 0.4
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.array([1.5, 1.2, 1.3])
    a, ha = raymarch_heightfield(h, spec, o, d, 4.0, ceiling=2.6, step_frac=0.5)
    b, hb = vw.raymarch(o, d, 4.0, step=0.025)
    assert (ha == hb).mean() > 0.99
    assert np.median(np.abs(a - b)) < 0.03


def test_voxel_overhang_and_projection():
    spec = GridSpec((0.0, 0.0), 0.05, (40, 40))
    vw = VoxelWorld.empty(spec, 2.6)
    vw.add_box(0.5, 0.5, 1.3, 1.1, 0.71, 0.75)            # table top
    vw.add_box(0.5, 0.5, 0.55, 0.55, 0.0, 0.71)          # one thin leg
    assert vw.solid(np.array([0.9, 0.8, 0.73]))
    assert not vw.solid(np.array([0.9, 0.8, 0.40]))      # under the table top: free
    assert vw.solid(np.array([0.52, 0.52, 0.40]))        # the leg
    ph = vw.projected_height()
    assert abs(ph[18, 16] - 0.75) < 1e-6                 # legacy 2.5D view: a column up to the top
    assert not vw.blocking(0.95, 1.65).any()             # nothing in the flight slab
    c = vw.coarsen(2)
    assert c.bits.shape == (20, 20) and c.solid(np.array([0.9, 0.8, 0.73]))


def test_torch_voxel_queries_match_numpy():
    h, spec = _quantised_heightfield(3)
    vw = VoxelWorld.from_heightfield(h, spec, ceiling=2.6)
    vw.add_box(1.0, 1.0, 1.4, 1.4, 1.5, 1.7)
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.1, -0.1, -0.1], [3.1, 2.6, 2.8], size=(5000, 3))
    ref = vw.solid(pts)
    bits = torch.tensor(vw.bits)[None]
    got = torch_solid(bits, torch.zeros(len(pts), dtype=torch.long), torch.tensor(pts, dtype=torch.float64),
                      spec.resolution, spec.shape, torch.tensor([2.6], dtype=torch.float64))
    assert (got.numpy() == ref).mean() > 0.999             # boundary rounding only
    z0 = torch.tensor([0.0, 0.9, 1.2, 3.0], dtype=torch.float64)
    z1 = torch.tensor([0.12, 1.14, 1.44, 3.3], dtype=torch.float64)
    tm = torch_band_mask(z0, z1)
    for k in range(4):
        assert int(tm[k]) == band_mask(float(z0[k]), float(z1[k])) or float(z0[k]) >= NZ * 0.05


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_flat_generator_ranges_and_determinism(seed):
    gen = FlatSceneGenerator()
    a, b = gen.generate(seed), gen.generate(seed)
    assert np.array_equal(a.voxels.bits, b.voxels.bits)
    s = flat_summary(a)
    n_rooms = len(a.rooms) - 1                           # without the corridor
    assert 6 <= n_rooms <= 12
    x0, y0, x1, y1 = a.spec.extent
    assert 80 * 0.95 <= (x1 - x0) * (y1 - y0) <= 200 * 1.05
    assert all(0.8 - 1e-6 <= w <= 1.0 + 1e-6 for w in s["door_widths"])
    assert 3 <= len(a.objects)
    for o in a.objects:                                  # bears never inside solids, never in a sealed room
        assert not a.voxels.solid(o.position[None])[0]
        assert o.room not in s["sealed_rooms"]
    assert a.height.shape == a.spec.shape and a.generator == "flat_v2"


def test_flat_has_3d_structure():
    """Overhangs exist (free voxels below solid ones inside rooms: tables, beds, lamps, lintels)."""
    sc = FlatSceneGenerator().generate(1)
    bits = sc.voxels.bits
    low_free = (bits & band_mask(0.05, 0.6)) == 0
    high_solid = (bits & band_mask(0.65, 1.0)) != 0
    assert (low_free & high_solid).sum() > 50            # fly-under / hide-under space
    kinds = {p.kind for p in sc.parts}
    assert {"door"} <= kinds and len(sc.distractors) >= 1


def test_clutter_knob_zero_gives_empty_rooms():
    sc = FlatSceneGenerator(FlatConfig(clutter=0.0, num_objects=(0, 0), num_distractors=(0, 0), lamp_prob=0.0)).generate(2)
    assert len(sc.boxes) == 0


def _v2_cfg(**kw):
    base = dict(num_envs=4, n_scenes=2, world="voxel", scene_generator="flat_v2", vehicle_model="reduced",
                schema=LocalNavSchema(version=3), goals_per_scene=4, start_candidates=32)
    base.update(kw)
    return LocalNavConfig(**base)


def test_v2_env_runs_and_refuses_old_schema():
    with pytest.raises(ValueError):
        LocalNavEnv(_v2_cfg(schema=LocalNavSchema()))
    env = LocalNavEnv(_v2_cfg())
    obs = env.reset_all()
    assert obs["policy"].shape == (4, env.schema.obs_dim)
    for _ in range(10):
        obs, r, done, ex = env.step(torch.zeros(4, 3))
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(r).all()


def test_voxel_collision_allows_flying_under_a_table():
    env = LocalNavEnv(_v2_cfg(num_envs=1, n_scenes=1))
    env.bits[:] = 0                                      # empty world ...
    i0, i1 = 40, 60
    tm = band_mask(0.70, 0.75)
    env.bits[0, i0:i1, i0:i1] = tm                       # ... with one table top 0.70-0.75 m
    x = (i0 + i1) / 2 * env.vres
    under = torch.tensor([[x, x, 0.45]])
    through = torch.tensor([[x, x, 0.75]])
    above = torch.tensor([[x, x, 1.0]])
    assert not bool(env._collision(under)[0][0])
    assert bool(env._collision(through)[0][0])
    assert not bool(env._collision(above)[0][0])


def test_realism_and_drift_change_observations_but_not_shapes():
    torch.manual_seed(0)
    a = LocalNavEnv(_v2_cfg(num_envs=8))
    b = LocalNavEnv(_v2_cfg(num_envs=8, realism=SensorRealismConfig(enabled=True, dark_dropout=1.0, reflective_dropout=0.5,
                                                                    reflective_ghost=0.5, corner_prob=1.0),
                            drift=VioDriftConfig(enabled=True, pos_sigma=0.5, yaw_sigma_deg=20.0)))
    for _ in range(20):
        oa, *_ = a.step(torch.zeros(8, 3))
        ob, *_ = b.step(torch.zeros(8, 3))
    assert oa["policy"].shape == ob["policy"].shape
    assert b.drift_p.abs().max() > 0 and b.drift_yaw.abs().max() > 0
    assert not torch.allclose(oa["policy"], ob["policy"])


def test_drift_goal_seen_consistent_with_odometry_frame():
    env = LocalNavEnv(_v2_cfg(num_envs=2, drift=VioDriftConfig(enabled=True)))
    env.drift_p[:] = torch.tensor([0.3, -0.2, 0.1])
    env.drift_yaw[:] = math.radians(10)
    g_seen = env._goal_seen()
    pos = env.vehicle.pos
    _, pos_o, _, yaw_o = env._to_odom(torch.arange(2), pos[:, None, :], pos, env.vehicle.quat)
    # actor's heading-frame goal vector computed in the odometry frame == the one computed via _goal_seen
    rel_o = env.goal - pos_o
    rel_t = g_seen - pos
    for k in range(2):
        cy, sy = math.cos(float(yaw_o[k])), math.sin(float(yaw_o[k]))
        ho = [cy * rel_o[k, 0] + sy * rel_o[k, 1], -sy * rel_o[k, 0] + cy * rel_o[k, 1]]
        yt = float(env.vehicle.yaw[k])
        ct, st = math.cos(yt), math.sin(yt)
        ht = [ct * rel_t[k, 0] + st * rel_t[k, 1], -st * rel_t[k, 0] + ct * rel_t[k, 1]]
        assert np.allclose([float(v) for v in ho], [float(v) for v in ht], atol=1e-5)
