import math

import numpy as np
import pytest

from dn_core.interfaces import DepthPoints
from dn_core.perception.range_map import LocalObstacleMemory
from dn_core.schemas import LocalNavSchema, RangeMapSpec
from dn_core.sensor_rig import (
    SensorRigConfig,
    aos7_rig,
    mount_rotation,
    rig_config,
    rig_rays,
    sensor_pose,
    zone_dirs,
    zone_index,
    zones_to_depth_points,
)
from dn_sim.sensors.range_rig import RangeRig, yaw_rotation


def test_aos7_rig_rays_point_where_mounted():
    rig = SensorRigConfig()
    sel = rig.selected()
    rr = rig_rays(sel)
    assert len(rr["dirs"]) == 16 * 12 + 3 * 64
    assert np.allclose(np.linalg.norm(rr["dirs"], axis=1), 1.0)
    for i, s in enumerate(sel):
        m = rr["sensor"] == i
        mean = rr["dirs"][m].mean(0)
        yaw = math.degrees(math.atan2(mean[1], mean[0]))
        assert abs(((yaw - s.yaw_deg + 180) % 360) - 180) < 1.0, (s.name, yaw)
    up = rig_rays([s for s in aos7_rig() if s.name == "up_tfluna"])["dirs"][0]
    down = rig_rays([s for s in aos7_rig() if s.name == "down_mtf01"])["dirs"][0]
    assert up[2] > 0.999 and down[2] < -0.999


def test_rig_covers_all_sides():
    rr = rig_rays(SensorRigConfig().selected())
    yaws = np.degrees(np.arctan2(rr["dirs"][:, 1], rr["dirs"][:, 0]))
    for target in (0, 90, -90, 180):
        assert np.min(np.abs(((yaws - target + 180) % 360) - 180)) < 5


def test_zone_index_inverts_zone_dirs():
    for s in SensorRigConfig().sensors:
        z, inside = zone_index(s, zone_dirs(s) * 2.0)
        assert inside.all() and np.array_equal(z, np.arange(s.n_zones)), s.name


def test_range_map_band_covers_rig_elevations():
    """ADR 0010: the policy's elevation band spans exactly the rig's vertical extent (front ToF bottom edge
    -32.5 deg, VL53 top edge +22.5 deg), so no zone-centre ray of the level drone falls outside it."""
    rm = RangeMapSpec()
    rr = rig_rays(SensorRigConfig().selected())
    el = np.degrees(np.arcsin(rr["dirs"][:, 2]))
    assert el.min() >= rm.el_min_deg and el.max() <= rm.el_max_deg
    s = SensorRigConfig()
    assert rm.el_min_deg == pytest.approx(s.get("front_tof").pitch_deg - s.get("front_tof").vfov_deg / 2)
    assert rm.el_max_deg == pytest.approx(s.get("left_vl53").vfov_deg / 2)
    assert LocalNavSchema().version >= 2


def test_rig_presets():
    assert [s.name for s in rig_config("aos7").selected()] == ["front_tof", "left_vl53", "right_vl53", "back_vl53"]
    assert [s.name for s in rig_config("aos7").auxiliary()] == ["up_tfluna", "down_mtf01"]
    assert [s.name for s in rig_config("x500_d435").selected()] == ["front_d435"]
    with pytest.raises(ValueError):
        rig_config("nope")


def _box_scene(small_scene):
    """small_scene with a known state: drone in the start cell."""
    sc = small_scene
    return sc, np.array([*sc.start_position[:2], 1.3])


def test_range_rig_noise_free_matches_geometry(small_scene):
    sc, pos = _box_scene(small_scene)
    rig = RangeRig(noise=False)
    frames = rig.capture(sc, pos, 0.4, stamp=1.0)
    assert [f.sensor for f in frames] == ["front_tof", "left_vl53", "right_vl53", "back_vl53"]
    for f, s in zip(frames, rig.sensors):
        assert len(f.points) == s.n_zones                     # no dropouts without noise
        r = np.linalg.norm(f.points - f.origin, axis=1)
        assert np.all(r <= s.max_range + 1e-9)
        assert np.all(r[f.hit] >= s.min_range)
        # sensor origin = mount position
        origin, rot = sensor_pose(s, pos, yaw_rotation(0.4))
        assert np.allclose(f.origin, origin) and np.allclose(f.rotation, rot)
    aux = rig.capture_aux(sc, pos, 0.4)
    assert aux["down_mtf01"] == pytest.approx(1.3, abs=0.06)           # floor below
    assert aux["up_tfluna"] == pytest.approx(sc.ceiling - 1.3, abs=0.06)


def test_range_rig_matches_env_rays(small_scene):
    """numpy RangeRig and the torch env ray-cast the same rays (noise off): same hit pattern and ranges up to
    the env's 0.1 m map discretisation."""
    torch = pytest.importorskip("torch")
    from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
    from tests.conftest import small_scene_config
    rig = SensorRigConfig()
    for sp in rig.sensors:
        sp.sigma_base = sp.sigma_rel = sp.hole_prob = 0.0
    env = LocalNavEnv(LocalNavConfig(num_envs=1, n_scenes=1, scene=small_scene_config(), rig=rig))
    sc = env.scenes[0]
    q = env.vehicle.quat[0].double().numpy()
    from dn_core.geometry import quat_to_rotmat
    R = quat_to_rotmat(q)
    pos = env.vehicle.pos[0].double().numpy()
    nrig = RangeRig(rig)
    d_np = np.concatenate([nrig.measure(s, sc, pos, R, rng=None)["dist"] for s in nrig.sensors])
    d_env = env.meas_dist[0].double().numpy()
    assert d_np.shape == d_env.shape
    assert np.median(np.abs(d_np - d_env)) < 0.08
    assert np.mean(np.abs(d_np - d_env) < 0.25) > 0.9
    assert torch.isfinite(env.aux_ranges).all()


def test_memory_zone_clearing_per_sensor():
    """A wall seen by the left sensor disappears from the memory once the left sensor sees through it;
    the front sensor's simultaneous returns are not cleared by it."""
    spec = RangeMapSpec()
    rig = SensorRigConfig()
    left, front = rig.get("left_vl53"), rig.get("front_tof")
    mem = LocalObstacleMemory.for_rig(spec, rig.selected())
    R = np.eye(3)
    pos = np.zeros(3)

    def frame(s, d, hit, stamp):
        o, rot = sensor_pose(s, pos, R)
        n = s.n_zones
        return zones_to_depth_points(s, o, rot, np.full(n, d), np.full(n, hit), np.ones(n, bool), stamp=stamp)

    mem.insert_frame([frame(left, 1.0, True, 0.0), frame(front, 2.0, True, 0.0)])
    rm = mem.range_map(pos, 0.0, 0.0)
    assert rm.valid.any() and rm.ranges.min() < 1.2
    n_before = len(mem.points)
    mem.insert_frame([frame(left, 3.0, True, 0.05)])              # wall moved away: left sees through
    left_pts = mem.points[(mem.points[:, 1] > 0.5) & (mem.points[:, 0] < 1.0)]
    assert len(left_pts) > 50 and np.all(np.linalg.norm(left_pts - [0, 0.06, 0], axis=1) > 2.5)
    assert len(mem.points) == n_before                            # 64 cleared, 64 new; front points kept
    # a dropped-out zone (valid_ray False) never clears
    o, rot = sensor_pose(left, pos, R)
    d = zones_to_depth_points(left, o, rot, np.full(64, 4.0), np.zeros(64, bool), np.zeros(64, bool), stamp=0.1)
    assert len(d.points) == 0
    mem.insert_frame([d])
    assert len(mem.points) == n_before


def test_memory_legacy_cone_mode_still_works():
    spec = RangeMapSpec()
    mem = LocalObstacleMemory(spec)
    o = np.zeros(3)
    mem.insert(DepthPoints(0.0, o, np.array([[1.0, 0, 0]]), np.array([True])))
    mem.insert(DepthPoints(0.05, o, np.array([[3.0, 0, 0]]), np.array([False])))
    assert len(mem.points) == 0


def test_mount_rotation_boresight():
    for s in aos7_rig():
        b = mount_rotation(s) @ np.array([1.0, 0, 0])
        y, p = math.radians(s.yaw_deg), math.radians(s.pitch_deg)
        assert np.allclose(b, [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)], atol=1e-9)


def test_compiled_sensing_matches_eager_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
    from tests.conftest import small_scene_config
    obs = {}
    for comp in (False, True):
        env = LocalNavEnv(LocalNavConfig(num_envs=64, n_scenes=2, scene=small_scene_config(num_dynamic_actors=(1, 1)),
                                         device="cuda", compile_sensing=comp))
        g = torch.Generator(device="cuda").manual_seed(0)
        out = []
        for _ in range(8):
            o, _, _, _ = env.step(torch.rand(env.n, 3, generator=g, device="cuda") * 2 - 1)
            out.append(o["policy"].cpu())
        obs[comp] = torch.stack(out)
    assert (obs[True] - obs[False]).abs().max() < 1e-4
