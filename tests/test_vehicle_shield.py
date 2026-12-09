import math

import numpy as np
import pytest
import torch

from dn_core.interfaces import DepthPoints, RangeMap
from dn_core.perception.range_map import LocalObstacleMemory, bin_points, to_heading_frame
from dn_core.planning.local_baselines import straight_with_shield, vfh_plus
from dn_core.planning.shield import ShieldConfig, hildreth_qp, shield_velocity
from dn_core.schemas import RangeMapSpec
from dn_sim.vehicle import torch_math as tm
from dn_sim.vehicle.airframe import VehicleConfig
from dn_sim.vehicle.px4_like import PX4LikeQuad, ReducedVelocityModel
from dn_sim.vehicle.sysid import fit_fopdt, record_step_response, step_metrics


# --------------------------------------------------------------------------- vehicle
def test_torch_quaternion_helpers():
    q = tm.quat_from_axis_angle(torch.tensor([[0.0, 0.0, 0.7]]))
    assert torch.allclose(tm.yaw_of(q), torch.tensor([0.7]), atol=1e-6)
    v = torch.tensor([[1.0, 0.0, 0.0]])
    assert torch.allclose(tm.quat_rotate_inv(q, tm.quat_rotate(q, v)), v, atol=1e-6)
    a = torch.tensor([[0.0, 0.0, 1.0]])
    b = torch.nn.functional.normalize(torch.tensor([[0.3, -0.2, 1.0]]), dim=-1)
    assert torch.allclose(tm.quat_rotate(tm.quat_shortest_arc(a, b), a), b, atol=1e-6)


def test_physics_sanity_suite_passes():
    from tools.physics_sanity import run_checks
    checks = run_checks(VehicleConfig(), n=2)
    failed = [c for c in checks if not c.ok]
    assert not failed, failed


def test_randomized_vehicle_hovers_and_envs_are_independent():
    cfg = VehicleConfig()
    cfg.randomization.enabled = True
    q = PX4LikeQuad(cfg, 3, seed=1)
    ids = torch.arange(3)
    q.reset(ids, pos=torch.tensor([[0.0, 0, 1.5], [5.0, 0, 1.5], [0.0, 5, 1.5]]))
    cmd = torch.zeros(3, 3)
    cmd[1, 0] = 1.0
    for _ in range(100):
        q.step(cmd, torch.full((3,), float("nan")), torch.zeros(3), 0.02)
    assert (q.pos[[0, 2], 2] - 1.5).abs().max() < 0.15        # hover holds despite parameter errors
    assert q.vel[1, 0] > 0.8 and q.vel[[0, 2], 0].abs().max() < 0.05


def test_reduced_model_fits_first_order():
    m = ReducedVelocityModel(1, tau_xy=0.4, delay=0.05)
    t, y = record_step_response(m, "vx", 1.0, duration=3.0)
    fit = fit_fopdt(t, y, 1.0)
    assert fit.tau == pytest.approx(0.4, rel=0.25) and fit.delay == pytest.approx(0.05, abs=0.04)
    assert step_metrics(t, y, 1.0).overshoot < 0.02


# --------------------------------------------------------------------------- shield
def test_hildreth_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A = rng.normal(size=(4, 2))
        b = rng.uniform(0.1, 1.0, size=4)
        v_des = rng.normal(size=2) * 2
        v = hildreth_qp(v_des, A, b, iters=500, tol=1e-9)
        assert (A @ v <= b + 1e-5).all()
        # brute force over a fine grid of feasible points
        g = np.stack(np.meshgrid(np.linspace(-4, 4, 401), np.linspace(-4, 4, 401)), -1).reshape(-1, 2)
        feas = g[(g @ A.T <= b).all(1)]
        best = feas[np.argmin(((feas - v_des) ** 2).sum(1))]
        assert np.linalg.norm(v - v_des) <= np.linalg.norm(best - v_des) + 0.03


def _rm_with_wall_ahead(dist):
    spec = RangeMapSpec()
    ranges = np.full((spec.n_el, spec.n_az), spec.max_range, dtype=np.float32)
    valid = np.zeros_like(ranges, dtype=bool)
    center = spec.n_az // 2
    ranges[:, center - 1:center + 1] = dist
    valid[:, center - 1:center + 1] = True
    return RangeMap(0.0, ranges, valid, np.array(spec.az_edges()), np.array(spec.el_edges()), spec.max_range)


def test_shield_passes_free_and_blocks_wall():
    free = _rm_with_wall_ahead(5.0)
    free.valid[:] = False
    r = shield_velocity(np.array([1.5, 0, 0]), free)
    assert not r.intervened and np.allclose(r.velocity, [1.5, 0, 0])
    r = shield_velocity(np.array([1.5, 0, 0]), _rm_with_wall_ahead(0.7), ShieldConfig(d_safe=0.6, gamma=1.5))
    assert r.intervened and r.velocity[0] <= 1.5 * (0.7 - 0.6) + 0.05
    r = shield_velocity(np.array([0.0, 1.0, 0]), _rm_with_wall_ahead(0.7))
    assert r.velocity[1] == pytest.approx(1.0, abs=0.05)          # sliding sideways is allowed


def test_local_baselines_steer_around_wall():
    rm = _rm_with_wall_ahead(1.2)
    v = vfh_plus(rm, np.array([4.0, 0.0, 0.0]))
    assert abs(math.atan2(v[1], v[0])) > math.radians(10)
    v2 = straight_with_shield(rm, np.array([4.0, 0.0, 0.0]))
    assert v2[0] < 1.5


# --------------------------------------------------------------------------- range map
def test_bin_points_and_memory_ego_motion():
    spec = RangeMapSpec()
    pts = np.array([[2.0, 0.0, 0.0], [0.0, -3.0, 0.0]])
    r, v = bin_points(pts, spec)
    assert v.sum() == 2 and np.isclose(r.min(), 2.0)
    mem = LocalObstacleMemory(spec)
    mem.insert(DepthPoints(0.0, np.zeros(3), np.array([[2.0, 0.0, 1.3]]), np.array([True])))
    rm = mem.range_map(np.array([1.0, 0.0, 1.3]), 0.0, 0.1)       # moved 1 m towards it
    assert np.isclose(rm.ranges[rm.valid].min(), 1.0)
    rm = mem.range_map(np.array([0.0, 0.0, 1.3]), math.pi, 0.1)   # turned around: obstacle now behind
    k = np.argwhere(rm.valid)[0]
    az = 0.5 * (rm.az_edges[k[1]] + rm.az_edges[k[1] + 1])
    assert abs(abs(az) - math.pi) < math.radians(10)
    # memory is forgotten after memory_s and cleared when seen through
    mem.insert(DepthPoints(5.0, np.zeros(3), np.zeros((0, 3)), np.zeros(0, dtype=bool)))
    assert len(mem.points) == 0
    mem.insert(DepthPoints(6.0, np.array([0, 0, 1.3]), np.array([[2.0, 0.0, 1.3]]), np.array([True])))
    mem.insert(DepthPoints(6.1, np.array([0, 0, 1.3]), np.array([[4.0, 0.0, 1.3]]), np.array([True])))
    assert len(mem.points) == 1 and np.isclose(mem.points[0, 0], 4.0)


def test_heading_frame():
    rel = to_heading_frame(np.array([[0.0, 1.0, 0.0]]), np.zeros(3), math.pi / 2)
    assert np.allclose(rel, [[1.0, 0.0, 0.0]], atol=1e-12)


def _rm_two_walls(left, right, spec=None):
    spec = spec or RangeMapSpec()
    ranges = np.full((spec.n_el, spec.n_az), spec.max_range, dtype=np.float32)
    valid = np.zeros_like(ranges, dtype=bool)
    az_c = 0.5 * (np.array(spec.az_edges()[:-1]) + np.array(spec.az_edges()[1:]))
    for target, dist in ((math.pi / 2, left), (-math.pi / 2, right)):
        k = int(np.argmin(np.abs(az_c - target)))
        ranges[:, k] = dist
        valid[:, k] = True
    return RangeMap(0.0, ranges, valid, np.array(spec.az_edges()), np.array(spec.el_edges()), spec.max_range)


def test_shield_narrow_gap_allows_motion_along_but_never_towards_walls():
    """Inside the margin on both sides: barriers relax to 'do not approach' instead of a permanent stop."""
    spec = RangeMapSpec()
    r = shield_velocity(np.array([1.5, 0.0, 0.0]), _rm_two_walls(0.45, 0.45), ShieldConfig(d_safe=0.6))
    assert not r.feasible
    assert r.velocity[0] > 1.0                                  # keeps moving along the corridor
    az_c = 0.5 * (np.array(spec.az_edges()[:-1]) + np.array(spec.az_edges()[1:]))
    for target in (math.pi / 2, -math.pi / 2):
        a = az_c[int(np.argmin(np.abs(az_c - target)))]
        towards = r.velocity[0] * math.cos(a) + r.velocity[1] * math.sin(a)
        assert towards <= 0.05                                  # never closes in on either wall


def test_shield_stops_when_every_direction_is_blocked():
    spec = RangeMapSpec()
    ranges = np.full((spec.n_el, spec.n_az), 0.3, dtype=np.float32)
    valid = np.ones_like(ranges, dtype=bool)
    rm = RangeMap(0.0, ranges, valid, np.array(spec.az_edges()), np.array(spec.el_edges()), spec.max_range)
    r = shield_velocity(np.array([1.5, 0.5, 0.0]), rm, ShieldConfig(d_safe=0.6))
    assert np.linalg.norm(r.velocity[:2]) < 0.1


def test_shield_ignores_floor_returns():
    spec = RangeMapSpec()
    ranges = np.full((spec.n_el, spec.n_az), spec.max_range, dtype=np.float32)
    valid = np.zeros_like(ranges, dtype=bool)
    ranges[0, :] = 1.0          # lowest elevation bin sees the floor all around
    valid[0, :] = True
    rm = RangeMap(0.0, ranges, valid, np.array(spec.az_edges()), np.array(spec.el_edges()), spec.max_range)
    r = shield_velocity(np.array([1.5, 0.0, 0.0]), rm)
    assert not r.intervened and r.velocity[0] == pytest.approx(1.5)


def test_control_substep_plus_external_integration_equals_step():
    """Tier 1 (Isaac) drives PX4LikeQuad via control_substep/set_state; must equal the built-in step."""
    from dn_sim.vehicle.airframe import VehicleConfig
    from dn_sim.vehicle.px4_like import PX4LikeQuad
    vc = VehicleConfig()
    vc.randomization.enabled = False
    a, b = PX4LikeQuad(vc, 2), PX4LikeQuad(vc, 2)
    v = torch.tensor([[1.0, 0.0, 0.3], [0.0, -0.5, 0.0]])
    a.step(v, torch.tensor([0.5, float("nan")]), torch.tensor([0.0, 0.4]), duration=0.5)
    cmd = b.make_command(v, torch.tensor([0.5, float("nan")]), torch.tensor([0.0, 0.4]))
    for _ in range(int(round(0.5 / b.dt))):
        f, t = b.control_substep(cmd)
        ext = PX4LikeQuad.__new__(PX4LikeQuad)          # stand-in "physics engine": integrate a copy
        ext.__dict__.update(b.__dict__)
        ext._integrate(f, t)
        b.set_state(ext.pos, ext.vel, ext.quat, ext.omega)
    assert torch.allclose(a.vel, b.vel, atol=1e-6) and torch.allclose(a.quat, b.quat, atol=1e-6)
