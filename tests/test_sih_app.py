"""GPU-free SIH demo backend: frame conversions (PX4 NED/FRD -> scene ENU/FLU) and launcher wiring."""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from dn_demo.sih_app import geo_to_local_enu, ned_to_enu_state, px4_command  # noqa: E402


def _yaw_enu(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_level_heading_north_is_enu_yaw_pi_half():
    q, v = ned_to_enu_state((1.0, 0.0, 0.0, 0.0), (1.0, 2.0, -0.5))   # NED yaw 0 = facing north
    assert _yaw_enu(q) == pytest.approx(math.pi / 2, abs=1e-9)
    np.testing.assert_allclose(v, [2.0, 1.0, 0.5])                    # east, north, up


def test_heading_east_is_enu_yaw_zero():
    h = math.pi / 2                                                     # NED yaw +90 deg = east
    q, _ = ned_to_enu_state((math.cos(h / 2), 0.0, 0.0, math.sin(h / 2)), (0, 0, 0))
    assert _yaw_enu(q) == pytest.approx(0.0, abs=1e-9)


def test_geo_offset():
    p = geo_to_local_enu(47.0 + 1e-5, 8.0 + 1e-5, 501.0, 47.0, 8.0, 500.0)
    assert p[0] == pytest.approx(math.radians(1e-5) * 6378137.0 * math.cos(math.radians(47.0)), rel=1e-9)
    assert p[1] == pytest.approx(math.radians(1e-5) * 6378137.0, rel=1e-9)
    assert p[2] == pytest.approx(1.0)


def test_ev_odometry_is_ned_relative_to_home():
    from types import SimpleNamespace

    from dn_demo.sih_app import ev_odometry_fields
    m = SimpleNamespace(lat=int((47.0 + 1e-5) * 1e7), lon=int(8.0 * 1e7), alt=1500, time_usec=123,
                        attitude_quaternion=[1.0, 0.0, 0.0, 0.0], vx=100, vy=-50, vz=-20,
                        rollspeed=0.0, pitchspeed=0.0, yawspeed=0.1)
    f = ev_odometry_fields(m, (47.0, 8.0, 0.5), np.random.default_rng(0))
    assert f["x"] == pytest.approx(math.radians(1e-5) * 6378137.0, abs=0.05)      # north
    assert f["y"] == pytest.approx(0.0, abs=0.05) and f["z"] == pytest.approx(-1.0, abs=0.05)   # up 1 m
    assert (f["vx"], f["vy"], f["vz"]) == pytest.approx((1.0, -0.5, -0.2))
    assert f["frame_id"] == 1 and f["time_usec"] == 123


def test_px4_command_instance_ports(tmp_path):
    cmd, env = px4_command(2, tmp_path)
    assert cmd[cmd.index("-i") + 1] == "2"
    assert env["PX4_SYS_AUTOSTART"] == "10040" and env["PX4_UXRCE_DDS_PORT"] == "8890"


def test_gt_ports_env(monkeypatch):
    from dn_demo.session import gt_ports
    assert gt_ports() == (14660, 14661) or "DN_GT_PORTS" in __import__("os").environ
    monkeypatch.setenv("DN_GT_PORTS", "14680,14681")
    assert gt_ports() == (14680, 14681)


def test_demo_dir_env(monkeypatch, tmp_path):
    from dn_demo.session import demo_dir
    monkeypatch.setenv("DN_DEMO_DIR", str(tmp_path / "d"))
    assert demo_dir() == tmp_path / "d" and demo_dir().is_dir()
