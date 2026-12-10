"""The PX4 airframe files and the Tier-1 vehicle presets must describe the same controller (ADR 0009)."""
import re

import pytest

from dn_core.config import REPO_ROOT
from dn_sim.vehicle.airframe import (
    VehicleConfig,
    aos7_evo,
    aos7_gains,
    pegasus_aos7,
    px4_parameters,
    vehicle_aos7,
    vehicle_x500,
)

AIRFRAMES = REPO_ROOT / "configs" / "px4" / "airframes"


def read_airframe(path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*param set-default\s+(\S+)\s+(\S+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def test_aos7_airframe_file_matches_tier1_preset():
    params = read_airframe(AIRFRAMES / "22002_dn_aos7")
    expected = px4_parameters(vehicle_aos7())
    missing = sorted(set(expected) - set(params))
    assert not missing, missing
    wrong = {k: (params[k], v) for k, v in expected.items() if params[k] != pytest.approx(v, abs=1e-6)}
    assert not wrong, wrong
    # indoor limits asked for in ADR 0009
    assert 30 <= params["MPC_TILTMAX_AIR"] <= 35 and params["MPC_XY_VEL_MAX"] == 3.0
    assert params["MPC_Z_VEL_MAX_UP"] == 1.0 and params["MPC_Z_VEL_MAX_DN"] == 1.0
    assert params["MPC_LAND_SPEED"] == 0.5 and params["MPC_ACC_HOR"] == 3.0


def test_default_vehicle_is_aos7_and_x500_stays_available():
    vc = VehicleConfig()
    assert vc.airframe == aos7_evo() and vc.gains == aos7_gains()
    x = vehicle_x500()
    assert x.airframe.mass == 2.0 and x.gains.rate_rp_p == 0.15     # PX4 v1.14 defaults
    assert pegasus_aos7().mass == aos7_evo().mass and pegasus_aos7().esc_omega_scale == aos7_evo().esc_omega_scale


def test_phase3_x500_configs_keep_px4_default_gains():
    from dn_core.config import load_config
    from dn_learning.train_local_nav import TrainLocalNavConfig
    from dn_sim.vehicle.airframe import PX4Gains
    for name in ("local_nav_gpu.yaml", "local_nav_gpu_ft.yaml", "local_nav_gpu_ft_facevel.yaml"):
        cfg = load_config(TrainLocalNavConfig, REPO_ROOT / "configs" / "train" / name)
        assert cfg.env.vehicle.gains == PX4Gains() and cfg.env.vehicle.airframe.mass == 2.0, name


def test_aos7_geometry_and_hover():
    af = aos7_evo()
    p = px4_parameters(vehicle_aos7())
    # PX4 quad X: motor 1 front-right CCW (KM > 0), 2 back-left CCW, 3 front-left CW, 4 back-right CW (FRD)
    assert p["CA_ROTOR0_PX"] > 0 and p["CA_ROTOR0_PY"] > 0 and p["CA_ROTOR0_KM"] > 0
    assert p["CA_ROTOR1_PX"] < 0 and p["CA_ROTOR1_PY"] < 0 and p["CA_ROTOR1_KM"] > 0
    assert p["CA_ROTOR2_PX"] > 0 and p["CA_ROTOR2_PY"] < 0 and p["CA_ROTOR2_KM"] < 0
    assert p["CA_ROTOR3_PX"] < 0 and p["CA_ROTOR3_PY"] > 0 and p["CA_ROTOR3_KM"] < 0
    # hover through the ESC map: k (200 + 2400 u)^2 * 4 = m g
    u = af.hover_thrust
    assert 4 * af.motor_constant * (af.esc_omega_offset + af.esc_omega_scale * u) ** 2 == pytest.approx(af.mass * 9.81)
    assert p["MPC_THR_HOVER"] == pytest.approx(u, abs=0.01)
    assert 5.5 < af.thrust_to_weight < 6.5
