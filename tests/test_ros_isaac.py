import math

import numpy as np

from dn_core.geometry import euler_to_quat, quat_to_euler
from dn_core.interfaces import Frame, VelocitySetpoint
from dn_ros.executive import ExecConfig, MissionExecutive, Mode
from dn_ros.px4_frames import (
    enu_to_ned,
    ned_to_enu,
    quat_ned_frd_to_enu_flu,
    trajectory_setpoint_fields,
    yaw_enu_to_ned,
    yaw_ned_to_enu,
)
from dn_sim.isaac.local_nav_isaac import IsaacLocalNavCfg


def test_enu_ned_roundtrip_and_semantics():
    v = np.array([1.0, 2.0, 3.0])                      # east, north, up
    assert np.allclose(enu_to_ned(v), [2.0, 1.0, -3.0])
    assert np.allclose(ned_to_enu(enu_to_ned(v)), v)
    assert math.isclose(yaw_enu_to_ned(0.0), math.pi / 2)          # facing east
    assert math.isclose(yaw_ned_to_enu(yaw_enu_to_ned(0.4)), 0.4)


def test_quaternion_conversion():
    for yaw_ned in (0.0, math.pi / 2, 1.0):
        for roll, pitch in ((0, 0), (0.2, 0), (0, 0.3)):
            r, p, y = quat_to_euler(quat_ned_frd_to_enu_flu(euler_to_quat(roll, pitch, yaw_ned)))
            assert math.isclose(r, roll, abs_tol=1e-9) and math.isclose(p, -pitch, abs_tol=1e-9)
            assert math.isclose(y, yaw_ned_to_enu(yaw_ned), abs_tol=1e-9)


def test_trajectory_setpoint_semantics():
    f = trajectory_setpoint_fields([1.0, 0.0, 0.5], yaw_enu=None, yaw_rate_enu=0.3)
    assert f["velocity"] == [0.0, 1.0, -0.5] and math.isnan(f["yaw"]) and f["yawspeed"] == -0.3
    assert all(math.isnan(x) for x in f["position"])
    f = trajectory_setpoint_fields([0, 0, 0], yaw_enu=0.0)
    assert math.isclose(f["yaw"], math.pi / 2) and math.isnan(f["yawspeed"])


def _run(ex, t0, t1, **kw):
    cmds = []
    t = t0
    while t < t1:
        cmds.append((t, ex.tick(t, **kw)))
        t += 0.02
    return cmds


def test_executive_happy_path_and_failsafes():
    ex = MissionExecutive(ExecConfig(prestream_s=0.5))
    pos = np.array([0.0, 0.0, 0.0])
    ex.start(0.0)
    base = dict(position=pos, yaw=0.0, rc_override=False)
    cmds = _run(ex, 0.0, 0.6, est_stamp=0.0, armed=False, offboard=False, **{**base})
    assert ex.mode == Mode.PRESTREAM and any(c.request_offboard for _, c in cmds)
    assert all(c.stream for _, c in cmds)                       # setpoints stream before offboard
    ex.tick(0.62, est_stamp=0.62, armed=False, offboard=True, **base)
    assert ex.mode == Mode.ARMING
    ex.tick(0.64, est_stamp=0.64, armed=True, offboard=True, **base)
    assert ex.mode == Mode.TAKEOFF
    c = ex.tick(0.66, est_stamp=0.66, armed=True, offboard=True, **base)
    assert c.velocity[2] > 0
    ex.tick(0.7, est_stamp=0.7, armed=True, offboard=True, position=np.array([0, 0, 1.3]), yaw=0.0,
            rc_override=False)
    assert ex.mode == Mode.MISSION
    # fresh autonomy setpoint is forwarded, geofence clips outward motion at the boundary
    sp = VelocitySetpoint(stamp=0.75, velocity=np.array([1.0, 0, 0]), frame=Frame.WORLD)
    c = ex.tick(0.76, est_stamp=0.76, armed=True, offboard=True, position=np.array([0, 0, 1.3]), yaw=0.0,
                rc_override=False, autonomy_sp=sp)
    assert np.allclose(c.velocity, [1, 0, 0])
    c = ex.tick(0.77, est_stamp=0.77, armed=True, offboard=True, position=np.array([49.8, 0, 1.3]), yaw=0.0,
                rc_override=False, autonomy_sp=sp)
    assert c.velocity[0] == 0.0
    # stale autonomy input -> hover
    c = ex.tick(2.0, est_stamp=2.0, armed=True, offboard=True, position=np.array([0, 0, 1.3]), yaw=0.0,
                rc_override=False, autonomy_sp=sp)
    assert ex.mode == Mode.HOVER_FAILSAFE and np.allclose(c.velocity, 0)
    # hover timeout -> land
    ex.tick(8.0, est_stamp=8.0, armed=True, offboard=True, position=np.array([0, 0, 1.3]), yaw=0.0,
            rc_override=False, autonomy_sp=sp)
    assert ex.mode == Mode.LANDING
    ex.tick(9.0, est_stamp=9.0, armed=False, offboard=False, position=np.array([0, 0, 0.0]), yaw=0.0,
            rc_override=False)
    assert ex.mode == Mode.DONE


def test_executive_stale_estimate_lands_and_rc_override_hands_over():
    ex = MissionExecutive()
    ex.mode = Mode.MISSION
    ex.tick(1.0, est_stamp=0.0, position=np.zeros(3), yaw=0.0, armed=True, offboard=True, rc_override=False)
    assert ex.mode == Mode.LANDING
    ex2 = MissionExecutive()
    ex2.mode = Mode.MISSION
    c = ex2.tick(1.0, est_stamp=1.0, position=np.zeros(3), yaw=0.0, armed=True, offboard=True, rc_override=True)
    assert ex2.mode == Mode.MANUAL and not c.stream


def test_executive_rate_limits_vehicle_commands():
    ex = MissionExecutive(ExecConfig(prestream_s=0.0))
    ex.start(0.0)
    cmds = _run(ex, 0.0, 1.0, est_stamp=0.0, position=np.zeros(3), yaw=0.0, armed=False, offboard=False,
                rc_override=False)
    assert sum(c.request_offboard for _, c in cmds) <= 3


def test_isaac_scaffold_config_consistent():
    assert IsaacLocalNavCfg().check()
