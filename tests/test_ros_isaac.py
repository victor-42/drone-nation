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
        cmds.append((t, ex.tick(t, est_stamp=t, **kw)))
        t += 0.02
    return cmds


def _tick(ex, t, pos=(0, 0, 1.3), nav="offboard", armed=True, sp=None, est_stamp=None, yaw=0.0):
    return ex.tick(t, est_stamp=t if est_stamp is None else est_stamp, position=np.array(pos, dtype=float),
                   yaw=yaw, armed=armed, nav_state=nav, autonomy_sp=sp)


def test_executive_happy_path_and_failsafes():
    ex = MissionExecutive(ExecConfig(prestream_s=0.5))
    ex.start(0.0)
    cmds = _run(ex, 0.0, 0.6, position=np.zeros(3), yaw=0.0, armed=False, nav_state="other")
    assert ex.mode == Mode.PRESTREAM and any(c.request_offboard for _, c in cmds)
    assert all(c.stream for _, c in cmds)                       # setpoints stream before offboard
    _tick(ex, 0.62, pos=(0, 0, 0), armed=False)
    assert ex.mode == Mode.ARMING
    _tick(ex, 0.64, pos=(0, 0, 0), armed=True)
    assert ex.mode == Mode.TAKEOFF
    c = _tick(ex, 0.66, pos=(0, 0, 0))
    assert c.velocity[2] > 0
    _tick(ex, 0.7)
    assert ex.mode == Mode.MISSION
    sp = VelocitySetpoint(stamp=0.75, velocity=np.array([1.0, 0, 0]), frame=Frame.WORLD)
    c = _tick(ex, 0.76, sp=sp)
    assert np.allclose(c.velocity, [1, 0, 0])
    c = _tick(ex, 0.77, pos=(49.8, 0, 1.3), sp=sp)
    assert c.velocity[0] == 0.0                                 # geofence
    c = _tick(ex, 2.0, sp=sp)                                   # stale autonomy input -> hover
    assert ex.mode == Mode.HOVER_FAILSAFE and np.allclose(c.velocity, 0)
    _tick(ex, 8.0, sp=sp)                                       # hover timeout -> land
    assert ex.mode == Mode.LANDING
    _tick(ex, 8.5, nav="auto_land")                             # our own landing is not a hand-over
    assert ex.mode == Mode.LANDING
    _tick(ex, 9.0, pos=(0, 0, 0), nav="auto_land", armed=False)
    assert ex.mode == Mode.DONE


def test_executive_heading_frame_setpoint_is_rotated():
    ex = MissionExecutive()
    ex.mode = Mode.MISSION
    sp = VelocitySetpoint(stamp=1.0, velocity=np.array([1.0, 0, 0]), frame=Frame.HEADING)
    c = _tick(ex, 1.0, sp=sp, yaw=math.pi / 2)
    assert np.allclose(c.velocity, [0, 1, 0], atol=1e-9)


def test_executive_stale_or_invalid_estimate_lands():
    ex = MissionExecutive()
    ex.mode = Mode.MISSION
    _tick(ex, 1.0, est_stamp=0.0)
    assert ex.mode == Mode.LANDING
    ex = MissionExecutive()
    ex.mode = Mode.MISSION
    _tick(ex, 1.0, pos=(float("nan"), 0, 1.3))
    assert ex.mode == Mode.LANDING


def test_executive_hand_over_in_any_flight_mode():
    for mode in (Mode.TAKEOFF, Mode.MISSION, Mode.HOVER_FAILSAFE):
        ex = MissionExecutive()
        ex.mode = mode
        c = _tick(ex, 1.0, nav="other")
        assert ex.mode == Mode.MANUAL and not c.stream and not c.request_land
    ex = MissionExecutive()
    ex.mode = Mode.LANDING
    _tick(ex, 1.0, nav="other")
    assert ex.mode == Mode.MANUAL


def test_executive_future_stamped_setpoint_is_stale():
    ex = MissionExecutive()
    ex.mode = Mode.MISSION
    sp = VelocitySetpoint(stamp=1e9, velocity=np.array([1.0, 0, 0]), frame=Frame.WORLD)
    c = _tick(ex, 1000.0, sp=sp)
    assert ex.mode == Mode.HOVER_FAILSAFE and np.allclose(c.velocity, 0)


def test_executive_never_requests_offboard_or_arms_without_estimate():
    ex = MissionExecutive(ExecConfig(prestream_s=0.0))
    ex.start(0.0)
    for k in range(100):
        c = ex.tick(k * 0.02, est_stamp=None, position=None, yaw=None, armed=False, nav_state="other")
        assert not c.request_offboard and not c.request_arm


def test_executive_rate_limits_and_times_out():
    ex = MissionExecutive(ExecConfig(prestream_s=0.0, request_timeout=2.0))
    ex.start(0.0)
    cmds = _run(ex, 0.0, 1.0, position=np.zeros(3), yaw=0.0, armed=False, nav_state="other")
    assert sum(c.request_offboard for _, c in cmds) <= 3
    _run(ex, 1.0, 3.0, position=np.zeros(3), yaw=0.0, armed=False, nav_state="other")
    assert ex.mode == Mode.IDLE                                  # offboard never granted


def test_isaac_scaffold_config_consistent():
    assert IsaacLocalNavCfg().check()
