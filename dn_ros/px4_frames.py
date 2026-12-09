"""Frame conversions at the PX4 boundary (the only place NED/FRD appears in this repo).

DroneNation: world ENU-like (x, y, z up), body FLU, yaw CCW from +x.
PX4:         local NED (x north, y east, z down), body FRD, yaw CW from north.

We define the mapping  ENU(x, y, z) -> NED(y, x, -z)  (x_enu = east, y_enu = north),
which is the standard ROS<->PX4 convention (px4_ros_com frame_transforms).
"""
from __future__ import annotations

import math

import numpy as np

from dn_core.geometry import quat_mul, wrap_to_pi


def enu_to_ned(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)


def ned_to_enu(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)


def flu_to_frd(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 0], -v[..., 1], -v[..., 2]], axis=-1)


frd_to_flu = flu_to_frd   # self-inverse


def yaw_enu_to_ned(yaw_enu: float) -> float:
    """ENU yaw (CCW from east) -> NED yaw (CW from north)."""
    return float(wrap_to_pi(math.pi / 2 - yaw_enu))


def yaw_ned_to_enu(yaw_ned: float) -> float:
    return float(wrap_to_pi(math.pi / 2 - yaw_ned))


def yaw_rate_enu_to_ned(rate_enu: float) -> float:
    return -rate_enu


def quat_ned_frd_to_enu_flu(q_ned) -> np.ndarray:
    """PX4 attitude quaternion (wxyz, FRD body -> NED world) to ours (FLU body -> ENU world)."""
    # q_enu_flu = q(NED->ENU) * q_ned_frd * q(FLU->FRD)
    s = math.sqrt(0.5)
    q_ned_to_enu = np.array([0.0, s, s, 0.0])      # 180 deg about (x+y)/sqrt2
    q_flu_to_frd = np.array([0.0, 1.0, 0.0, 0.0])  # 180 deg about x
    q = quat_mul(quat_mul(q_ned_to_enu, np.asarray(q_ned, dtype=float)), q_flu_to_frd)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def trajectory_setpoint_fields(vel_world_enu, yaw_enu: float | None, yaw_rate_enu: float = 0.0) -> dict:
    """Fields of px4_msgs/TrajectorySetpoint for a pure velocity setpoint.
    NaN means "not controlled" (PX4 semantics); position/acceleration are left NaN."""
    nan = float("nan")
    v = enu_to_ned(vel_world_enu)
    return {
        "position": [nan, nan, nan],
        "velocity": [float(v[0]), float(v[1]), float(v[2])],
        "acceleration": [nan, nan, nan],
        "jerk": [nan, nan, nan],
        "yaw": nan if yaw_enu is None else yaw_enu_to_ned(yaw_enu),
        "yawspeed": nan if yaw_enu is not None else yaw_rate_enu_to_ned(yaw_rate_enu),
    }
