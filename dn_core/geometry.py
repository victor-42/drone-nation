"""Small, dependency-free (numpy only) geometry helpers.

Quaternions are (w, x, y, z), Hamilton convention, active rotation body->world.
"""
from __future__ import annotations

import math

import numpy as np

TWO_PI = 2.0 * math.pi


def wrap_to_pi(angle):
    """Wrap an angle (scalar or array) to [-pi, pi)."""
    return (np.asarray(angle) + math.pi) % TWO_PI - math.pi


def angle_diff(a, b):
    """Signed smallest difference a - b, wrapped to [-pi, pi)."""
    return wrap_to_pi(np.asarray(a) - np.asarray(b))


def yaw_to_quat(yaw: float) -> np.ndarray:
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)])


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX (yaw, then pitch, then roll) Euler angles to quaternion."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_to_euler(q) -> tuple[float, float, float]:
    """Quaternion to ZYX Euler (roll, pitch, yaw)."""
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat_to_rotmat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def world_to_body_yaw(vec_world, yaw: float) -> np.ndarray:
    """Rotate a world vector into the yaw-only (heading) frame. Works on (...,2) or (...,3)."""
    v = np.asarray(vec_world, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    out = v.copy()
    out[..., 0] = c * v[..., 0] + s * v[..., 1]
    out[..., 1] = -s * v[..., 0] + c * v[..., 1]
    return out


def body_yaw_to_world(vec_body, yaw: float) -> np.ndarray:
    return world_to_body_yaw(vec_body, -yaw)


def gravity_in_body(q) -> np.ndarray:
    """Unit gravity direction expressed in the body frame (z-up world => (0,0,-1) when level)."""
    rot = quat_to_rotmat(q)
    return rot.T @ np.array([0.0, 0.0, -1.0])
