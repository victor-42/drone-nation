"""Simulated depth sensing for the demo + its wire format.

The demo's depth sensor is the Tier-1 depth-camera model (dn_sim.sensors.depth: ray-cast in the scene's
2.5D height field + stereo noise) evaluated at the simulator's ground-truth pose. The sim sensor node
publishes it as a sensor_msgs/PointCloud2 in the PX4 local frame (ENU, origin = EKF origin = take-off
spot), so the autonomy node consumes exactly what it would consume on hardware (a depth cloud in the
odometry frame). A rendered (RTX) depth camera is a later step (docs/DEMO.md).

PointCloud2 layout (little endian float32): x, y, z, hit, ox, oy, oz  (o = sensor origin, repeated
per point so one message is self-contained; hit = 1 for a surface return, 0 for a max-range ray).
"""
from __future__ import annotations

import numpy as np

from dn_core.interfaces import DepthPoints
from dn_sim.sensors.depth import DepthCameraConfig

FIELDS = ("x", "y", "z", "hit", "ox", "oy", "oz")
POINT_STEP = 4 * len(FIELDS)


# Copy of dn_sim.tasks.local_nav.LocalNavCameraConfig (that module needs torch, the ROS python has none);
# tests/test_demo.py asserts both stay identical.
TIER1_CAMERA = dict(n_az=16, n_el=8, hfov_deg=87.0, vfov_deg=58.0, mount_pitch_deg=-15.0, max_range=5.0,
                    min_range=0.28, sigma_base=0.005, sigma_z2=0.004, hole_prob=0.03)


def tier1_depth_camera_config() -> DepthCameraConfig:
    """The depth camera exactly as the Tier-1 local-nav task simulates it (same rays, range, noise)."""
    from types import SimpleNamespace
    c = SimpleNamespace(**TIER1_CAMERA)
    return DepthCameraConfig(n_az=c.n_az, n_el=c.n_el, hfov_deg=c.hfov_deg, vfov_deg=c.vfov_deg,
                             mount_pitch_deg=c.mount_pitch_deg, min_range=c.min_range, max_range=c.max_range,
                             sigma_base=c.sigma_base, sigma_z2=c.sigma_z2, hole_prob=c.hole_prob, hole_prob_far=0.0)


def pack_depth(depth: DepthPoints) -> bytes:
    pts = np.asarray(depth.points, dtype=np.float32).reshape(-1, 3)
    n = len(pts)
    arr = np.empty((n, len(FIELDS)), dtype="<f4")
    arr[:, 0:3] = pts
    arr[:, 3] = np.asarray(depth.hit, dtype=np.float32).reshape(-1)
    arr[:, 4:7] = np.asarray(depth.origin, dtype=np.float32)[None]
    return arr.tobytes()


def unpack_depth(data: bytes, stamp: float, origin_fallback=None) -> DepthPoints:
    arr = np.frombuffer(bytes(data), dtype="<f4").reshape(-1, len(FIELDS)).astype(float)
    origin = arr[0, 4:7].copy() if len(arr) else np.asarray(origin_fallback if origin_fallback is not None
                                                           else np.zeros(3), dtype=float)
    return DepthPoints(stamp=stamp, origin=origin, points=arr[:, 0:3].copy(), hit=arr[:, 3] > 0.5)


def shift_depth(depth: DepthPoints, offset) -> DepthPoints:
    """Translate a cloud (scene frame -> PX4 local frame: subtract the EKF origin in scene coordinates)."""
    o = np.asarray(offset, dtype=float)
    return DepthPoints(stamp=depth.stamp, origin=np.asarray(depth.origin, dtype=float) - o,
                       points=np.asarray(depth.points, dtype=float) - o, hit=np.asarray(depth.hit))


def local_frame_offset(spawn, gt_p=None, est_p=None) -> np.ndarray:
    """Scene position of the PX4 local origin, for shift_depth.

    Without an estimate: the spawn (ADR 0001: local origin = take-off spot). With the vehicle's own position
    estimate (PX4 local ENU) at the ground-truth position gt_p (scene): gt_p - est_p horizontally, so the
    cloud lands where the autonomy believes the vehicle is - like a real body-mounted camera whose points
    are placed with the vehicle's estimate. PX4's EKF origin is the first GPS fix (SITL: noisy, measured
    0.4 m away from the take-off spot), so the spawn alone puts the map off by that bias. Heights keep the
    spawn reference (EKF height = range sensor = height above the floor)."""
    o = np.asarray(spawn, dtype=float).copy()
    if gt_p is not None and est_p is not None:
        g, e = np.asarray(gt_p, dtype=float), np.asarray(est_p, dtype=float)
        if np.all(np.isfinite(e[:2])):
            o[:2] = g[:2] - e[:2]
    return o
