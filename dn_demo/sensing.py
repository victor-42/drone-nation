"""Simulated range sensing for the demo + its wire format.

The demo's range sensors are the Tier-1 sensor-rig model (dn_sim.sensors.range_rig: AOS 7 EVO front ToF +
3x VL53L5CX ray-cast in the scene's 2.5D height field with the rig noise model, ADR 0010) evaluated at the
simulator's ground-truth pose. The sim sensor node publishes one rig frame as a sensor_msgs/PointCloud2 in
the PX4 local frame (ENU, origin = EKF origin = take-off spot), so the autonomy node consumes exactly what it
would consume on hardware (the rig drivers' zone returns in the odometry frame).

PointCloud2 layout (little endian float32, FIELDS): x, y, z, hit, ox, oy, oz, sensor, zone, r00..r22
(o = sensor origin, sensor = index into the rig's sensor list (-1 = unknown), zone = zone index, r = sensor ->
world rotation row-major; repeated per point so one message is self-contained; hit = 1 for a surface return,
0 for a max-range ray). `unpack_depth` gives one merged cloud, `unpack_depth_frames` the per-sensor frames
(needed for the memory's per-zone see-through clearing).
"""
from __future__ import annotations

import numpy as np

from dn_core.interfaces import DepthPoints
from dn_core.sensor_rig import SensorRigConfig, merge_depth_points
from dn_sim.sensors.depth import DepthCameraConfig
from dn_sim.sensors.range_rig import RangeRig

FIELDS = ("x", "y", "z", "hit", "ox", "oy", "oz", "sensor", "zone",
          "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22")
POINT_STEP = 4 * len(FIELDS)

# The rig the demo / Tier 2 simulate (= dn_sim.tasks.local_nav.LocalNavConfig().rig; tests/test_demo.py asserts
# they stay identical - that module needs torch, the ROS python has none).
TIER1_RIG = "aos7"

# The previous single forward depth camera (= dn_core.sensor_rig.x500_d435_rig(), the env's rig_preset
# "x500_d435" ablation) for the legacy DepthCamera model.
TIER1_CAMERA = dict(n_az=16, n_el=8, hfov_deg=87.0, vfov_deg=58.0, mount_pitch_deg=-15.0, max_range=5.0,
                    min_range=0.28, sigma_base=0.005, sigma_z2=0.004, hole_prob=0.03)


def tier1_rig_config() -> SensorRigConfig:
    return SensorRigConfig()


def tier1_range_rig(noise: bool = True) -> RangeRig:
    """The range sensors exactly as the Tier-1 local-nav task simulates them (policy sensors of the rig)."""
    return RangeRig(tier1_rig_config(), noise=noise)


def tier1_depth_camera_config() -> DepthCameraConfig:
    """LEGACY (pre-ADR 0010): the old single forward depth camera (x500_d435 ablation) as a DepthCamera config.
    Sensing for the policy now comes from `tier1_range_rig()`."""
    from types import SimpleNamespace
    c = SimpleNamespace(**TIER1_CAMERA)
    return DepthCameraConfig(n_az=c.n_az, n_el=c.n_el, hfov_deg=c.hfov_deg, vfov_deg=c.vfov_deg,
                             mount_pitch_deg=c.mount_pitch_deg, min_range=c.min_range, max_range=c.max_range,
                             sigma_base=c.sigma_base, sigma_z2=c.sigma_z2, hole_prob=c.hole_prob, hole_prob_far=0.0)


def pack_depth(depth: DepthPoints | list[DepthPoints], sensor_names: list[str] | None = None) -> bytes:
    """One cloud or one rig frame (list of per-sensor DepthPoints) -> PointCloud2 payload."""
    frames = depth if isinstance(depth, (list, tuple)) else [depth]
    names = sensor_names if sensor_names is not None else [s.name for s in tier1_rig_config().sensors]
    parts = []
    for d in frames:
        pts = np.asarray(d.points, dtype=np.float32).reshape(-1, 3)
        n = len(pts)
        arr = np.empty((n, len(FIELDS)), dtype="<f4")
        arr[:, 0:3] = pts
        arr[:, 3] = np.asarray(d.hit, dtype=np.float32).reshape(-1)
        arr[:, 4:7] = np.asarray(d.origin, dtype=np.float32)[None]
        arr[:, 7] = names.index(d.sensor) if d.sensor in names else -1
        arr[:, 8] = np.asarray(d.zone, dtype=np.float32) if d.zone is not None else -1
        rot = np.eye(3) if d.rotation is None else np.asarray(d.rotation)
        arr[:, 9:18] = np.asarray(rot, dtype=np.float32).reshape(1, 9)
        parts.append(arr)
    arr = np.concatenate(parts) if parts else np.empty((0, len(FIELDS)), dtype="<f4")
    return arr.tobytes()


def unpack_depth_frames(data: bytes, stamp: float, sensor_names: list[str] | None = None) -> list[DepthPoints]:
    """PointCloud2 payload -> per-sensor DepthPoints (sensor, rotation, zone restored)."""
    names = sensor_names if sensor_names is not None else [s.name for s in tier1_rig_config().sensors]
    arr = np.frombuffer(bytes(data), dtype="<f4").reshape(-1, len(FIELDS)).astype(float)
    out = []
    sid = np.round(arr[:, 7]).astype(int)
    for k in dict.fromkeys(sid.tolist()):            # keep first-seen order
        a = arr[sid == k]
        known = 0 <= k < len(names)
        out.append(DepthPoints(stamp=stamp, origin=a[0, 4:7].copy(), points=a[:, 0:3].copy(), hit=a[:, 3] > 0.5,
                               sensor=names[k] if known else None,
                               rotation=a[0, 9:18].reshape(3, 3).copy() if known else None,
                               zone=np.round(a[:, 8]).astype(np.int64) if known else None))
    return out


def unpack_depth(data: bytes, stamp: float, origin_fallback=None) -> DepthPoints:
    """PointCloud2 payload -> one merged cloud (origin = first point's sensor origin)."""
    frames = unpack_depth_frames(data, stamp)
    if not frames:
        return DepthPoints(stamp=stamp, origin=np.asarray(origin_fallback if origin_fallback is not None
                                                          else np.zeros(3), dtype=float),
                           points=np.zeros((0, 3)), hit=np.zeros(0, dtype=bool))
    if len(frames) == 1:
        return frames[0]
    return merge_depth_points(frames)


def shift_depth(depth: DepthPoints | list[DepthPoints], offset):
    """Translate a cloud or rig frame (scene frame -> PX4 local frame: subtract the EKF origin in scene
    coordinates). Sensor name, rotation and zones are kept."""
    if isinstance(depth, (list, tuple)):
        return [shift_depth(d, offset) for d in depth]
    o = np.asarray(offset, dtype=float)
    return DepthPoints(stamp=depth.stamp, origin=np.asarray(depth.origin, dtype=float) - o,
                       points=np.asarray(depth.points, dtype=float) - o, hit=np.asarray(depth.hit),
                       sensor=depth.sensor, rotation=depth.rotation, zone=depth.zone)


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
