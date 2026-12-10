"""Range-sensor rig of the drone (ADR 0008): one place that says which range sensors exist, where they
point and how they behave. Used by the Tier-1 local-nav env (torch ray cast), the numpy depth model
(Tier 2 / demo) and, later, the real sensor drivers. Body frame FLU; yaw 0 = forward, +90 = left;
pitch < 0 = looking down. Each sensor returns per-zone distances along `n_el x n_az` zone-centre rays.

Default = the AOS 7 EVO indoor build:
  front  Arducam ToF camera (Pi, 240x180 px; ~70 deg diagonal FOV, 2 m / 4 m modes) - modelled as 16x12
         zones (the policy bins to a coarse 360 deg range map anyway)
  left / right / back  ST VL53L5CX multizone ToF, 8x8 zones, 45 x 45 deg, ~4 m indoors (dark), less in
         bright light
  up     Benewake TF-Luna single-point lidar, 2 deg beam, 0.2-8 m
  down   MTF-01 optical flow + range (range part: single point, ~0.02-8 m); flow is used by PX4's EKF2,
         not by the local policy
Numbers are datasheet-level and uncalibrated - calibrate on the real sensors (ADR 0008).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dn_core.interfaces import DepthPoints


@dataclass
class RangeSensorSpec:
    name: str
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    hfov_deg: float = 45.0
    vfov_deg: float = 45.0
    n_az: int = 8
    n_el: int = 8
    min_range: float = 0.05
    max_range: float = 4.0
    sigma_base: float = 0.01          # m
    sigma_rel: float = 0.01           # fraction of range
    hole_prob: float = 0.02           # per-zone dropout
    rate_hz: float = 15.0             # not simulated: every sensor returns a frame every 20 Hz control step
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)   # mount offset from the body centre (FLU, m)
    sigma_quad: float = 0.0           # m per m^2 (stereo-like error growth; 0 for ToF sensors)

    @property
    def n_zones(self) -> int:
        return self.n_az * self.n_el


def aos7_rig() -> list[RangeSensorSpec]:
    vl = dict(hfov_deg=45.0, vfov_deg=45.0, n_az=8, n_el=8, min_range=0.03, max_range=4.0,
              sigma_base=0.015, sigma_rel=0.02, hole_prob=0.03, rate_hz=15.0)
    return [
        RangeSensorSpec("front_tof", yaw_deg=0.0, pitch_deg=-10.0, hfov_deg=60.0, vfov_deg=45.0, n_az=16, n_el=12,
                        min_range=0.15, max_range=4.0, sigma_base=0.01, sigma_rel=0.01, hole_prob=0.03, rate_hz=30.0,
                        position=(0.09, 0.0, 0.0)),
        RangeSensorSpec("left_vl53", yaw_deg=90.0, position=(0.0, 0.06, 0.0), **vl),
        RangeSensorSpec("right_vl53", yaw_deg=-90.0, position=(0.0, -0.06, 0.0), **vl),
        RangeSensorSpec("back_vl53", yaw_deg=180.0, position=(-0.08, 0.0, 0.0), **vl),
        RangeSensorSpec("up_tfluna", pitch_deg=90.0, hfov_deg=2.0, vfov_deg=2.0, n_az=1, n_el=1, min_range=0.2,
                        max_range=8.0, sigma_base=0.02, sigma_rel=0.01, hole_prob=0.01, rate_hz=100.0),
        RangeSensorSpec("down_mtf01", pitch_deg=-90.0, hfov_deg=6.0, vfov_deg=6.0, n_az=1, n_el=1, min_range=0.02,
                        max_range=8.0, sigma_base=0.02, sigma_rel=0.01, hole_prob=0.01, rate_hz=100.0),
    ]


def x500_d435_rig() -> list[RangeSensorSpec]:
    """The previous single-camera setup (D435-class depth, 87 x 58 deg, 15 deg down) - for ablations."""
    return [RangeSensorSpec("front_d435", yaw_deg=0.0, pitch_deg=-15.0, hfov_deg=87.0, vfov_deg=58.0, n_az=16,
                            n_el=8, min_range=0.28, max_range=5.0, sigma_base=0.005, sigma_rel=0.0, sigma_quad=0.004,
                            hole_prob=0.03, rate_hz=30.0)]


@dataclass
class SensorRigConfig:
    sensors: list[RangeSensorSpec] = field(default_factory=aos7_rig)
    for_local_nav: tuple[str, ...] = ("front_tof", "left_vl53", "right_vl53", "back_vl53")  # up/down: PX4 / height

    def selected(self, names: tuple[str, ...] | None = None) -> list[RangeSensorSpec]:
        names = self.for_local_nav if names is None else names
        return [s for s in self.sensors if s.name in names]

    def auxiliary(self) -> list[RangeSensorSpec]:
        """Sensors NOT used by the local policy (up/down single-point ranges: PX4 height / ceiling)."""
        return [s for s in self.sensors if s.name not in self.for_local_nav]

    def get(self, name: str) -> RangeSensorSpec:
        for s in self.sensors:
            if s.name == name:
                return s
        raise KeyError(name)


RIG_PRESETS = ("aos7", "x500_d435")


def rig_config(name: str) -> SensorRigConfig:
    """Named rigs: 'aos7' (default, ADR 0008) or 'x500_d435' (the previous single forward camera, ablation)."""
    if name == "aos7":
        return SensorRigConfig()
    if name == "x500_d435":
        return SensorRigConfig(sensors=x500_d435_rig(), for_local_nav=("front_d435",))
    raise ValueError(f"unknown rig preset {name!r} (known: {RIG_PRESETS})")


def mount_rotation(s: RangeSensorSpec) -> np.ndarray:
    """3x3 rotation sensor -> body (columns: sensor x/y/z axes in the body frame); sensor x = boresight."""
    p = math.radians(-s.pitch_deg)
    rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    y = math.radians(s.yaw_deg)
    ry = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return ry @ rp


def zone_dirs(s: RangeSensorSpec) -> np.ndarray:
    """(n_el*n_az, 3) zone-centre unit rays in the SENSOR frame, row-major (el from top, az from left)."""
    ha, hv = math.radians(s.hfov_deg) / 2, math.radians(s.vfov_deg) / 2
    az = np.array([0.0]) if s.n_az == 1 else ha - (np.arange(s.n_az) + 0.5) * (2 * ha / s.n_az)
    el = np.array([0.0]) if s.n_el == 1 else hv - (np.arange(s.n_el) + 0.5) * (2 * hv / s.n_el)
    ee, aa = np.meshgrid(el, az, indexing="ij")
    return np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], -1).reshape(-1, 3)


def zone_index(s: RangeSensorSpec, p_sensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zone of points given in the sensor frame (N,3): (index (N,) row-major, inside (N,) bool).
    A zone covers +- half its angular width around its centre ray (the zone-centre ray model)."""
    ha, hv = math.radians(s.hfov_deg) / 2, math.radians(s.vfov_deg) / 2
    az = np.arctan2(p_sensor[:, 1], p_sensor[:, 0])
    el = np.arctan2(p_sensor[:, 2], np.hypot(p_sensor[:, 0], p_sensor[:, 1]))
    ia = np.floor((ha - az) / (2 * ha / s.n_az)).astype(np.int64)
    ie = np.floor((hv - el) / (2 * hv / s.n_el)).astype(np.int64)
    inside = (p_sensor[:, 0] > 0) & (ia >= 0) & (ia < s.n_az) & (ie >= 0) & (ie < s.n_el)
    return np.clip(ie, 0, s.n_el - 1) * s.n_az + np.clip(ia, 0, s.n_az - 1), inside


def sensor_pose(s: RangeSensorSpec, position: np.ndarray, body_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World origin (3,) and rotation sensor -> world (3,3) of a sensor on a body at `position` with
    attitude `body_rot` (body -> world)."""
    origin = np.asarray(position, dtype=float) + body_rot @ np.asarray(s.position, dtype=float)
    return origin, body_rot @ mount_rotation(s)


def rig_rays(sensors: list[RangeSensorSpec]) -> dict[str, np.ndarray]:
    """Zone-centre ray directions in the body frame plus per-ray sensor properties.

    Returns dict with dirs (R,3), sensor (R,) int index, az/el (R,) angles in the sensor frame,
    min_range, max_range, sigma_base, sigma_rel, sigma_quad, hole_prob (R,), half_az/half_el (R,) zone
    half-widths, offset (R,3) mount position of the ray's sensor (body frame).
    Noise model of a return at range d: d + N(0, sigma_base + sigma_rel*d + sigma_quad*d^2); each zone drops
    out with hole_prob; returns below min_range are invalid; nothing beyond max_range."""
    out = {k: [] for k in ("dirs", "sensor", "az", "el", "min_range", "max_range", "sigma_base", "sigma_rel",
                           "sigma_quad", "hole_prob", "half_az", "half_el", "offset")}
    for i, s in enumerate(sensors):
        ha, hv = math.radians(s.hfov_deg) / 2, math.radians(s.vfov_deg) / 2
        # zone centres (not edges): n zones over the FOV
        d_s = zone_dirs(s)
        d = d_s @ mount_rotation(s).T
        n = len(d)
        out["dirs"].append(d)
        out["sensor"].append(np.full(n, i))
        out["az"].append(np.arctan2(d_s[:, 1], d_s[:, 0]))
        out["el"].append(np.arcsin(np.clip(d_s[:, 2], -1, 1)))
        out["offset"].append(np.tile(np.asarray(s.position, dtype=float), (n, 1)))
        for k, v in (("min_range", s.min_range), ("max_range", s.max_range), ("sigma_base", s.sigma_base),
                     ("sigma_rel", s.sigma_rel), ("sigma_quad", s.sigma_quad), ("hole_prob", s.hole_prob),
                     ("half_az", ha / max(1, s.n_az)), ("half_el", hv / max(1, s.n_el))):
            out[k].append(np.full(n, float(v)))
    return {k: np.concatenate(v) for k, v in out.items()}


def zones_to_depth_points(s: RangeSensorSpec, origin: np.ndarray, rot: np.ndarray, dist: np.ndarray, hit: np.ndarray,
                          valid_ray: np.ndarray, *, stamp: float) -> DepthPoints:
    """One sensor frame (per-zone range along the zone-centre rays) -> DepthPoints in the world frame.

    dist (Z,) measured range (anything for no-return zones), hit (Z,) surface return, valid_ray (Z,) False for
    dropped-out zones. Keeps surface returns >= min_range and no-return zones (hit False, point at max_range:
    free-space evidence), exactly the information the Tier-1 env uses for its memory and see-through clearing."""
    dist = np.asarray(dist, dtype=float)
    hit = np.asarray(hit, dtype=bool)
    valid_ray = np.asarray(valid_ray, dtype=bool)
    dirs = zone_dirs(s) @ np.asarray(rot, dtype=float).T
    keep = valid_ray & (~hit | (dist >= s.min_range))
    d = np.where(hit, dist, s.max_range)
    pts = np.asarray(origin, dtype=float) + dirs * d[:, None]
    return DepthPoints(stamp=stamp, origin=np.asarray(origin, dtype=float).copy(), points=pts[keep], hit=hit[keep],
                       sensor=s.name, rotation=np.asarray(rot, dtype=float).copy(), zone=np.nonzero(keep)[0])


def merge_depth_points(frames: list[DepthPoints]) -> DepthPoints:
    """All sensors of one rig frame as one cloud (origin = first sensor's; per-sensor info dropped) - for
    consumers that only need points (mapping, coverage)."""
    if not frames:
        raise ValueError("no frames")
    return DepthPoints(stamp=max(f.stamp for f in frames), origin=np.asarray(frames[0].origin, dtype=float).copy(),
                       points=np.concatenate([np.asarray(f.points, dtype=float).reshape(-1, 3) for f in frames]),
                       hit=np.concatenate([np.asarray(f.hit, dtype=bool).reshape(-1) for f in frames]))
