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
    rate_hz: float = 15.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)   # mount offset (FLU, m) - not yet used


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
                            n_el=8, min_range=0.28, max_range=5.0, sigma_base=0.005, sigma_rel=0.0, hole_prob=0.03)]


@dataclass
class SensorRigConfig:
    sensors: list[RangeSensorSpec] = field(default_factory=aos7_rig)
    for_local_nav: tuple[str, ...] = ("front_tof", "left_vl53", "right_vl53", "back_vl53")  # up/down: PX4 / height

    def selected(self, names: tuple[str, ...] | None = None) -> list[RangeSensorSpec]:
        names = self.for_local_nav if names is None else names
        return [s for s in self.sensors if s.name in names]


def rig_rays(sensors: list[RangeSensorSpec]) -> dict[str, np.ndarray]:
    """Zone-centre ray directions in the body frame plus per-ray sensor properties.

    Returns dict with dirs (R,3), sensor (R,) int index, az/el (R,) angles in the sensor frame,
    min_range, max_range, sigma_base, sigma_rel, hole_prob (R,), half_az/half_el (R,) zone half-widths."""
    out = {k: [] for k in ("dirs", "sensor", "az", "el", "min_range", "max_range", "sigma_base", "sigma_rel",
                           "hole_prob", "half_az", "half_el")}
    for i, s in enumerate(sensors):
        ha, hv = math.radians(s.hfov_deg) / 2, math.radians(s.vfov_deg) / 2
        # zone centres (not edges): n zones over the FOV
        az = np.array([0.0]) if s.n_az == 1 else ha - (np.arange(s.n_az) + 0.5) * (2 * ha / s.n_az)
        el = np.array([0.0]) if s.n_el == 1 else hv - (np.arange(s.n_el) + 0.5) * (2 * hv / s.n_el)
        ee, aa = np.meshgrid(el, az, indexing="ij")
        d = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], -1).reshape(-1, 3)
        p = math.radians(-s.pitch_deg)
        rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        y = math.radians(s.yaw_deg)
        ry = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        d = d @ (ry @ rp).T
        n = len(d)
        out["dirs"].append(d)
        out["sensor"].append(np.full(n, i))
        out["az"].append(aa.reshape(-1))
        out["el"].append(ee.reshape(-1))
        for k, v in (("min_range", s.min_range), ("max_range", s.max_range), ("sigma_base", s.sigma_base),
                     ("sigma_rel", s.sigma_rel), ("hole_prob", s.hole_prob),
                     ("half_az", ha / max(1, s.n_az)), ("half_el", hv / max(1, s.n_el))):
            out[k].append(np.full(n, float(v)))
    return {k: np.concatenate(v) for k, v in out.items()}
