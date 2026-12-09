"""Simulated range-sensor rig on a 2.5D scene (numpy): the same sensor model as the Tier-1 local-nav env
(dn_sim.tasks.local_nav), for Tier 2 (Pegasus + PX4), the demo stack and tests (ADR 0010).

Every sensor of the rig (dn_core.sensor_rig) is ray-cast along its zone-centre rays from its own mount
position at the given pose; a zone returns the first surface (height field, floor, ceiling, walking people)
with noise N(0, sigma_base + sigma_rel*d + sigma_quad*d^2), drops out with `hole_prob`, is invalid below
`min_range` and returns nothing beyond `max_range`. The result is one `DepthPoints` per sensor (with
sensor name, rotation and zone index, so `LocalObstacleMemory.for_rig` clears exactly like the env) or
one merged cloud.

    rig = RangeRig()                                   # AOS 7: policy sensors (front ToF + 3x VL53L5CX)
    frames = rig.capture(scene, pos, yaw, stamp=t, rng=rng, body_rot=R, t=t)
    memory.insert_frame(frames)
    up_down = rig.capture_aux(scene, pos, yaw, rng=rng, body_rot=R)   # {'up_tfluna': m, 'down_mtf01': m}
"""
from __future__ import annotations

import math

import numpy as np

from dn_core.interfaces import DepthPoints
from dn_core.raycast import raymarch_heightfield
from dn_core.sensor_rig import (
    RangeSensorSpec,
    SensorRigConfig,
    merge_depth_points,
    rig_config,
    sensor_pose,
    zone_dirs,
    zones_to_depth_points,
)
from dn_sim.sensors.depth import _actor_solid_fn


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class RangeRig:
    def __init__(self, rig: SensorRigConfig | str | None = None, *, names: tuple[str, ...] | None = None,
                 noise: bool = True):
        self.rig = rig_config(rig) if isinstance(rig, str) else (rig or SensorRigConfig())
        self.sensors: list[RangeSensorSpec] = self.rig.selected(names)
        self.aux: list[RangeSensorSpec] = self.rig.auxiliary()
        self.noise = noise
        self._dirs = {s.name: zone_dirs(s) for s in self.rig.sensors}

    def measure(self, s: RangeSensorSpec, scene, position, body_rot: np.ndarray, *, rng: np.random.Generator | None,
                t: float | None = None) -> dict:
        """Raw zone measurement of one sensor: origin, rot (sensor->world), dist (Z,) (max_range where
        nothing was hit), hit (Z,), valid_ray (Z,) (False = dropout)."""
        origin, rot = sensor_pose(s, position, body_rot)
        dirs = self._dirs[s.name] @ rot.T
        extra = _actor_solid_fn(scene, t) if (t is not None and scene.dynamic_actors) else None
        dist, hit = raymarch_heightfield(scene.height, scene.spec, origin, dirs, s.max_range,
                                         ceiling=scene.ceiling, extra_solid=extra)
        dist = np.where(hit, dist, s.max_range)
        valid_ray = np.ones(len(dist), dtype=bool)
        if self.noise and rng is not None:
            sigma = s.sigma_base + s.sigma_rel * dist + s.sigma_quad * dist ** 2
            dist = np.where(hit, dist + rng.normal(0.0, 1.0, size=dist.shape) * sigma, dist)
            valid_ray = rng.random(len(dist)) >= s.hole_prob
        return {"origin": origin, "rot": rot, "dist": dist, "hit": hit, "valid_ray": valid_ray}

    def capture(self, scene, position, yaw: float, *, stamp: float = 0.0, rng: np.random.Generator | None = None,
                body_rot: np.ndarray | None = None, t: float | None = None) -> list[DepthPoints]:
        """One frame of every policy sensor (list of DepthPoints, rig order)."""
        R = yaw_rotation(yaw) if body_rot is None else np.asarray(body_rot, dtype=float)
        out = []
        for s in self.sensors:
            m = self.measure(s, scene, position, R, rng=rng, t=t)
            out.append(zones_to_depth_points(s, m["origin"], m["rot"], m["dist"], m["hit"], m["valid_ray"],
                                             stamp=stamp))
        return out

    def capture_merged(self, scene, position, yaw: float, **kw) -> DepthPoints:
        return merge_depth_points(self.capture(scene, position, yaw, **kw))

    def capture_aux(self, scene, position, yaw: float, *, rng: np.random.Generator | None = None,
                    body_rot: np.ndarray | None = None, t: float | None = None) -> dict[str, float]:
        """Up/down single-point ranges (NaN = no valid return) - PX4 height / ceiling, not policy input."""
        R = yaw_rotation(yaw) if body_rot is None else np.asarray(body_rot, dtype=float)
        out = {}
        for s in self.aux:
            m = self.measure(s, scene, position, R, rng=rng, t=t)
            d = m["dist"]
            ok = m["hit"] & m["valid_ray"] & (d >= s.min_range)
            out[s.name] = float(np.nanmin(np.where(ok, d, np.nan))) if ok.any() else float("nan")
        return out


__all__ = ["RangeRig", "yaw_rotation"]
