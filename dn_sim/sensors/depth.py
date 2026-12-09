"""Simulated depth camera on a 2.5D scene: ray grid + a stereo-like noise model.

The noise model follows what a D435-class stereo camera does (PLAN §3.2 "sim-to-real
for depth"): error std grows with z^2, invalid pixels (holes) grow with range
and grazing angle, nothing below `min_range`, plus a per-frame random dropout.
Real cameras produce the same `DepthPoints` from their depth image
(dn_core.perception.depth_to_points), so downstream code cannot tell the
difference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.interfaces import DepthPoints
from dn_core.raycast import raymarch_heightfield


@dataclass
class DepthCameraConfig:
    n_az: int = 32                 # ray columns (reduced resolution on purpose: we bin anyway)
    n_el: int = 12                 # ray rows
    hfov_deg: float = 87.0         # D435 depth FOV
    vfov_deg: float = 58.0
    mount_pitch_deg: float = -15.0  # negative = looking down
    min_range: float = 0.28
    max_range: float = 6.0
    # noise
    noise: bool = True
    sigma_base: float = 0.005      # m
    sigma_z2: float = 0.004        # m per m^2  (~1.6 cm at 2 m, ~10 cm at 5 m)
    hole_prob: float = 0.02        # base invalid-pixel probability
    hole_prob_far: float = 0.10    # extra at max range (linear in z / max_range)
    frame_dropout_prob: float = 0.0


def camera_ray_dirs(cfg: DepthCameraConfig) -> np.ndarray:
    """(n_el*n_az, 3) unit directions in the *camera* frame (x forward, y left, z up), row-major (el, az)."""
    az = np.linspace(math.radians(cfg.hfov_deg) / 2, -math.radians(cfg.hfov_deg) / 2, cfg.n_az)
    el = np.linspace(math.radians(cfg.vfov_deg) / 2, -math.radians(cfg.vfov_deg) / 2, cfg.n_el)
    ee, aa = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1)
    return d.reshape(-1, 3)


def camera_rotation(yaw: float, mount_pitch_deg: float, body_rot: np.ndarray | None = None) -> np.ndarray:
    """Rotation camera->world. If body_rot (3x3 body->world) is given it is used instead of yaw."""
    p = math.radians(-mount_pitch_deg)       # rotation about +y; positive pitch angle here tilts x down
    rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    if body_rot is None:
        c, s = math.cos(yaw), math.sin(yaw)
        body_rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return body_rot @ rp


class DepthCamera:
    def __init__(self, cfg: DepthCameraConfig | None = None):
        self.cfg = cfg or DepthCameraConfig()
        self._dirs_cam = camera_ray_dirs(self.cfg)

    def world_dirs(self, yaw: float, body_rot: np.ndarray | None = None) -> np.ndarray:
        return self._dirs_cam @ camera_rotation(yaw, self.cfg.mount_pitch_deg, body_rot).T

    def capture(self, scene, position, yaw: float, *, stamp: float = 0.0, rng: np.random.Generator | None = None,
                body_rot: np.ndarray | None = None, t: float | None = None) -> DepthPoints:
        """Ray-cast the scene (incl. dynamic actors at time t) and apply the noise model."""
        c = self.cfg
        dirs = self.world_dirs(yaw, body_rot)
        origin = np.asarray(position, dtype=float)
        extra = _actor_solid_fn(scene, t) if (t is not None and scene.dynamic_actors) else None
        dist, hit = raymarch_heightfield(scene.height, scene.spec, origin, dirs, c.max_range,
                                         ceiling=scene.ceiling, extra_solid=extra)
        valid = np.ones(len(dist), dtype=bool)
        if c.noise and rng is not None:
            sigma = c.sigma_base + c.sigma_z2 * dist ** 2
            dist = np.where(hit, dist + rng.normal(0.0, 1.0, size=dist.shape) * sigma, dist)
            p_hole = c.hole_prob + c.hole_prob_far * np.clip(dist / c.max_range, 0, 1)
            valid &= rng.random(len(dist)) >= p_hole
            if c.frame_dropout_prob > 0 and rng.random() < c.frame_dropout_prob:
                valid[:] = False
        valid &= dist >= c.min_range
        dist = np.clip(dist, 0.0, c.max_range)
        pts = origin + dirs * dist[:, None]
        return DepthPoints(stamp=stamp, origin=origin.copy(), points=pts[valid], hit=hit[valid])


def _actor_solid_fn(scene, t):
    actors = [(a.position(t), a.radius, a.height) for a in scene.dynamic_actors]

    def solid(pts):
        out = np.zeros(pts.shape[:-1], dtype=bool)
        for xy, r, h in actors:
            d2 = (pts[..., 0] - xy[0]) ** 2 + (pts[..., 1] - xy[1]) ** 2
            out |= (d2 < r * r) & (pts[..., 2] < h)
        return out

    return solid
