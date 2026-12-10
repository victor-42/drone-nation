"""Noisy ground-truth object detector (perception backend #1, PLAN §3.4).

Produces exactly the same `Detection` messages a YOLO backend will produce.
Occlusion-aware (3D line of sight through the height field), with recall that
drops with range and off-axis angle, false positives, 3D position noise that
grows with range, and a latency (applied by the env via `stamp`).

The default numbers are placeholders until they are calibrated against YOLO on
rendered frames (phase 4); `calibration_note` in the config makes that explicit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.interfaces import Detection
from dn_core.raycast import line_of_sight
from dn_sim.sensors.depth import camera_rotation


@dataclass
class DetectorConfig:
    # Detection stays EMULATED (noisy ground truth, ADR 0008/0010). On the first AOS 7 flights it runs REMOTELY:
    # an image is streamed over WiFi and the detector runs off-board on the ground PC. The image source on the
    # drone is still open, so the frustum stays the previous RGB camera's (assumption, unchanged numbers).
    hfov_deg: float = 69.0          # RGB camera FOV (D435-colour-like; AOS 7 image source still open)
    vfov_deg: float = 42.0
    mount_pitch_deg: float = -15.0
    max_range: float = 5.0
    recall_near: float = 0.95       # recall at close range, on-axis
    range_half: float = 3.5         # range where recall halves
    range_softness: float = 0.5
    edge_penalty: float = 0.3       # recall multiplier at the FOV edge (linear in off-axis fraction)
    min_visible_points: int = 1     # of 3 probe points (centre, top, side) that must be in LOS
    fp_rate: float = 0.02           # expected false positives per frame
    pos_sigma_base: float = 0.05
    pos_sigma_per_m: float = 0.04
    # ASSUMPTION (ADR 0010): remote detection = capture + encode + WiFi uplink + off-board inference + result
    # downlink ~0.3 s (was 0.1 s for on-board inference). Replace with the measured end-to-end latency.
    latency: float = 0.3            # s
    calibration_note: str = ("uncalibrated defaults; calibrate against YOLO (phase 4); latency 0.3 s = assumed "
                             "remote (WiFi + off-board) detection path, ADR 0010")


class NoisyGTDetector:
    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()

    def detection_probability(self, dist: np.ndarray, off_axis_frac: np.ndarray) -> np.ndarray:
        c = self.cfg
        p_range = 1.0 / (1.0 + np.exp((dist - c.range_half) / c.range_softness))
        p_range = p_range / (1.0 / (1.0 + math.exp((0.0 - c.range_half) / c.range_softness)))
        p_edge = 1.0 - (1.0 - c.edge_penalty) * np.clip(off_axis_frac, 0, 1)
        return np.clip(c.recall_near * p_range * p_edge, 0.0, 1.0)

    def in_fov(self, cam_pos, cam_rot, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (in_fov bool, distance, off-axis fraction in [0,1+]) for world points (N,3)."""
        c = self.cfg
        rel = (np.asarray(points, dtype=float) - cam_pos) @ cam_rot     # world -> camera frame
        dist = np.linalg.norm(rel, axis=1)
        az = np.arctan2(rel[:, 1], rel[:, 0])
        el = np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))
        ha, hv = math.radians(c.hfov_deg) / 2, math.radians(c.vfov_deg) / 2
        ok = (rel[:, 0] > 0) & (np.abs(az) <= ha) & (np.abs(el) <= hv) & (dist <= c.max_range)
        off = np.maximum(np.abs(az) / ha, np.abs(el) / hv)
        return ok, dist, off

    def _visible_fraction(self, scene, cam_pos, obj) -> float:
        """Share of 6 probe points on `obj` (centre + +-size*0.4 along each axis) with line of sight to
        `cam_pos` through the height field - the occlusion half of "in cone and not obstructed"."""
        probes = np.array([obj.position,
                           obj.position + [0, 0, obj.size * 0.4],
                           obj.position + [obj.size * 0.4, 0, 0],
                           obj.position + [0, obj.size * 0.4, 0],
                           obj.position - [obj.size * 0.4, 0, 0],
                           obj.position - [0, obj.size * 0.4, 0]])
        los = line_of_sight(scene.height, scene.spec, cam_pos, probes,
                            end_tolerance=min(0.15, obj.size / 2), ceiling=scene.ceiling)
        return float(los.mean())

    def detect(self, scene, cam_pos, yaw: float, *, stamp: float, rng: np.random.Generator,
               found_ids: set[int] | None = None, body_rot: np.ndarray | None = None) -> list[Detection]:
        c = self.cfg
        cam_pos = np.asarray(cam_pos, dtype=float)
        rot = camera_rotation(yaw, c.mount_pitch_deg, body_rot)
        dets: list[Detection] = []
        if scene.objects:
            centres = scene.object_positions()
            ok, dist, off = self.in_fov(cam_pos, rot, centres)
            for k in np.nonzero(ok)[0]:
                obj = scene.objects[k]
                vis_frac = self._visible_fraction(scene, cam_pos, obj)
                n_vis = round(vis_frac * 6)
                if n_vis < c.min_visible_points:
                    continue
                p = float(self.detection_probability(dist[k], off[k])) * (0.5 + 0.5 * vis_frac)
                if rng.random() > p:
                    continue
                sigma = c.pos_sigma_base + c.pos_sigma_per_m * dist[k]
                est = obj.position + rng.normal(0, sigma, size=3)
                conf = float(np.clip(p + rng.normal(0, 0.05), 0.05, 0.99))
                dets.append(Detection(stamp=stamp, class_name=obj.class_name, confidence=conf,
                                      position=est, position_cov=np.eye(3) * sigma ** 2, source="noisy_gt"))
        # false positives: on a random visible surface point in the frustum
        n_fp = rng.poisson(c.fp_rate)
        for _ in range(n_fp):
            az = rng.uniform(-1, 1) * math.radians(c.hfov_deg) / 2
            el = rng.uniform(-1, 1) * math.radians(c.vfov_deg) / 2
            d_cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            d_w = rot @ d_cam
            from dn_core.raycast import raymarch_heightfield
            dist_fp, hit = raymarch_heightfield(scene.height, scene.spec, cam_pos, d_w[None], c.max_range,
                                                ceiling=scene.ceiling)
            if not hit[0]:
                continue
            pos = cam_pos + d_w * float(dist_fp[0])
            dets.append(Detection(stamp=stamp, class_name=scene.objects[0].class_name if scene.objects else "object",
                                  confidence=float(rng.uniform(0.1, 0.6)), position=pos,
                                  position_cov=np.eye(3) * 0.04, source="noisy_gt_fp"))
        return dets

    def visible(self, scene, cam_pos, yaw: float, *, body_rot: np.ndarray | None = None,
               min_visible_fraction: float = 0.5) -> list[dict]:
        """Deterministic "can a modern CV detector plausibly see this" check for every object in `scene`:
        in the camera's cone and range (`in_fov`) AND at least `min_visible_fraction` of it unobstructed
        (line of sight through the height field) - the same cone/range/occlusion geometry `detect()` uses,
        without its probabilistic recall/position-noise/false-positive model (no RNG, no `stamp`/latency).
        Ground truth only (needs the true object positions): used by the sim side only (e.g.
        dn_ros.nodes.sim_depth_node), never by the deployable autonomy, which only ever sees the resulting
        Detection messages. Returns one dict per `scene.objects`, in order."""
        c = self.cfg
        cam_pos = np.asarray(cam_pos, dtype=float)
        rot = camera_rotation(yaw, c.mount_pitch_deg, body_rot)
        out = []
        if not scene.objects:
            return out
        ok, dist, _off = self.in_fov(cam_pos, rot, scene.object_positions())
        for k, obj in enumerate(scene.objects):
            vis_frac = self._visible_fraction(scene, cam_pos, obj) if ok[k] else 0.0
            out.append({"index": k, "object_id": obj.id, "class_name": obj.class_name,
                       "visible": bool(ok[k] and vis_frac >= min_visible_fraction),
                       "visible_fraction": round(vis_frac, 3), "dist": round(float(dist[k]), 3)})
        return out
