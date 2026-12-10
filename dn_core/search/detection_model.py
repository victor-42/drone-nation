"""Detector model used by the onboard belief update (ADR 0012).

`DetectionModel` is the small interface between perception and the search belief:

    p_detect(dist, off_axis, visible_fraction) -> probability that a bear at that place is detected in
                                                  one frame (dist: m from the camera, off_axis: 0 on the
                                                  optical axis .. 1 at the FOV edge, visible_fraction:
                                                  share of the bear not occluded, 0..1)
    fp_rate                                    -> expected false positives per frame
    latency                                    -> s between exposure and the detection arriving

The abstract env and the real drone both use `LogisticDetectionModel` with parameters that describe the
detector (noisy GT now, YOLO later after calibration, PLAN §3.4). sim-v2 can feed a rendered
`visible_fraction`; the 2.5D env passes 1.0 for surfaces the depth camera actually hit.
Pure numpy; vectorised over arrays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DetectionModel(Protocol):
    fp_rate: float
    latency: float

    def p_detect(self, dist, off_axis, visible_fraction) -> np.ndarray: ...


@dataclass
class DetectionModelConfig:
    """Defaults mirror dn_sim.sensors.detector.DetectorConfig (noisy-GT backend) so the belief's
    likelihoods match the emulated detector; on hardware they come from the YOLO calibration."""
    recall_near: float = 0.95
    range_half: float = 3.5
    range_softness: float = 0.5
    edge_penalty: float = 0.3
    max_range: float = 5.0
    visibility_floor: float = 0.5      # p *= floor + (1 - floor) * visible_fraction
    fp_rate: float = 0.02
    latency: float = 0.3               # s; remote detector on first hardware (ADR 0008)
    hfov_deg: float = 69.0
    vfov_deg: float = 42.0
    mount_pitch_deg: float = -15.0


class LogisticDetectionModel:
    def __init__(self, cfg: DetectionModelConfig | None = None):
        self.cfg = cfg or DetectionModelConfig()
        c = self.cfg
        self.fp_rate = c.fp_rate
        self.latency = c.latency
        self._norm = 1.0 / (1.0 + math.exp((0.0 - c.range_half) / c.range_softness))

    def p_detect(self, dist, off_axis, visible_fraction=1.0) -> np.ndarray:
        c = self.cfg
        dist = np.asarray(dist, dtype=float)
        p_range = 1.0 / (1.0 + np.exp((dist - c.range_half) / c.range_softness)) / self._norm
        p_edge = 1.0 - (1.0 - c.edge_penalty) * np.clip(off_axis, 0.0, 1.0)
        vis = c.visibility_floor + (1.0 - c.visibility_floor) * np.clip(visible_fraction, 0.0, 1.0)
        p = c.recall_near * p_range * p_edge * vis
        p = np.where((dist <= c.max_range) & (np.asarray(visible_fraction) > 0), p, 0.0)
        return np.clip(p, 0.0, 1.0)

    def frustum(self, rel_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera-frame points (N,3) (x forward) -> (inside FOV and range, distance, off-axis fraction)."""
        c = self.cfg
        dist = np.linalg.norm(rel_cam, axis=-1)
        az = np.arctan2(rel_cam[..., 1], rel_cam[..., 0])
        el = np.arctan2(rel_cam[..., 2], np.hypot(rel_cam[..., 0], rel_cam[..., 1]))
        ha, hv = math.radians(c.hfov_deg) / 2, math.radians(c.vfov_deg) / 2
        ok = (rel_cam[..., 0] > 0) & (np.abs(az) <= ha) & (np.abs(el) <= hv) & (dist <= c.max_range)
        off = np.maximum(np.abs(az) / ha, np.abs(el) / hv)
        return ok, dist, off

    def lowest_depression(self, margin_deg: float = 2.0) -> float:
        """Depression angle (rad, positive = below horizontal) of the lower FOV edge."""
        return math.radians(-self.cfg.mount_pitch_deg + self.cfg.vfov_deg / 2 - margin_deg)

    def highest_depression(self) -> float:
        """Depression angle of the upper FOV edge (negative = the edge looks above the horizon)."""
        return math.radians(-self.cfg.mount_pitch_deg - self.cfg.vfov_deg / 2)
