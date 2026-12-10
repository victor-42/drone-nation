"""Sensor realism v2 for the range rig and the state estimate (sim-v2, ADR 0013).

All rates are ASSUMPTIONS at datasheet / literature level, to be replaced by measurements on the AOS 7
build (ADR 0008). They apply to the Tier-1 local-nav env (torch) and to the numpy rig model.

ToF failure modes (front Arducam ToF, VL53L5CX):
  * dark / low-albedo surfaces (sofas, TV board, piano): weak return -> zone dropout with probability
    `dark_dropout` beyond `dark_range` m (VL53L5CX: ranging on 5 % grey targets drops to ~1.5-2 m indoors);
  * reflective / specular surfaces (mirror wardrobe doors, TV screen, fridge, bathroom mirror): dropout
    `reflective_dropout` (specular return misses the receiver) and, with `reflective_ghost` probability, a
    ghost return 0.3-1.5 m BEHIND the surface (mirror image) - the dangerous case;
  * multipath near concave corners (within `corner_dist` of two perpendicular walls): the return is biased
    long by |N(0, corner_sigma_base + corner_sigma_rel * d)| with probability `corner_prob`.
VIO drift: the actor's pose estimate drifts as a random walk (position per axis sigma * sqrt(t), yaw), reset
at the episode start (the sub-goal is given in the drifted odometry frame at that moment); range points are
stored in the odometry frame, so old points become inconsistent with new ones as the drift moves.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SensorRealismConfig:
    enabled: bool = False
    dark_dropout: float = 0.5
    dark_range: float = 1.5
    reflective_dropout: float = 0.3
    reflective_ghost: float = 0.15
    ghost_extra: tuple[float, float] = (0.3, 1.5)
    corner_dist: float = 0.25
    corner_prob: float = 0.5
    corner_sigma_base: float = 0.03
    corner_sigma_rel: float = 0.03


@dataclass
class VioDriftConfig:
    enabled: bool = False
    pos_sigma: float = 0.02          # m / sqrt(s), per horizontal axis (VIO-class, ~1 % of a 4 m leg in 20 s)
    z_sigma: float = 0.01            # m / sqrt(s)
    yaw_sigma_deg: float = 0.3       # deg / sqrt(s)
