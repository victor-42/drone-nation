"""The flight envelope: which part of a 2.5D world matters for a drone at cruise height.

Shared by scene validation, mapping, global planning and the local-nav task so
that "free" means the same thing everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dn_core.planning.distance import clearance_map


@dataclass
class FlightEnvelope:
    cruise_z: float = 1.3            # m above floor
    robot_radius: float = 0.24       # horizontal radius incl. props (AOS 7 EVO: 146.5 mm + 3.5" prop; ADR 0008)
    safety_margin: float = 0.10      # extra horizontal margin for planning
    vertical_clearance: float = 0.35  # obstacles whose top is within this below cruise_z still count

    @property
    def obstacle_z(self) -> float:
        """Anything whose top is above this height blocks flight at cruise height."""
        return self.cruise_z - self.vertical_clearance

    @property
    def inflation_radius(self) -> float:
        return self.robot_radius + self.safety_margin

    def blocking(self, height: np.ndarray) -> np.ndarray:
        return height > self.obstacle_z

    def free_mask(self, height: np.ndarray, resolution: float) -> np.ndarray:
        """Cells where the drone centre may be at cruise height (inflated by radius + margin)."""
        return clearance_map(self.blocking(height), resolution) >= self.inflation_radius
