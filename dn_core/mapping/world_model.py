"""WorldModel: occupancy + coverage + object belief, updated from sensor messages only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints, Detection
from dn_core.mapping.belief import BeliefConfig, ObjectBeliefMap
from dn_core.mapping.coverage import CoverageConfig, CoverageMap
from dn_core.mapping.occupancy import OccupancyConfig, SlabOccupancyMap
from dn_core.planning.envelope import FlightEnvelope


@dataclass
class WorldModelConfig:
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)
    coverage: CoverageConfig = field(default_factory=CoverageConfig)
    belief: BeliefConfig = field(default_factory=BeliefConfig)


class WorldModel:
    def __init__(self, bounds: tuple[float, float, float, float], envelope: FlightEnvelope,
                 cfg: WorldModelConfig | None = None):
        self.cfg = cfg or WorldModelConfig()
        self.envelope = envelope
        x0, y0, x1, y1 = bounds
        self.occ = SlabOccupancyMap(GridSpec.from_bounds(x0, y0, x1, y1, self.cfg.occupancy.resolution),
                                    envelope, self.cfg.occupancy)
        self.coverage = CoverageMap(GridSpec.from_bounds(x0, y0, x1, y1, self.cfg.coverage.resolution),
                                    self.cfg.coverage)
        self.belief = ObjectBeliefMap(self.cfg.belief)

    @classmethod
    def around(cls, center_xy, half_extent: float, envelope: FlightEnvelope,
               cfg: WorldModelConfig | None = None) -> WorldModel:
        """Map centred on the take-off point. The drone does not know the building's size, so the map
        bounds must not come from the scene (that would be privileged information)."""
        cx, cy = float(center_xy[0]), float(center_xy[1])
        return cls((cx - half_extent, cy - half_extent, cx + half_extent, cy + half_extent), envelope, cfg)

    def integrate(self, depth: DepthPoints | None, cam_rot: np.ndarray, detections: list[Detection],
                  det_cam_pos: np.ndarray | None = None, det_cam_rot: np.ndarray | None = None) -> dict:
        info = {"new_known": 0, "new_seen": 0, "confirmed": []}
        if depth is not None:
            info["new_known"] = self.occ.update(depth)
            info["new_seen"] = self.coverage.update(depth, cam_rot)
        if det_cam_pos is not None:
            info["confirmed"] = self.belief.update(detections, det_cam_pos,
                                                   cam_rot if det_cam_rot is None else det_cam_rot, depth)
        return info
