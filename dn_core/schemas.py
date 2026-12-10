"""Versioned observation / action schemas (lesson §5: changing semantics breaks checkpoints).

A checkpoint stores the schema it was trained with (`as_dict()` + `fingerprint()`);
loading into a different schema fails loudly (dn_learning.infra.load_checkpoint).
Every producer of policy inputs (Isaac Lab task, CPU stand-in env, ROS node on
the drone) builds the observation from the *same* spec object.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class RangeMapSpec:
    n_az: int = 36                      # 10 deg sectors over 360 deg (heading frame, 0 = forward, CCW+)
    n_el: int = 4
    # elevation band = the vertical extent of the AOS 7 rig (ADR 0010): front ToF pitched -10 deg with 45 deg
    # vfov reaches down to -32.5 deg, the side/back VL53L5CX (+-22.5 deg) up to +22.5 deg. (v1: -30..+30 for
    # the D435 at -15 deg.)
    el_min_deg: float = -32.5
    el_max_deg: float = 22.5
    max_range: float = 5.0
    memory_s: float = 1.5               # how long past depth returns are kept (ego-motion compensated)

    def az_edges(self):
        return [-math.pi + 2 * math.pi * k / self.n_az for k in range(self.n_az + 1)]

    def el_edges(self):
        lo, hi = math.radians(self.el_min_deg), math.radians(self.el_max_deg)
        return [lo + (hi - lo) * k / self.n_el for k in range(self.n_el + 1)]


@dataclass(frozen=True)
class LocalNavSchema:
    name: str = "local_nav"
    version: int = 2                    # v2 (ADR 0010): range map filled by the 4-sensor AOS 7 rig (front ToF +
                                        # 3x VL53L5CX) instead of one forward camera; elevation band -32.5..22.5
    range_map: RangeMapSpec = field(default_factory=RangeMapSpec)
    history: int = 3                    # stacked range maps (current + 2 past)
    v_max_xy: float = 2.0               # m/s, action scale (PLAN §8 decision 3)
    v_max_z: float = 0.8
    subgoal_clip: float = 5.0           # m, sub-goal distance is clipped (local layer only)
    # proprio layout (order matters!)
    proprio_fields: tuple[str, ...] = (
        "vel_heading_x", "vel_heading_y", "vel_z",
        "gravity_body_x", "gravity_body_y", "gravity_body_z",
        "subgoal_heading_x", "subgoal_heading_y", "subgoal_dz", "subgoal_dist",
        "yaw_rate",
        "prev_action_vx", "prev_action_vy", "prev_action_vz",
    )
    action_fields: tuple[str, ...] = ("vx_heading", "vy_heading", "vz")

    @property
    def range_dim(self) -> int:
        return self.history * self.range_map.n_el * self.range_map.n_az

    @property
    def proprio_dim(self) -> int:
        return len(self.proprio_fields)

    @property
    def obs_dim(self) -> int:
        return self.range_dim + self.proprio_dim

    @property
    def action_dim(self) -> int:
        return len(self.action_fields)

    def as_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class SearchScorerSchema:
    name: str = "search_scorer"
    version: int = 2                    # v2: global feature 'known_fraction' -> 'known_area/200' (map bounds
                                        # no longer come from the scene)
    max_candidates: int = 32
    token_dim: int = 15                 # dn_core.planning.candidates.FEATURE_DIM
    global_dim: int = 6                 # dn_sim.tasks.search_abstract.GLOBAL_DIM

    def as_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


def local_nav_schema_from_dict(d: dict) -> LocalNavSchema:
    """Rebuild a LocalNavSchema stored in a checkpoint (tuples come back as lists from torch.save/yaml)."""
    d = dict(d)
    rm = RangeMapSpec(**d.pop("range_map"))
    for k in ("proprio_fields", "action_fields"):
        d[k] = tuple(d[k])
    return LocalNavSchema(range_map=rm, **d)
