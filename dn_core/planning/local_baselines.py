"""Classical local-navigation baselines the learned policy must beat (PLAN §3.2).

Both act on the same inputs as the policy: the heading-frame range map and the
sub-goal. Deployable on the drone (numpy only).
  * `straight_with_shield` - fly straight at the sub-goal, let the CBF shield stop/slide.
  * `vfh_plus`            - simplified VFH+: pick the free sector closest to the goal
                             direction, then shield it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.interfaces import RangeMap
from dn_core.planning.shield import ShieldConfig, shield_velocity


@dataclass
class VFHConfig:
    # a sector is blocked if any bin in it is closer than this. Kept at 1.5 m on purpose: on the AOS 7 rig +
    # 0.8-1.0 m doors, 0.6-0.8 m was worse on the same 256 test episodes (door routes -0.07..-0.14 success,
    # paired), see ADR 0010 "VFH+ clearance"; the shield, not VFH, has to squeeze through doors.
    clearance: float = 1.5
    widen: int = 1                  # also block +- this many neighbouring sectors (robot width)
    speed: float = 1.5
    slow_dist: float = 1.0          # slow down within this distance of the goal


def _goal_velocity(goal_h: np.ndarray, speed: float, slow_dist: float) -> np.ndarray:
    d = float(np.linalg.norm(goal_h))
    if d < 1e-6:
        return np.zeros(3)
    return goal_h / d * speed * min(1.0, d / slow_dist)


def straight_with_shield(rm: RangeMap, goal_h: np.ndarray, speed: float = 1.5,
                         shield: ShieldConfig | None = None) -> np.ndarray:
    v = _goal_velocity(np.asarray(goal_h, dtype=float), speed, 1.0)
    return shield_velocity(v, rm, shield).velocity


def vfh_plus(rm: RangeMap, goal_h: np.ndarray, cfg: VFHConfig | None = None,
             shield: ShieldConfig | None = None) -> np.ndarray:
    cfg = cfg or VFHConfig()
    goal_h = np.asarray(goal_h, dtype=float)
    n_az = rm.ranges.shape[1]
    sector_min = np.where(rm.valid, rm.ranges, rm.max_range).min(axis=0)
    blocked = sector_min < cfg.clearance
    if cfg.widen:
        b = blocked.copy()
        for k in range(1, cfg.widen + 1):
            b |= np.roll(blocked, k) | np.roll(blocked, -k)
        blocked = b
    az_c = 0.5 * (rm.az_edges[:-1] + rm.az_edges[1:])
    goal_az = math.atan2(goal_h[1], goal_h[0])
    d_goal = float(np.hypot(goal_h[0], goal_h[1]))
    goal_sector = int(np.clip((goal_az + math.pi) / (2 * math.pi) * n_az, 0, n_az - 1))
    if d_goal < sector_min[goal_sector] - 0.2:
        heading = goal_az                       # goal is closer than the obstacle in its direction
    elif blocked.all():
        heading = float(az_c[int(np.argmax(sector_min))])
    else:
        diff = np.abs((az_c - goal_az + math.pi) % (2 * math.pi) - math.pi)
        diff[blocked] = np.inf
        heading = float(az_c[int(np.argmin(diff))])
    speed = cfg.speed * min(1.0, d_goal / cfg.slow_dist)
    v = np.array([math.cos(heading) * speed, math.sin(heading) * speed,
                  float(np.clip(goal_h[2], -0.5, 0.5))])
    return shield_velocity(v, rm, shield).velocity
