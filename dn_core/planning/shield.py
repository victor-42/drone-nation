"""Velocity safety shield (PLAN §3.2): a CBF-style QP on the commanded velocity.

For every obstacle direction u_i (unit, from the drone towards the obstacle) at
distance r_i we require the approach speed to satisfy a discrete-time barrier
condition
        u_i . v  <=  gamma * (r_i - d_safe)            (h = r - d_safe >= 0)
and solve   min ||v - v_des||^2  s.t.  A v <= b,  ||v_xy|| <= v_max
with Hildreth's dual coordinate ascent (exact for this QP, no solver dependency,
fixed iteration budget -> bounded latency on the companion computer).

The shield is independent of learning (principle 6) and its intervention rate
is a logged health metric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dn_core.interfaces import RangeMap


@dataclass
class ShieldConfig:
    d_safe: float = 0.32         # m between drone centre and obstacle surface (AOS 7 EVO radius 0.24 + margin);
                                 # must stay <= the planner inflation radius, or planned corridors are infeasible
    gamma: float = 1.5           # 1/s barrier rate
    max_constraints: int = 24    # closest bins only
    max_abs_elevation_deg: float = 16.0   # only near-horizontal bins constrain horizontal motion
    iters: int = 80
    tol: float = 1e-4
    v_max_xy: float = 2.0
    v_max_z: float = 0.8
    intervention_eps: float = 0.05
    infeasible_tol: float = 0.05  # residual violation (m/s) above which the QP counts as infeasible


@dataclass
class ShieldResult:
    velocity: np.ndarray
    intervened: bool
    n_active: int
    min_range: float
    feasible: bool = True


def hildreth_qp(v_des: np.ndarray, A: np.ndarray, b: np.ndarray, iters: int = 60, tol: float = 1e-4) -> np.ndarray:
    """min ||v - v_des||^2 s.t. A v <= b (A: (m,n) rows need not be normalised)."""
    if len(A) == 0:
        return v_des.copy()
    lam = np.zeros(len(A))
    v = v_des.copy()
    norms = np.einsum("ij,ij->i", A, A) + 1e-12
    for _ in range(iters):
        max_change = 0.0
        for i in range(len(A)):
            # v = v_des - A^T lam ; update lam_i keeping lam >= 0
            viol = (A[i] @ v - b[i]) / norms[i]
            new = max(0.0, lam[i] + viol)
            d = new - lam[i]
            if d != 0.0:
                v = v - d * A[i]
                lam[i] = new
                max_change = max(max_change, abs(d))
        if max_change < tol:
            break
    return v


def _box_constraints(cfg: ShieldConfig) -> tuple[np.ndarray, np.ndarray]:
    """Speed limits as half-spaces (octagon in xy, interval in z), so clipping never undoes the QP."""
    ang = np.arange(8) * np.pi / 4
    A = np.stack([np.cos(ang), np.sin(ang), np.zeros(8)], axis=1)
    b = np.full(8, cfg.v_max_xy)
    A = np.vstack([A, [[0, 0, 1.0], [0, 0, -1.0]]])
    b = np.concatenate([b, [cfg.v_max_z, cfg.v_max_z]])
    return A, b


def constraints_from_range_map(rm: RangeMap, cfg: ShieldConfig) -> tuple[np.ndarray, np.ndarray, float]:
    """Horizontal half-spaces (heading frame) from near-horizontal occupied bins.

    Floor / ceiling returns in the outer elevation bins are ignored: for them the range along the ray
    is not the distance that matters, and treating them as walls throttles forward flight near the
    floor. Vertical safety comes from the altitude limits of the executive / geofence.
    """
    az_c = 0.5 * (rm.az_edges[:-1] + rm.az_edges[1:])
    el_c = 0.5 * (rm.el_edges[:-1] + rm.el_edges[1:])
    ee, aa = np.meshgrid(el_c, az_c, indexing="ij")
    horizontal = np.abs(ee) <= math.radians(cfg.max_abs_elevation_deg)
    occupied = rm.valid & (rm.ranges < rm.max_range - 1e-6) & horizontal
    if not occupied.any():
        return np.zeros((0, 3)), np.zeros(0), float(rm.max_range)
    r = rm.ranges[occupied] * np.cos(ee[occupied])          # horizontal distance to the return
    u = np.stack([np.cos(aa[occupied]), np.sin(aa[occupied]), np.zeros(occupied.sum())], axis=1)
    order = np.argsort(r)[:cfg.max_constraints]
    r, u = r[order], u[order]
    b = cfg.gamma * (r - cfg.d_safe)
    return u, b, float(r.min())


def shield_velocity(v_des_heading: np.ndarray, rm: RangeMap, cfg: ShieldConfig | None = None) -> ShieldResult:
    cfg = cfg or ShieldConfig()
    v_des = np.asarray(v_des_heading, dtype=float).copy()
    sp = math.hypot(v_des[0], v_des[1])
    if sp > cfg.v_max_xy:
        v_des[:2] *= cfg.v_max_xy / sp
    v_des[2] = float(np.clip(v_des[2], -cfg.v_max_z, cfg.v_max_z))
    v_ref = v_des.copy()            # speed limiting alone does not count as an intervention
    A_obs, b_obs, rmin = constraints_from_range_map(rm, cfg)
    A_box, b_box = _box_constraints(cfg)
    A = np.vstack([A_obs, A_box])
    b = np.concatenate([b_obs, b_box])
    v = hildreth_qp(v_des, A, b, cfg.iters, cfg.tol)
    violation = float(np.max(A @ v - b)) if len(A) else 0.0
    feasible = violation <= cfg.infeasible_tol
    if not feasible:
        # Already inside the margin on opposite sides (gap narrower than 2*d_safe): relax the violated
        # barriers to "do not approach" (b >= 0). Motion along the corridor stays possible, approaching
        # any obstacle does not. Only if even that fails, stop (never fail open).
        b_relaxed = np.concatenate([np.maximum(b_obs, 0.0), b_box])
        v = hildreth_qp(v_des, A, b_relaxed, cfg.iters, cfg.tol)
        if len(A) and float(np.max(A @ v - b_relaxed)) > cfg.infeasible_tol:
            v = np.zeros(3)
    n_active = int((A_obs @ v >= b_obs - 1e-3).sum()) if len(A_obs) else 0
    return ShieldResult(v, bool(np.linalg.norm(v - v_ref) > cfg.intervention_eps), n_active, rmin, feasible)
