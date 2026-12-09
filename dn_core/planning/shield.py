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
    d_safe: float = 0.6          # m between drone centre and obstacle surface (radius + margin)
    gamma: float = 1.5           # 1/s barrier rate
    max_constraints: int = 24    # closest bins only
    iters: int = 60
    tol: float = 1e-4
    v_max_xy: float = 2.0
    v_max_z: float = 0.8
    intervention_eps: float = 0.05


@dataclass
class ShieldResult:
    velocity: np.ndarray
    intervened: bool
    n_active: int
    min_range: float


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


def constraints_from_range_map(rm: RangeMap, cfg: ShieldConfig) -> tuple[np.ndarray, np.ndarray, float]:
    """Half-spaces in the heading frame from the occupied bins of a range map."""
    az_c = 0.5 * (rm.az_edges[:-1] + rm.az_edges[1:])
    el_c = 0.5 * (rm.el_edges[:-1] + rm.el_edges[1:])
    ee, aa = np.meshgrid(el_c, az_c, indexing="ij")
    occupied = rm.valid & (rm.ranges < rm.max_range - 1e-6)
    if not occupied.any():
        return np.zeros((0, 3)), np.zeros(0), float(rm.max_range)
    r = rm.ranges[occupied]
    u = np.stack([np.cos(ee[occupied]) * np.cos(aa[occupied]), np.cos(ee[occupied]) * np.sin(aa[occupied]),
                  np.sin(ee[occupied])], axis=1)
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
    A, b, rmin = constraints_from_range_map(rm, cfg)
    v = hildreth_qp(v_des, A, b, cfg.iters, cfg.tol)
    sp = math.hypot(v[0], v[1])
    if sp > cfg.v_max_xy:
        v[:2] *= cfg.v_max_xy / sp
    v[2] = float(np.clip(v[2], -cfg.v_max_z, cfg.v_max_z))
    n_active = int((A @ v >= b - 1e-3).sum()) if len(A) else 0
    return ShieldResult(v, bool(np.linalg.norm(v - v_ref) > cfg.intervention_eps), n_active, rmin)
