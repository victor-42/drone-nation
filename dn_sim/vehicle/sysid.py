"""System identification helpers (PLAN §3.1 "SysID gate").

The same functions consume step-response logs from any tier:
  * Tier 1: `record_step_response(PX4LikeQuad ...)`
  * Tier 2: a PX4 SITL ulog / ROS bag converted to (t, setpoint, measured) arrays
and fit a first-order-plus-dead-time model per axis. The fitted parameters feed
`ReducedVelocityModel` and the randomisation ranges; the Tier1-vs-Tier2 gap is
a tracked number (`compare_fits`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class FOPDT:
    gain: float
    tau: float
    delay: float
    rmse: float

    def predict(self, t: np.ndarray, amplitude: float) -> np.ndarray:
        tt = np.clip(t - self.delay, 0.0, None)
        return amplitude * self.gain * (1.0 - np.exp(-tt / max(self.tau, 1e-6)))


def fit_fopdt(t: np.ndarray, y: np.ndarray, amplitude: float, y0: float = 0.0) -> FOPDT:
    """Fit y(t) - y0 = A*K*(1 - exp(-(t-d)/tau)) for t >= d."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float) - y0

    def resid(p):
        k, tau, d = p
        return FOPDT(k, tau, d, 0.0).predict(t, amplitude) - y

    res = least_squares(resid, x0=[1.0, 0.3, 0.05], bounds=([0.2, 0.01, 0.0], [2.0, 5.0, 1.0]))
    k, tau, d = res.x
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return FOPDT(float(k), float(tau), float(d), rmse)


@dataclass
class StepMetrics:
    rise_time: float          # 10% -> 90%
    overshoot: float          # fraction of the step
    settling_time: float      # within 5% band
    steady_state_error: float


def step_metrics(t: np.ndarray, y: np.ndarray, amplitude: float, y0: float = 0.0) -> StepMetrics:
    yn = (np.asarray(y) - y0) / amplitude
    t = np.asarray(t)

    def first_cross(level):
        idx = np.nonzero(yn >= level)[0]
        return float(t[idx[0]]) if len(idx) else float("inf")

    rise = first_cross(0.9) - first_cross(0.1)
    overshoot = float(max(0.0, yn.max() - 1.0))
    outside = np.nonzero(np.abs(yn - 1.0) > 0.05)[0]
    if len(outside) == 0:
        settling = 0.0
    elif outside[-1] == len(t) - 1:
        settling = float("inf")           # still outside the band at the end of the log
    else:
        settling = float(t[outside[-1] + 1])
    tail = yn[t >= t[-1] - 0.5]
    sse = float(abs(1.0 - tail.mean()))
    return StepMetrics(rise, overshoot, settling, sse)


def record_step_response(model, axis: str, amplitude: float, duration: float = 4.0, dt: float = 0.02,
                         start_z: float = 1.5):
    """Run a velocity (axis in vx, vy, vz) or yaw (axis='yaw', amplitude in rad) step on env 0 of a
    batched model (PX4LikeQuad or ReducedVelocityModel). Returns (t, y)."""
    import torch

    n = model.n
    ids = torch.arange(n)
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, start_z]] * n), resample=False)
    vel = torch.zeros(n, 3)
    yaw = torch.full((n,), float("nan"))
    if axis == "yaw":
        yaw = torch.full((n,), float(amplitude))
    else:
        vel[:, {"vx": 0, "vy": 1, "vz": 2}[axis]] = amplitude
    ts, ys = [], []
    steps = int(round(duration / dt))
    for k in range(steps):
        model.step(vel, yaw, torch.zeros(n), dt)
        ts.append((k + 1) * dt)
        if axis == "yaw":
            ys.append(float(model.yaw[0]))
        else:
            ys.append(float(model.vel[0, {"vx": 0, "vy": 1, "vz": 2}[axis]]))
    return np.array(ts), np.array(ys)


def compare_fits(tier1: dict[str, FOPDT], tier2: dict[str, FOPDT], tol_tau: float = 0.3,
                 tol_delay: float = 0.03) -> dict:
    """Per-axis relative tau error and absolute delay error; `ok` is the phase-1 gate."""
    out = {}
    for axis in tier2:
        a, b = tier1[axis], tier2[axis]
        tau_err = abs(a.tau - b.tau) / max(b.tau, 1e-6)
        delay_err = abs(a.delay - b.delay)
        out[axis] = {"tier1": asdict(a), "tier2": asdict(b), "tau_rel_err": tau_err,
                     "delay_abs_err": delay_err, "ok": tau_err <= tol_tau and delay_err <= tol_delay}
    return out
