"""Model-based PX4 gain tuning on the Tier-1 PX4-like model (ADR 0009), inner loop first, like PX4's
multicopter PID tuning guide (rate -> attitude -> velocity), but on the airframe estimates instead of
flight logs:

    python -m tools.tune_px4_gains --airframe aos7 [--stage all|rate|att|vel|yaw|check] [--threads 4]

Every stage evaluates a grid of candidates *in one batched PX4LikeQuad* (one env per candidate, per-env
gain tensors) with motor lag, the ESC map and the PX4-internal actuator latency of the nominal model, and
scores step responses:
  rate : roll/pitch-rate step 2 rad/s from hover (P, D; I = P scaled like PX4's defaults)
  att  : 0.2 rad roll step through the attitude + rate loops (MC_ROLL_P)
  vel  : vx 1 m/s, vz 0.5 m/s velocity steps through the whole cascade (MPC_*_VEL_*_ACC)
  yaw  : 1 rad yaw step (MC_YAW_P, MC_YAWRATE_P/I)
  check: the chosen gains (airframe.aos7_gains) on 64 randomised vehicles (mass, inertia, motor lag,
         hover-thrust error, setpoint delay; VehicleRandomization) - worst-case overshoot/rise.
Targets: rate/attitude overshoot <= 10 %, no oscillation; vx rise (10-90 %) 0.3-0.6 s, overshoot <= 15 %;
yaw overshoot <= 10 %. Prints the best candidates per stage; writes runs/sysid/tune_<airframe>.json.
The chosen values are copied (rounded) into airframe.AOS7_GAINS and configs/px4/airframes/22002_dn_aos7.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from dn_sim.vehicle.airframe import VehicleConfig, aos7_evo, aos7_gains, vehicle_x500
from dn_sim.vehicle.px4_like import PX4LikeQuad
from dn_sim.vehicle.sysid import step_metrics
from dn_sim.vehicle.torch_math import quat_from_axis_angle, yaw_of


def make_model(vc: VehicleConfig, cands: list[dict], randomized: bool = False, seed: int = 0) -> PX4LikeQuad:
    vc = copy.deepcopy(vc)
    vc.randomization.enabled = randomized
    vc.command_delay_s = 0.0
    m = PX4LikeQuad(vc, len(cands), seed=seed)
    g = vc.gains
    yw = m.yaw_w

    def col(key, default):
        return torch.tensor([c.get(key, default) for c in cands], dtype=m.dtype)

    m.kp_rate = torch.stack([col("rate_rp_p", g.rate_rp_p)] * 2 + [col("rate_yaw_p", g.rate_yaw_p)], 1)
    m.ki_rate = torch.stack([col("rate_rp_i", g.rate_rp_i)] * 2 + [col("rate_yaw_i", g.rate_yaw_i)], 1)
    m.kd_rate = torch.stack([col("rate_rp_d", g.rate_rp_d)] * 2 + [col("rate_yaw_d", g.rate_yaw_d)], 1)
    m.kp_att = torch.stack([col("att_roll_p", g.att_roll_p)] * 2 + [col("att_yaw_p", g.att_yaw_p) / yw], 1)
    m.kp_vel = torch.stack([col("vel_xy_p", g.vel_xy_p)] * 2 + [col("vel_z_p", g.vel_z_p)], 1)
    m.ki_vel = torch.stack([col("vel_xy_i", g.vel_xy_i)] * 2 + [col("vel_z_i", g.vel_z_i)], 1)
    m.kd_vel = torch.stack([col("vel_xy_d", g.vel_xy_d)] * 2 + [col("vel_z_d", g.vel_z_d)], 1)
    return m


def _inner_substep(m: PX4LikeQuad, att: bool):
    if att:
        m._attitude_loop()
    torque = m._rate_loop()
    f = m._allocate(m.thrust_n_sp, torque)
    if m.act_delay_steps > 0:
        m.act_buf[m.act_idx] = f
        m.act_idx = (m.act_idx + 1) % (m.act_delay_steps + 1)
        f = m.act_buf[m.act_idx].clone()
    m._integrate(*m._motor_wrench(f))


def inner_step(m: PX4LikeQuad, kind: str, amp: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """kind 'rate' (roll-rate setpoint step, rad/s) or 'att' (roll attitude step, rad). Returns t, y (n, T)."""
    n = m.n
    m.reset(torch.arange(n), pos=torch.tensor([[0.0, 0.0, 50.0]] * n), resample=False)
    q_sp = quat_from_axis_angle(torch.tensor([[amp, 0.0, 0.0]] * n))
    ts, ys = [], []
    for k in range(int(round(duration / m.dt))):
        if kind == "rate":
            m.rate_sp = torch.zeros(n, 3)
            m.rate_sp[:, 0] = amp
            _inner_substep(m, att=False)
            ys.append(m.omega[:, 0].clone())
        else:
            m.q_sp = q_sp
            _inner_substep(m, att=True)
            w, x = m.quat[:, 0], m.quat[:, 1]
            ys.append(2 * torch.atan2(x, w))
        ts.append((k + 1) * m.dt)
    return np.array(ts), torch.stack(ys, 1).numpy()


def outer_step(m: PX4LikeQuad, axis: str, amp: float, duration: float, dt: float = 0.02):
    n = m.n
    m.reset(torch.arange(n), pos=torch.tensor([[0.0, 0.0, 20.0]] * n), resample=False)
    vel = torch.zeros(n, 3)
    yaw = torch.full((n,), float("nan"))
    if axis == "yaw":
        yaw = torch.full((n,), float(amp))
    else:
        vel[:, {"vx": 0, "vy": 1, "vz": 2}[axis]] = amp
    ts, ys, tilt = [], [], []
    for k in range(int(round(duration / dt))):
        m.step(vel, yaw, torch.zeros(n), dt)
        ts.append((k + 1) * dt)
        ys.append(yaw_of(m.quat).clone() if axis == "yaw" else m.vel[:, {"vx": 0, "vy": 1, "vz": 2}[axis]].clone())
        tilt.append(torch.acos((1 - 2 * (m.quat[:, 1] ** 2 + m.quat[:, 2] ** 2)).clamp(-1, 1)))
    y = torch.stack(ys, 1).numpy()
    if axis == "yaw":
        y = np.unwrap(y, axis=1)
    return np.array(ts), y, np.degrees(torch.stack(tilt, 1).max(1).values.numpy())


def oscillation(t: np.ndarray, y: np.ndarray, amp: float) -> int:
    """Number of crossings of the setpoint after the first one (0-1 = well damped)."""
    e = np.sign(y / amp - 1.0)
    return max(0, int((np.diff(e) != 0).sum()) - 1)


def score_traces(t, ys, amp) -> list[dict]:
    out = []
    for y in ys:
        sm = step_metrics(t, y, amp)
        out.append({"rise": sm.rise_time, "overshoot": sm.overshoot, "settle": sm.settling_time,
                    "sse": sm.steady_state_error, "osc": oscillation(t, y, amp)})
    return out


def _fmt(c, s):
    return " ".join(f"{k}={v:g}" for k, v in c.items()) + " | " + " ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items())


def grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


VC: VehicleConfig | None = None


def worst_case(cands, run, robust: int) -> list[dict]:
    """Evaluate every candidate on `robust` randomised vehicles (0 = nominal only); keep the worst score."""
    if robust <= 0:
        return run(make_model(VC, cands))
    s = run(make_model(VC, [c for c in cands for _ in range(robust)], randomized=True))
    out = []
    for i in range(len(cands)):
        grp = s[i * robust:(i + 1) * robust]
        out.append({k: max(g[k] for g in grp) for k in grp[0]})
    return out


def stage_rate(vc, robust: int = 0):
    cands = grid(rate_rp_p=[0.015, 0.02, 0.025, 0.03, 0.04, 0.05],
                 rate_rp_d=[0.0, 0.0003, 0.0006, 0.0008, 0.001, 0.0015])
    for c in cands:
        c["rate_rp_i"] = round(c["rate_rp_p"] * 0.2 / 0.15, 4)          # PX4 default I/P ratio

    def run(m):
        t, y = inner_step(m, "rate", 2.0, 0.6)
        return score_traces(t, y, 2.0)
    return cands, worst_case(cands, run, robust)


def stage_att(vc, base: dict, robust: int = 0):
    cands = [dict(base, att_roll_p=p) for p in (3, 4, 5, 6, 6.5, 7, 8, 9, 10, 12)]

    def run(m):
        t, y = inner_step(m, "att", 0.2, 1.5)
        return score_traces(t, y, 0.2)
    return cands, worst_case(cands, run, robust)


def stage_vel(vc, base: dict):
    cands = [dict(base, vel_xy_p=p, vel_xy_i=i, vel_xy_d=d)
             for p, i, d in itertools.product([1.8, 2.5, 3.0, 3.5, 4.0, 5.0], [0.2, 0.4, 0.8, 1.2],
                                              [0.0, 0.1, 0.2, 0.3])]
    m = make_model(vc, cands)
    t, y, tilt = outer_step(m, "vx", 1.0, 4.0)
    s = score_traces(t, y, 1.0)
    for d, tl in zip(s, tilt):
        d["tilt"] = float(tl)
    candz = [dict(base, vel_z_p=p, vel_z_i=i) for p, i in itertools.product([3, 4, 5, 6, 8], [1.0, 2.0, 3.0])]
    tz, yz, _ = outer_step(make_model(vc, candz), "vz", 0.5, 3.0)
    return cands, s, candz, score_traces(tz, yz, 0.5)


def stage_yaw(vc, base: dict):
    cands = [dict(base, att_yaw_p=p, rate_yaw_p=rp, rate_yaw_i=rp / 2)
             for p, rp in itertools.product([1.5, 2.0, 2.8, 3.5, 4.0], [0.1, 0.15, 0.2, 0.3])]
    t, y, _ = outer_step(make_model(vc, cands), "yaw", 1.0, 3.0)
    return cands, score_traces(t, y, 1.0)


def check(vc, n: int = 64, seed: int = 0):
    g = vc.gains.__dict__
    res = {}
    for axis, amp in (("vx", 1.0), ("vy", 1.0), ("vz", 0.5), ("yaw", 1.0)):
        m = make_model(vc, [dict(g)] * n, randomized=True, seed=seed)
        t, y, tilt = outer_step(m, axis, amp, 4.0)
        s = score_traces(t, y, amp)
        res[axis] = {"rise_max": max(d["rise"] for d in s), "rise_min": min(d["rise"] for d in s),
                     "overshoot_max": max(d["overshoot"] for d in s), "osc_max": max(d["osc"] for d in s),
                     "sse_max": max(d["sse"] for d in s), "tilt_max": float(tilt.max())}
    for kind, amp, dur in (("rate", 2.0, 0.5), ("att", 0.2, 1.5)):
        m = make_model(vc, [dict(g)] * n, randomized=True, seed=seed)
        t, y = inner_step(m, kind, amp, dur)
        s = score_traces(t, y, amp)
        res[kind] = {"rise_max": max(d["rise"] for d in s), "overshoot_max": max(d["overshoot"] for d in s),
                     "osc_max": max(d["osc"] for d in s)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--airframe", choices=["aos7", "x500"], default="aos7")
    ap.add_argument("--stage", choices=["all", "rate", "att", "vel", "yaw", "check"], default="all")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--base", default="{}", help="JSON dict of gains fixed for the later stages")
    ap.add_argument("--robust", type=int, default=0, help="rate/att: worst case over N randomised vehicles")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    global VC
    vc = VehicleConfig(airframe=aos7_evo(), gains=aos7_gains()) if args.airframe == "aos7" else vehicle_x500()
    VC = vc
    base = json.loads(args.base)
    report = {"airframe": args.airframe, "base": base}

    def show(name, cands, scores, key):
        order = sorted(range(len(cands)), key=lambda i: key(scores[i]))
        print(f"--- {name} (best first)")
        for i in order[:12]:
            print("  ", _fmt(cands[i], scores[i]))
        report[name] = [{"cand": c, "score": s} for c, s in zip(cands, scores)]

    def inner_key(s):        # fast, no overshoot beyond 10 %, no ringing
        return (s["osc"] > 1) + (s["overshoot"] > 0.10) * 2 + s["rise"] * 10 + max(0.0, s["overshoot"]) * 3

    if args.stage in ("all", "rate"):
        c, s = stage_rate(vc, args.robust)
        show("rate", c, s, inner_key)
    if args.stage in ("all", "att"):
        c, s = stage_att(vc, base, args.robust)
        show("att", c, s, inner_key)
    if args.stage in ("all", "vel"):
        c, s, cz, sz = stage_vel(vc, base)
        show("vel_xy", c, s, lambda d: (d["overshoot"] > 0.15) * 5 + (d["osc"] > 1) * 2
             + abs(d["rise"] - 0.45) + d["overshoot"] + d["sse"] * 3)
        show("vel_z", cz, sz, lambda d: (d["overshoot"] > 0.15) * 5 + (d["osc"] > 1) * 2 + d["rise"]
             + d["overshoot"] + d["sse"] * 3)
    if args.stage in ("all", "yaw"):
        c, s = stage_yaw(vc, base)
        show("yaw", c, s, lambda d: (d["overshoot"] > 0.10) * 5 + (d["osc"] > 1) * 2 + d["rise"] + d["overshoot"])
    if args.stage in ("all", "check"):
        r = check(vc)
        report["check"] = r
        print("--- check (chosen gains, 64 randomised vehicles, worst case)")
        for k, v in r.items():
            print("  ", k, {a: round(b, 3) for a, b in v.items()})
    out = Path(os.environ.get("DN_RUNS_DIR", "runs")) / "sysid" / f"tune_{args.airframe}_{args.stage}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    print("written", out)


if __name__ == "__main__":
    main()
