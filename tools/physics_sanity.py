"""Physics sanity suite (lesson #2: check the physics before you train).

Scripted, non-learned checks on the Tier-1 vehicle model. Run before every
training job and in CI:

    python -m tools.physics_sanity                       # default vehicle (AOS 7 EVO + its PX4 tune)
    python -m tools.physics_sanity --randomized --n 16
    python -m tools.physics_sanity --airframe x500       # Tier-2 X500 + PX4 v1.14 default gains

Exit code 0 only if every check passes. Thresholds are deliberately loose
"is this physically plausible" bounds, not tuning targets; the tight
comparison against PX4 SITL is the sysID gate (dn_sim.vehicle.sysid.compare_fits).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass

import numpy as np
import torch

from dn_sim.vehicle.airframe import VehicleConfig, vehicle_aos7, vehicle_x500
from dn_sim.vehicle.px4_like import G, PX4LikeQuad
from dn_sim.vehicle.sysid import fit_fopdt, record_step_response, step_metrics
from dn_sim.vehicle.torch_math import tilt_of, wrap_to_pi


@dataclass
class Check:
    name: str
    ok: bool
    value: object
    expected: str


def run_checks(cfg: VehicleConfig, n: int = 4, seed: int = 0) -> list[Check]:
    af = cfg.airframe
    checks: list[Check] = []
    # 1) parameter plausibility (the 47-tonne bug)
    checks.append(Check("mass_plausible", 0.1 <= af.mass <= 25.0, af.mass, "0.1..25 kg"))
    tw = af.thrust_to_weight
    # upper bound 8: a light 7" quad on 6S (AOS 7 EVO, ADR 0009) has T/W ~6; racing-class quads reach ~8.
    # (Was 1.4..6, sized around the X500's 1.74 - the AOS 7's 6.1 is real, not a unit error.)
    checks.append(Check("thrust_to_weight", 1.4 <= tw <= 8.0, round(tw, 3), "1.4..8"))
    checks.append(Check("hover_thrust", 0.15 <= af.hover_thrust <= 0.75, round(af.hover_thrust, 3), "0.15..0.75"))
    inertia_ratio = af.inertia[0] / (af.mass * max(abs(af.rotor_xy[0][0]), 1e-3) ** 2)
    checks.append(Check("inertia_vs_mass_arm", 0.05 <= inertia_ratio <= 2.0, round(inertia_ratio, 3),
                        "I_xx / (m*arm^2) in 0.05..2 (v0 used ~15x a real quad)"))

    model = PX4LikeQuad(cfg, n, seed=seed)
    ids = torch.arange(n)

    # 2) free fall: zero thrust -> a = -g
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 50.0]] * n), resample=False)
    model.motor_f[:] = 0
    v0 = model.vel[:, 2].clone()
    # motors stopped: with an ESC map (armed idle omega = offset > 0) a zero command still spins the rotors,
    # so command the u that gives omega = 0
    f_off = -af.esc_omega_offset / af.esc_omega_scale * model.f_max if af.esc_omega_scale > 0 else 0.0
    for _ in range(50):
        model._plant(torch.full((n, 4), f_off))
    a = float(((model.vel[:, 2] - v0) / (50 * model.dt)).mean())
    checks.append(Check("free_fall_accel", abs(a + G) < 0.3, round(a, 3), "-9.81 +- 0.3 (small drag)"))

    # 3) hover hold
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 1.5]] * n), resample=False)
    zero = torch.zeros(n, 3)
    nan = torch.full((n,), float("nan"))
    max_tilt = 0.0
    for _ in range(250):
        model.step(zero, nan, torch.zeros(n), 0.02)
        max_tilt = max(max_tilt, float(tilt_of(model.quat).max()))
    drift = float((model.pos - torch.tensor([0.0, 0.0, 1.5])).norm(dim=1).max())
    checks.append(Check("hover_drift_5s", drift < 0.10, round(drift, 4), "< 0.10 m"))
    checks.append(Check("hover_tilt", math.degrees(max_tilt) < 2.0, round(math.degrees(max_tilt), 3), "< 2 deg"))

    # 4) velocity steps
    for axis, amp in (("vx", 1.0), ("vy", -1.0), ("vz", 0.8)):
        t, y = record_step_response(model, axis, amp, duration=5.0)
        m = step_metrics(t, y, amp)
        fit = fit_fopdt(t, y, amp)
        checks.append(Check(f"{axis}_rise_time", 0.15 <= m.rise_time <= 2.0, round(m.rise_time, 3), "0.15..2.0 s"))
        checks.append(Check(f"{axis}_overshoot", m.overshoot <= 0.3, round(m.overshoot, 3), "<= 30 %"))
        checks.append(Check(f"{axis}_steady_state", m.steady_state_error <= 0.08, round(m.steady_state_error, 3),
                            "<= 8 % after 5 s"))
        checks.append(Check(f"{axis}_fopdt_fit", fit.rmse <= 0.1 * abs(amp), asdict(fit), "rmse <= 10 % of step"))

    # 5) tilt limit under an aggressive command
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 5.0]] * n), resample=False)
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = 12.0
    max_tilt = 0.0
    for _ in range(100):
        model.step(cmd, nan, torch.zeros(n), 0.02)
        max_tilt = max(max_tilt, float(tilt_of(model.quat).max()))
    lim = cfg.gains.tilt_max_deg
    checks.append(Check("tilt_limit", math.degrees(max_tilt) <= lim + 5.0, round(math.degrees(max_tilt), 2),
                        f"<= {lim} + 5 deg transient"))

    # 6) yaw step 90 deg with altitude hold
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 1.5]] * n), resample=False)
    target = torch.full((n,), math.pi / 2)
    t_reach = None
    for k in range(150):
        model.step(zero, target, torch.zeros(n), 0.02)
        err = float(wrap_to_pi(model.yaw - target).abs().max())
        if t_reach is None and err < math.radians(5):
            t_reach = (k + 1) * 0.02
    dz = float((model.pos[:, 2] - 1.5).abs().max())
    checks.append(Check("yaw_step_time", t_reach is not None and t_reach < 2.5, t_reach, "< 2.5 s to within 5 deg"))
    checks.append(Check("yaw_step_alt_hold", dz < 0.1, round(dz, 4), "< 0.1 m"))

    # 7) setpoint delay is real
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 1.5]] * n), resample=False)
    cmd = torch.zeros(n, 3)
    cmd[:, 0] = 1.0
    model.step(cmd, nan, torch.zeros(n), model.dt * max(1, int(model.delay_steps.min()) - 1))
    moved = float(model.vel[:, 0].abs().max())
    checks.append(Check("command_delay_respected", moved < 1e-3 or int(model.delay_steps.min()) <= 1,
                        round(moved, 6), "no response before the configured delay"))
    # ... and a response right after it (the delay must not swallow the command)
    extra = int(model.delay_steps.max()) - int(model.delay_steps.min()) + cfg.velocity_loop_decimation + 2
    model.step(cmd, nan, torch.zeros(n), model.dt * extra)
    tilt_after = float(tilt_of(model.q_sp).min())
    checks.append(Check("command_after_delay", tilt_after > 1e-3, round(tilt_after, 5),
                        "attitude setpoint reacts right after the delay"))
    # 8) yaw-rate tracking (PX4 TrajectorySetpoint yawspeed)
    model.reset(ids, pos=torch.tensor([[0.0, 0.0, 1.5]] * n), resample=False)
    for _ in range(100):
        model.step(zero, nan, torch.full((n,), 0.6), 0.02)
    wz = float(model.omega[:, 2].min())
    checks.append(Check("yaw_rate_tracking_2s", abs(wz - 0.6) < 0.1, round(wz, 3), "0.6 +- 0.1 rad/s after 2 s"))
    return checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--randomized", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--airframe", choices=["aos7", "x500"], default="aos7")
    args = ap.parse_args(argv)
    cfg = {"aos7": vehicle_aos7, "x500": vehicle_x500}[args.airframe]()
    cfg.randomization.enabled = args.randomized
    checks = run_checks(cfg, n=args.n)
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=1, default=str))
    else:
        for c in checks:
            print(f"[{'PASS' if c.ok else 'FAIL'}] {c.name:28s} {c.value!s:40.40s} expected {c.expected}")
    failed = [c for c in checks if not c.ok]
    print(f"{args.airframe}{' randomized' if args.randomized else ''}: "
          f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    sys.exit(main())
