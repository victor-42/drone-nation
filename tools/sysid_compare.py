"""Phase-1 sysID gate: Tier 1 (PX4-like controller) vs Tier 2 (PX4 SITL in Pegasus) step responses.

    python -m tools.sysid_compare runs/sysid/pegasus_sysid_<time>.json [--delay 0.0]

Tier 2 data comes from tools/pegasus_sysid (offboard velocity steps from hover; the report says which
vehicle). Tier 1 is dn_sim.vehicle.px4_like with the same airframe and the PX4 gains that airframe's PX4
file sets (aos7: pegasus_aos7 + aos7_gains = 22002_dn_aos7; x500: pegasus_x500 + PX4 defaults; iris:
pegasus_iris + PX4 defaults) and the same step sequence; its
PhysX-integrated variant in Isaac Lab matches the CPU integration to < 0.5 % (tools/isaac_vehicle_check),
so the CPU model is used here. FOPDT fits per axis, compared with sysid.compare_fits (default
tolerances: tau within 30 %, dead time within 30 ms). Writes <input>_compare.json.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dn_sim.vehicle.airframe import (
    PX4Gains,
    VehicleConfig,
    aos7_gains,
    pegasus_aos7,
    pegasus_iris,
    pegasus_x500,
)
from dn_sim.vehicle.px4_like import PX4LikeQuad
from dn_sim.vehicle.sysid import compare_fits, fit_fopdt, record_step_response, step_metrics

AXES = {"vx": ("vx", 1.0), "vy": ("vy", 1.0), "vz": ("vz", 0.5), "yaw": ("yaw", 1.0)}


def tier2_segments(report: dict) -> dict:
    log = report["log"]
    phase = np.array(log["phase"])
    t = np.array(log["t"])
    out = {}
    for label, (key, amp) in AXES.items():
        m = phase == label
        if not m.any():
            continue
        y = np.array(log[key])[m]
        tt = t[m] - t[m][0]
        if key == "yaw":
            y = np.unwrap(y)
        # the command changes at the first sample of the segment; the previous value is the baseline
        out[label] = (tt + (tt[1] - tt[0]), y - y[0], amp)
    return out


def tier1_vehicle(name: str) -> VehicleConfig:
    """Tier-1 counterpart of a Tier-2 (Pegasus + PX4 airframe) vehicle."""
    if name == "aos7":
        return VehicleConfig(airframe=pegasus_aos7(), gains=aos7_gains())
    return VehicleConfig(airframe={"x500": pegasus_x500, "iris": pegasus_iris}[name](), gains=PX4Gains())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--delay", type=float, default=0.0, help="Tier 1 setpoint delay (MAVLink, lock-step: ~0)")
    ap.add_argument("--actuator_delay", type=float, default=0.02, help="PX4-internal latency (ADR 0005)")
    ap.add_argument("--tol_tau", type=float, default=0.3)
    ap.add_argument("--tol_delay", type=float, default=0.03)
    args = ap.parse_args(argv)
    report = json.loads(Path(args.report).read_text())
    seg = tier2_segments(report)
    dt = float(report["physics_dt"])

    vc = tier1_vehicle(report.get("vehicle", "iris"))
    vc.command_delay_s = args.delay
    vc.actuator_delay_s = args.actuator_delay
    vc.randomization.enabled = False
    quad = PX4LikeQuad(vc, 1)
    fits1, fits2, metrics = {}, {}, {}
    for label, (t2, y2, amp) in seg.items():
        key = AXES[label][0]
        t1, y1 = record_step_response(quad, key, amp, duration=float(t2[-1]), dt=dt)
        fits1[label], fits2[label] = fit_fopdt(t1, y1, amp), fit_fopdt(t2, y2, amp)
        metrics[label] = {"tier1": asdict(step_metrics(t1, y1, amp)), "tier2": asdict(step_metrics(t2, y2, amp))}
    cmp = compare_fits(fits1, fits2, args.tol_tau, args.tol_delay)
    print(f"{'axis':5s} {'tau T1':>7s} {'tau T2':>7s} {'rel':>6s} {'dead T1':>8s} {'dead T2':>8s} "
          f"{'gain T1':>8s} {'gain T2':>8s}  ok")
    for a, r in cmp.items():
        print(f"{a:5s} {r['tier1']['tau']:7.3f} {r['tier2']['tau']:7.3f} {r['tau_rel_err']:6.2f} "
              f"{r['tier1']['delay']:8.3f} {r['tier2']['delay']:8.3f} {r['tier1']['gain']:8.3f} "
              f"{r['tier2']['gain']:8.3f}  {r['ok']}")
    gate = all(r["ok"] for r in cmp.values())
    print("phase-1 sysID gate:", "PASS" if gate else "FAIL")
    out = Path(args.report).with_name(Path(args.report).stem + "_compare.json")
    out.write_text(json.dumps({"compare": cmp, "metrics": metrics, "gate": gate, "tier1_delay": args.delay,
                               "actuator_delay": args.actuator_delay, "vehicle": report.get("vehicle"),
                               "airframe": asdict(vc.airframe), "gains": asdict(vc.gains)}, indent=1, default=str))
    print("written", out)
    return gate


if __name__ == "__main__":
    main()
