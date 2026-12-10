"""Phase-1 vehicle checks in Isaac Lab (Tier 1), run with Isaac Sim's python:

    $ISAACSIM_PYTHON -m tools.isaac_vehicle_check --headless                    # throughput + sysID
    $ISAACSIM_PYTHON -m tools.isaac_vehicle_check --headless --num_envs 4096 --only throughput

1. Throughput: env-steps/s and physics-steps/s of the vehicle env with N quads hovering
   (phase-0 gate: >= 10k env-steps/s for an empty task).
2. Hover: altitude drift and attitude after 5 s (a body with wrong mass/inertia or a frame mix-up shows here).
3. Step responses vx / vy / vz / yaw: the same PX4-like controller integrated by PhysX (Tier 1) vs.
   by the CPU stand-in (dn_sim.vehicle.px4_like). FOPDT fits are compared with sysid.compare_fits.
   Later the same table is produced against PX4 SITL (Tier 2) - that is the real phase-1 gate.

Writes a JSON report to $DN_RUNS_DIR/sysid/ (default <repo>/runs/sysid/).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--only", choices=["all", "throughput", "hover", "steps"], default="all")
parser.add_argument("--steps", type=int, default=300, help="env steps for the throughput run")
parser.add_argument("--airframe", choices=["aos7", "x500", "iris", "pegasus_x500"], default="aos7",
                    help="aos7 = default VehicleConfig (AOS 7 EVO + aos7_gains); x500 = Gazebo x500 class defaults "
                         "+ PX4 defaults; iris / pegasus_x500 = Tier-2 presets + PX4 defaults")
parser.add_argument("--delay", type=float, default=None,
                    help="setpoint delay [s]; default = vehicle config (0.04 s, ROS 2 path). MAVLink SITL: 0")
parser.add_argument("--tier2", default=None, help="pegasus_sysid JSON: also compare Isaac directly with Tier 2")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402
from dn_sim.isaac.quad_isaac import DNQuadEnv, DNQuadEnvCfg, hover_command  # noqa: E402
from dn_sim.vehicle.airframe import AirframeParams, PX4Gains, VehicleConfig, pegasus_iris, pegasus_x500  # noqa: E402
from dn_sim.vehicle.px4_like import PX4LikeQuad  # noqa: E402
from dn_sim.vehicle.sysid import compare_fits, fit_fopdt, record_step_response, step_metrics  # noqa: E402

STEPS = {"vx": 1.0, "vy": 1.0, "vz": 0.5, "yaw": 1.0}


def throughput(env: DNQuadEnv, n_steps: int) -> dict:
    env.reset()
    cmd = hover_command(env.num_envs, env.device)
    for _ in range(20):
        env.step(cmd)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(cmd)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = n_steps * env.num_envs / dt
    return {"num_envs": env.num_envs, "env_steps_per_s": sps,
            "physics_steps_per_s": sps * env.cfg.decimation, "control_dt": env.step_dt,
            "gate_10k_env_steps": sps >= 10_000}


def hover(env: DNQuadEnv, seconds: float = 5.0) -> dict:
    env.reset()
    cmd = hover_command(env.num_envs, env.device)
    for _ in range(int(seconds / env.step_dt)):
        env.step(cmd)
    d = env.quad.data
    z = (d.root_pos_w[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy()
    tilt = torch.rad2deg(torch.acos((1 - 2 * (d.root_quat_w[:, 1] ** 2 + d.root_quat_w[:, 2] ** 2)).clamp(-1, 1)))
    return {"z_mean": float(z.mean()), "z_err_max": float(np.abs(z - env.cfg.start_height).max()),
            "speed_max": float(d.root_lin_vel_w.norm(dim=1).max()), "tilt_deg_max": float(tilt.max()),
            "ok": bool(np.abs(z - env.cfg.start_height).max() < 0.1 and float(tilt.max()) < 2.0)}


def isaac_step_response(env: DNQuadEnv, axis: str, amp: float, duration: float = 4.0):
    env.reset()
    cmd = hover_command(env.num_envs, env.device)
    if axis == "yaw":
        cmd[:, 3] = amp
    else:
        cmd[:, {"vx": 0, "vy": 1, "vz": 2}[axis]] = amp
    ts, ys = [], []
    for k in range(int(round(duration / env.step_dt))):
        env.step(cmd)
        ts.append((k + 1) * env.step_dt)
        ys.append(float(env.yaw[0]) if axis == "yaw" else float(env.lin_vel[0, {"vx": 0, "vy": 1, "vz": 2}[axis]]))
    return np.array(ts), np.array(ys)


def step_responses(env: DNQuadEnv) -> dict:
    cpu = PX4LikeQuad(env.vehicle_cfg, 1, device="cpu")
    fits1, fits_cpu, traces, metrics = {}, {}, {}, {}
    for axis, amp in STEPS.items():
        t_i, y_i = isaac_step_response(env, axis, amp)
        t_c, y_c = record_step_response(cpu, axis, amp, duration=4.0, dt=env.step_dt, start_z=env.cfg.start_height)
        fits1[axis] = fit_fopdt(t_i, y_i, amp)
        fits_cpu[axis] = fit_fopdt(t_c, y_c, amp)
        metrics[axis] = {"isaac": step_metrics(t_i, y_i, amp).__dict__, "cpu": step_metrics(t_c, y_c, amp).__dict__}
        traces[axis] = {"t": t_i.tolist(), "isaac": y_i.tolist(), "cpu": y_c.tolist()}
    return {"compare_isaac_vs_cpu": compare_fits(fits1, fits_cpu), "metrics": metrics, "traces": traces}


def main():
    if args.airframe == "aos7":
        vc = VehicleConfig()
    else:
        af = {"iris": pegasus_iris, "pegasus_x500": pegasus_x500, "x500": AirframeParams}[args.airframe]()
        vc = VehicleConfig(airframe=af, gains=PX4Gains())
    vc.randomization.enabled = False
    if args.delay is None and args.tier2:
        # Tier 2 (pegasus_sysid) sends setpoints over MAVLink in lock-step: ~0 transport delay, the same
        # Tier-1 setting tools/sysid_compare uses (--delay 0.0). The 0.04 s ROS 2 default would add 40 ms.
        args.delay = 0.0
        print("[isaac_vehicle_check] --tier2 given: setpoint delay 0 (MAVLink SITL)", flush=True)
    if args.delay is not None:
        vc.command_delay_s = args.delay
    cfg = DNQuadEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device if getattr(args, "device", None) else "cuda:0"
    env = DNQuadEnv(cfg, vehicle=vc)
    report = {"isaac_sim_version": _isaac_version(), "args": vars(args), "airframe": vc.airframe.__dict__,
              "gains": vc.gains.__dict__, "actuator_delay_s": vc.actuator_delay_s,
              "command_delay_s": vc.command_delay_s}
    if args.only in ("all", "throughput"):
        report["throughput"] = throughput(env, args.steps)
        print("throughput", json.dumps(report["throughput"]), flush=True)
    if args.only in ("all", "hover"):
        report["hover"] = hover(env)
        print("hover", json.dumps(report["hover"]), flush=True)
    if args.only in ("all", "steps"):
        report["steps"] = step_responses(env)
        if args.tier2:
            from tools.sysid_compare import tier2_segments
            seg = tier2_segments(json.loads(Path(args.tier2).read_text()))
            fits_i, fits_2 = {}, {}
            for axis, (t2, y2, amp) in seg.items():
                tr = report["steps"]["traces"][axis]
                fits_i[axis] = fit_fopdt(np.array(tr["t"]), np.array(tr["isaac"]), amp)
                fits_2[axis] = fit_fopdt(t2, y2, amp)
            report["compare_isaac_vs_tier2"] = compare_fits(fits_i, fits_2)
            for axis, r in report["compare_isaac_vs_tier2"].items():
                print(f"TIER2 {axis:4s} tau isaac {r['tier1']['tau']:.3f} px4 {r['tier2']['tau']:.3f} "
                      f"delay isaac {r['tier1']['delay']:.3f} px4 {r['tier2']['delay']:.3f} ok={r['ok']}", flush=True)
        for axis, r in report["steps"]["compare_isaac_vs_cpu"].items():
            print(f"{axis:4s} tau isaac {r['tier1']['tau']:.3f} cpu {r['tier2']['tau']:.3f} "
                  f"delay isaac {r['tier1']['delay']:.3f} cpu {r['tier2']['delay']:.3f} ok={r['ok']}", flush=True)
    out_dir = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "sysid"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"isaac_vehicle_check_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print("report:", out, flush=True)
    env.close()


def _isaac_version() -> str:
    try:
        from isaacsim.core.version import get_version
        return ".".join(str(x) for x in get_version()[:3])
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
