# ADR 0009 – AOS 7 EVO vehicle model, PX4 tune and sysID gate

Status: accepted (2026-12-10), branch `hw-vehicle`. Follows ADR 0008 (hardware choice) and the gate
procedure of ADR 0005.

## Decision
The default vehicle in every tier is now the **AOS 7 EVO** (`VehicleConfig()` = `vehicle_aos7()` =
`airframe.aos7_evo()` + `airframe.aos7_gains()`). The X500 stays available as `vehicle_x500()`, the
phase-3 X500 training configs set it explicitly, Pegasus keeps the `iris` and `x500` presets.

- **Physical model** (`aos7_evo()`, estimates until measured, ADR 0008): 1.0 kg, I = (0.0030, 0.0034,
  0.0058) kg m², true X with 293 mm motor diagonal (rotors at ±0.1036 m), 15 N max per motor
  (k = 15 / 2600²) → T/W ≈ 6, KM = 0.012, motor lag 20 ms up / 35 ms down, linear + quadratic + angular
  drag, footprint radius 0.24 m. **ESC map** ω = 200 + 2400·u (u = 0 is armed idle) → hover command
  0.355 → `MPC_THR_HOVER 0.35`.
- **PX4 airframe** `configs/px4/airframes/22002_dn_aos7` (installed into PX4's ROMFS by
  `tools/setup_workstation.sh`, `PX4_SIM_MODEL=dn_aos7`): CA geometry and KM from the model, the gains
  below and indoor limits (`MPC_TILTMAX_AIR 35`, `MPC_MAN_TILT_MAX 30`, `MPC_XY_VEL_MAX 3`,
  `MPC_ACC_HOR(_MAX) 3`, `MPC_Z_VEL_MAX_UP/DN 1`, `MPC_LAND_SPEED 0.5`, `MPC_TKO_SPEED 1`).
  `tests/test_px4_airframe.py` checks that every value equals `airframe.px4_parameters(vehicle_aos7())`,
  i.e. Tier 1 and PX4 run identical controller settings.
- **Tier 2**: `dn_sim/tier2/pegasus_world.py` builds a parameter-driven vehicle from a spec
  (`ParamMultirotor`; presets `iris`, `x500`, `aos7`): mass/inertia, rotor positions, thrust/moment
  constants, ESC map (`input_scaling`/`zero_position_armed`), first-order motor lag and drag of the
  airframe preset. Rotor links are set explicitly to 1 g (PhysX had given them ~20 g each from the Iris
  mesh, which moved the total mass); the PhysX link masses are logged in every sysID report
  (body 0.996 kg + 4 × 1 g).

## Tuning method (`tools/tune_px4_gains.py`)
Model-based, inner loop first, as in PX4's multicopter PID tuning guide, but on the Tier-1 PX4-like model
(motor lag, ESC map, 20 ms actuator latency) instead of flight logs. Each stage evaluates a grid of
candidates in one batched `PX4LikeQuad` (one env per candidate):
1. rate (2 rad/s roll-rate step): `MC_*RATE_P/I/D`. The AOS 7 has ~6× the X500's angular acceleration per
   normalised torque, so PX4's defaults oscillate; P/D end up ~1/6 of the defaults (P 0.025, I 0.035,
   D 0.0008).
2. attitude (0.2 rad roll step): `MC_ROLL/PITCH_P` stays at the default 6.5.
3. velocity (vx 1 m/s, vz 0.5 m/s): `MPC_XY_VEL_P/I/D_ACC` 3.0 / 0.4 / 0.1, `MPC_Z_VEL_P/I_ACC` 3.5 / 2.0.
4. yaw (1 rad step): `MC_YAW_P` 3.5, `MC_YAWRATE_P/I` 0.2 / 0.1.
5. check: the chosen gains on 64 randomised vehicles (`VehicleRandomization`: mass ±15 %, inertia
   ±20 %, motor lag ±30 %, hover-thrust error ±5 %, setpoint delay 20–80 ms, drag ×0.5–2).

Targets: vx/vy rise (10–90 %) 0.3–0.6 s, overshoot ≤ 15 %, no oscillation; rate/attitude overshoot
≤ 10 %; yaw well damped. Worst case over the 64 randomised vehicles (2026-12-10, current code):
vx rise 0.30–0.58 s, overshoot ≤ 3.5 %, tilt ≤ 19° for a 1 m/s step; vy rise 0.32–0.60 s, overshoot
≤ 3.5 %; vz rise 0.16–0.26 s, overshoot ≤ 7.2 %; yaw rise 0.38–0.50 s, overshoot ≤ 0.6 %; rate overshoot
≤ 10.4 %, attitude ≤ 9.4 %. At most 2 extra setpoint crossings on vx, all within the 3.5 % band (no
sustained oscillation). These gains are a starting point for the real build: re-tune from flight logs
(PX4 autotune `MC_AT_*` or manual) once mass, inertia and thrust are measured.

## Physics sanity (`tools/physics_sanity.py --airframe aos7`)
25/25 checks nominal and `--randomized` (2026-12-10; nominal vx rise 0.40 s, overshoot 1.9 %, transient
tilt 36.1° vs the 35° limit + 5° allowance), `--airframe x500` also 25/25. Two X500-specific parts of the checks were changed, nothing else:
- `thrust_to_weight` bound 1.4..6 → 1.4..8: the range was sized around the X500 (1.74); a 7" 6S quad
  really has T/W ≈ 6.1, racing-class quads reach ~8 - it is not a unit error.
- `free_fall_accel`: with an ESC map a zero command is the armed idle (ω = 200 rad/s, ~0.6 % of max
  thrust per motor), so the check now commands the u that gives ω = 0 (motors stopped), as intended.

## Gate: Tier 1 vs Tier 2 (RTX 3090, Isaac Sim 5.1.0, Isaac Lab v2.3.2, PX4 v1.14.3, Pegasus v5.1.0)
Tier 2 = Pegasus AOS 7 + PX4 SITL airframe 22002 (instance 3), offboard velocity steps from hover over
MAVLink (`tools/pegasus_sysid.py --vehicle aos7 --vehicle_id 3`, run 2026-12-10 10:54,
`pegasus_sysid_aos7_20261210-105433.json`). Tier 1 = the same airframe + `aos7_gains`, setpoint delay 0
(MAVLink in lock-step), `actuator_delay_s = 0.02`. Tolerances: tau within 30 %, dead time within 30 ms.

| axis (step) | tau Isaac | tau CPU | tau PX4 | dead Isaac | dead CPU | dead PX4 | ok |
|---|---|---|---|---|---|---|---|
| vx (1 m/s) | 0.210 | 0.213 | 0.234 | 0.167 | 0.164 | 0.175 | yes |
| vy (1 m/s) | 0.223 | 0.220 | 0.247 | 0.157 | 0.160 | 0.155 | yes |
| vz (0.5 m/s) | 0.102 | 0.103 | 0.100 | 0.051 | 0.050 | 0.055 | yes |
| yaw (1 rad) | 0.203 | 0.199 | 0.215 | 0.099 | 0.103 | 0.106 | yes |

"Isaac" = Isaac Lab PhysX env (`tools/isaac_vehicle_check.py --airframe aos7 --num_envs 4096 --tier2 …`,
which now uses setpoint delay 0 when `--tier2` is given); its PhysX integration agrees with the CPU
model integrated at the Isaac control step to 3 decimals on all axes. "CPU" = `tools/sysid_compare.py`
(the CPU model recorded with sysid_compare's own step sequence; the ≤ 4 ms differences to the Isaac
column are of the order of the sampling; the Isaac-vs-CPU check at the same step is exact to 3 decimals).
Worst relative tau error 11 % (vy), worst dead-time
difference 12 ms (vx). PX4 step metrics: vx rise 0.43 s, overshoot 3.1 %; vy rise 0.48 s, 3.4 %; vz rise
0.20 s, 4.0 %; yaw rise 0.51 s, no overshoot. An earlier Tier-2 run (00:52, end of the previous work session) gave the same
picture (tau error ≤ 11 %, dead time ≤ 20 ms).

**Actuator latency not re-fitted**: with the same Tier 2 run, `--actuator_delay` 0.00 / 0.01 / 0.02 /
0.03 s pass, 0.04 s fails (yaw tau −38 %). 0.02 s (ADR 0005) is also the best fit for vz/yaw dead time
here, so the PX4-internal latency model carries over from the X500/Iris unchanged.

Isaac Lab vehicle env throughput (AOS 7, 4096 envs, control dt 20 ms): 49,700 env-steps/s while another
agent's eval was using the GPU (phase-0 gate 10k: passed; the X500 figure of 87,900 in ADR 0005 was
measured on an idle GPU). With 1024 envs: 8,400 env-steps/s (launch-bound, not a gate configuration).

Tier 2 smoke (`tools/tier2_smoke.py --headless --seed 3 --vehicle aos7 --vehicle_id 3`, VFH + shield):
goal reached after 4.1 s flight, minimum clearance 0.35 m, final distance 0.39 m.

## Independent verification (2026-12-10 12:00–13:05, commits d6a20f6 … 1a51865)
Everything re-run from scratch on the RTX 3090, PX4 instance 3:
- physics_sanity --airframe aos7: 25/25 nominal, 25/25 --randomized.
- Gate re-run (`pegasus_sysid_aos7_20261210-115104.json`): tau T1/T2 vx 0.213/0.246, vy 0.220/0.236,
  vz 0.103/0.103, yaw 0.199/0.216 s (max 13 %); dead time vx 0.164/0.162, vy 0.160/0.170, vz 0.050/0.066,
  yaw 0.103/0.118 s (max 16 ms): PASS. Isaac PhysX == CPU to 3 decimals on all axes, Isaac vs PX4 PASS.
- tier2_smoke VFH, seeds 3/5/11: all reached the goal (flight 4.2/2.9/2.5 s, min clearance 0.35/1.55/2.90 m).
- Training smoke `20261210-114933_hwv_aos7_smoke` (px4_like + AOS 7, 1024 envs, 80 it, 3.3 min, 20-25k
  env-steps/s): train success 0 -> 0.42; eval_local_nav test (256 episodes/condition) best.pt success
  0.17–0.58 vs VFH 0.79–0.93; both ONNX exports load in OnnxPolicyRuntime; `tools.runs list` shows the run;
  the exported policy flew a Tier-2 leg through PX4 (seed 3) and reached the goal (min clearance 0.27 m).
- Demo (`tools/demo.sh --headless --instance 3 --vehicle aos7`, scripted `tools.demo_check`): takeoff,
  Offboard, VFH go-to 3.6 m (ended 0.49 m from the goal) PASS. Landing: PX4 stays in LANDING after
  touchdown (same Pegasus issue as the X500, docs/DEMO.md); the guarded touchdown-disarm worked.
  The PC was CPU-saturated by other jobs (load ~40): the demo sim ran at 0.2x real time, hence
  `demo_check --timeout-scale` and the arm retry (PX4 answers TEMPORARILY_REJECTED before its estimator is ready).

## Limits
- All AOS 7 numbers are estimates (ADR 0008 "measure"); the gate validates PX4 vs our controller model
  on the *same* estimated physics, not against the real drone.
- One Tier 2 run per axis (two repeats in total), one amplitude, from hover. Tier 2 settles more slowly
  than Tier 1 on vx/vy (settling 1.3–1.5 s vs 0.7 s, 3 % steady-state error in the fit window): a slow
  tail the FOPDT fit does not weigh; repeat with several amplitudes before trusting drag values.
- The Pegasus visual is still the Iris mesh.
