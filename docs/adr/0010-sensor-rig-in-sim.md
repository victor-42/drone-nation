# ADR 0010 – The AOS 7 range-sensor rig in simulation (Tier 1, Tier 2, demo, real drone)

Status: accepted (2026-12-10). Implements the sensing part of ADR 0008. Branch `hw-sensors`.

## Decision
All range sensing in the stack comes from **one rig spec** (`dn_core/sensor_rig.py`, default `aos7_rig()`):
front Arducam ToF, left / right / back ST VL53L5CX (8x8 zones), up TF-Luna, down MTF-01. The local-nav
policy uses `SensorRigConfig.selected()` = front ToF + the three VL53L5CX; the up/down single-point
ranges are simulated and exposed but **not** in the policy observation.

| Where | Model | Code |
|---|---|---|
| Tier-1 training env (torch, GPU) | every zone-centre ray of the 4 policy sensors ray-cast each 20 Hz control step from the sensor's own mount position | `dn_sim/tasks/local_nav.py` (`_build_rig`, `_sense`, `_see_through`) |
| Tier 2 / demo / tests (numpy) | `RangeRig`: the same rays, ranges and noise on the full-resolution height field, one `DepthPoints` per sensor | `dn_sim/sensors/range_rig.py`, `dn_demo/sensing.py` (`tier1_range_rig()`) |
| Policy input on every tier | `LocalObstacleMemory.for_rig` (zone-mode clearing) -> `RangeMap` -> `LocalNavObsBuilder` | `dn_core/perception/range_map.py`, `dn_core/policy/local_nav_io.py` |
| Real drone | the ToF / VL53L5CX drivers must deliver the same per-zone returns (`zones_to_depth_points`) | (driver work, later) |

`tests/test_policy_io.py` feeds the env's per-sensor rig measurements through `LocalObstacleMemory.for_rig` and
`LocalNavObsBuilder` and checks the result equals the env's policy observation step by step (atol 1e-5,
40 steps, with a walking person, for the AOS 7 rig and the old-camera ablation).

## Sensor model (what is modelled)
- **Geometry.** Each sensor is `n_el x n_az` zones over its FOV; a zone returns the range along its centre
  ray (front ToF modelled as 16x12 zones over 60 x 45 deg, pitched -10 deg; VL53L5CX 8x8 over 45 x 45 deg at
  yaw +90 / -90 / 180; TF-Luna / MTF-01 one ray up / down). Rays start at the sensor's mount position
  (`RangeSensorSpec.position`, a few cm from the body centre) and follow the full attitude (roll/pitch).
- **Range limits.** Per-ray `min_range` (returns below are invalid) and `max_range` (nothing beyond: the
  ray is a "free up to max_range" return, used only for clearing).
- **Noise.** `d + N(0, sigma_base + sigma_rel * d + sigma_quad * d^2)` on surface returns; `sigma_quad` is 0 for
  the ToF sensors and 0.004 for the D435-like ablation camera (stereo z^2 growth).
- **Dropouts.** Every zone independently invalid with `hole_prob` per frame (no clearing from a dropped zone).
- **Memory + see-through clearing per sensor.** Memory keeps 1.5 s of returns (31 frames at 20 Hz) in the
  world frame. Each new frame clears a memory point if, in the frame of *some* sensor (its own origin and
  rotation), the point lies inside a zone (centre ray +- half the zone width in azimuth and elevation) whose
  valid return is longer than the point's distance + 0.2 m. All sensors of a frame clear first, then all
  new returns are inserted (one sensor never deletes another's simultaneous returns). The numpy memory does
  the same in "zone mode" when frames carry `sensor` / `rotation` / `zone` (`DepthPoints` got these optional
  fields); dense legacy clouds still use the old fixed cone.
- **Range map.** The 360 deg `RangeMapSpec` (36 x 4 bins, heading frame) stays. Its elevation band changed
  from -30..+30 deg (D435 at -15 deg) to **-32.5..+22.5 deg** = the rig's vertical extent (front ToF bottom
  edge -10 - 22.5, VL53 top edge +22.5). With the old band the top bin (15-30 deg) was never measured in front
  and the ToF's bottom row fell outside. The CBF shield keeps using bins with |centre| <= 16 deg (now the
  three upper bins, -18.75..+22.5 deg).
- **Detection is separate**: the noisy-GT detector (`dn_sim/sensors/detector.py`) keeps the previous RGB
  frustum (69 x 42 deg, -15 deg) because the image source on the AOS 7 is still open (ADR 0008).
  **Assumption:** detection runs remotely on the first flights (image over WiFi, off-board inference), so
  `DetectorConfig.latency` = **0.3 s** (was 0.1 s). Replace with the measured end-to-end latency.

## What is NOT modelled (known gaps)
- **Per-sensor frame rates / latency.** Every sensor delivers a frame each 20 Hz control step (ToF ~30 Hz,
  VL53L5CX 8x8 at 15 Hz in reality); no time-stamping offsets between sensors. At 20 Hz control the
  difference is at most one frame (~50-70 ms); add per-sensor sample-and-hold if the hardware logs show it
  matters.
- Multipath, flying pixels, sunlight / reflectivity dependence (VL53L5CX range drops in bright light),
  cross-talk between the three VL53L5CX, motion blur of the ToF; zone returns are the *centre ray* (a real
  zone reports a histogram-based distance over its whole solid angle - thin objects inside a zone may be
  missed or reported differently).
- The real Arducam ToF image is dense (240 x 180 px); the policy model bins it to 16 x 12 zones. The search
  env's mapping uses a denser front ToF (`SearchEnvConfig.rig_front_zones = (48, 36)`).
- Blind wedges are real: front +-30 deg vs. sides 67.5-112.5 deg leave ~37 deg gaps at +-(30-67.5) and
  +-(112.5-157.5) deg; only the 1.5 s memory covers them.
- Up/down: exposed as `env.aux_ranges` / `extras["aux_ranges"]` (`RangeRig.capture_aux` in numpy) for PX4
  height / ceiling checks; PX4's EKF2 still gets the true state in sim (ADR 0008: indoor positioning gap).
- All sensor numbers are datasheet-level estimates (ADR 0008 "Measure").

## Schema bump
`LocalNavSchema.version` 1 -> **2** (observation meaning changed: 4 sensors fill the range map, new
elevation band). Old checkpoints / ONNX exports are refused by fingerprint; policies must be retrained.

## Ablation
`LocalNavConfig.rig_preset = "x500_d435"` restores the old single forward camera (87 x 58 deg, -15 deg,
16 x 8 rays, 0.28-5 m, z^2 noise) inside the new code and schema (ray layout = zone centres instead of the
old edge-inclusive grid, so not bit-identical to v1). `SearchEnvConfig.sensing = "camera"` does the same
for the abstract search env.

## Throughput (RTX 3090, 4096 envs, `tools/profile_local_nav.py --steps 100`)
The rig casts 384 policy rays (+2 aux) instead of 128 and keeps 3x the memory points; eagerly that costs
throughput, so the full-batch ray cast, see-through clearing and binning are `torch.compile`d on CUDA
(`LocalNavConfig.compile_sensing`, eager on CPU and for partial resets; a CUDA test checks compiled ==
eager). The vehicle CUDA graph is unchanged. Median of 3 interleaved repeats, GPU otherwise idle
(2026-12-10, `docs/results/hw_sensors/profile/`), before = commit 3d56753 (old camera, eager sensing):

- reduced vehicle: before 44.6k env-steps/s (44.4k / 44.6k / 56.3k) -> rig **109k** (105k / 109k / 148k)
- px4_like vehicle: before 38.2k (38.2k / 38.2k / 40.6k) -> rig **74.8k** (74.4k / 74.8k / 88.4k)
- px4_like, rig, `compile_sensing=false` (eager): 16.1k (1 run) - the compile is what pays for the rig
- px4_like, `rig_preset=x500_d435` ablation in the new code: 146k (1 run)
- peak VRAM 1.36 GB (eager 4.3 GB); env init 3.5-3.8 s incl. compile (before 1.3-1.6 s).

## Results with the rig (details: docs/STATUS.md "Sensor rig (ADR 0010)")
Vehicle model in all local-nav evaluations: the **sysID'd Tier-2 X500** (`pegasus_x500` airframe + PX4-like
controller, nominal, hard collisions) with the AOS 7 envelope (robot radius 0.24 m, shield d_safe 0.32 m).
The AOS 7 PX4-like gains live on branch `hw-vehicle` (not merged); re-run when they land.
- Same 256 planned test episodes per condition, rig vs. old-camera ablation: VFH+ +0.04..+0.09 success
  (paired CIs above 0 in all 4 conditions), on door routes +0.16..+0.24. The side/back VL53L5CX matter.
- Door routes are the failure mode: 81/256 test episodes cross a door; VFH+ succeeds on 0.47-0.52 of them
  (failures are collisions, ~0.45), on routes without a passage < 1.0 m on 0.99 (static).

## VFH+ clearance (decision: keep 1.5 m)
Hypothesis (manager agent): `VFHConfig.clearance = 1.5` m (+ widen 1) blocks 0.8-1.0 m doors for a 0.24 m
drone. Measured on the same episodes (`--vfh_variants 0.8:1 0.7:1 0.6:1 0.6:0`): every retuned variant is
**worse or equal**, never better - static_face all routes 0.7 m: -0.035 [-0.074, +0.008], door routes
-0.099 [-0.210, +0.025]; 0.6 m: -0.043 [-0.082, -0.004] (all), door -0.123 [-0.235, 0.000]; dynamic_face
0.6 m door -0.136 [-0.247, -0.012]. Likely reason (not isolated by an experiment): VFH only picks the
heading; the CBF shield (d_safe 0.32 m) does the
close-range work. With a large clearance VFH lines up with the door from further away (the door sector is the
only unblocked one when it faces the opening); with a small one it heads for the door edge and the PX4-like
lag (tau ~0.55 s) carries it into the frame. Default stays 1.5 m; the sweep is reproducible with
`dn_learning.eval_local_nav --vfh_variants`.
