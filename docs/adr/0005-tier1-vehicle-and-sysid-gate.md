# ADR 0005: Tier 1 vehicle in Isaac Lab and the phase-1 sysID gate

Status: accepted (2026-12-09)

## Decision
- **Tier 1 vehicle** (`dn_sim/isaac/quad_isaac.py`): a PhysX rigid body driven by the *same*
  torch controller object as the CPU stand-in (`PX4LikeQuad`). Each 2 ms physics step: PhysX state ->
  `set_state`, `control_substep` -> body force/torque (rotor thrust + drag, no gravity) ->
  `set_external_force_and_torque`. PhysX adds gravity, contacts and integrates.
- **Tier 2 reference** for sysID: Pegasus v5.1.0 Iris + PX4 v1.14.3 SITL, OFFBOARD velocity setpoints over
  MAVLink (`tools/pegasus_sysid.py`), commands scheduled on simulation time (PX4 is lock-stepped).
- **The gate is run on the Pegasus Iris** (`airframe.pegasus_iris`), because that is the vehicle Tier 2
  actually simulates. Parameters come from the spawned USD and Pegasus' thrust/drag models (dumped by
  the script): 1.5 kg, I = (0.0291, 0.0291, 0.0552), thrust = k w^2 with w = 1000 u + 100 (ESC map),
  physical yaw moment 0.117 m vs. PX4's allocation KM 0.05, linear body drag (0.5, 0.3, 0), no motor lag.
- Tolerances (sysid.compare_fits): FOPDT time constant within 30 %, dead time within 30 ms, per axis.

## What the gate found (and fixed) in the PX4-like model
1. PX4 divides MC_YAW_P by the yaw weight and applies the weight to the yaw part of the attitude target
   (reduced-attitude mixing). We had multiplied the gain by the weight: yaw tau 0.81 s vs PX4 0.29 s.
2. The allocator dropped yaw torque completely when it saturated: large yaw steps never started turning.
   Now yaw is scaled down to what still fits after roll/pitch (PX4-like desaturation).
3. Needed: a separate allocation yaw coefficient and an ESC map (Pegasus' rotor speed is affine in u).

## Result (2026-12-09, RTX 3090, Isaac Sim 5.1.0, Isaac Lab v2.3.2)
| axis | tau Isaac | tau PX4 SITL | dead time Isaac | dead time PX4 | ok |
|---|---|---|---|---|---|
| vx (1 m/s) | 0.539 | 0.591 | 0.132 | 0.131 | yes |
| vy (1 m/s) | 0.550 | 0.612 | 0.135 | 0.131 | yes |
| vz (0.5 m/s) | 0.130 | 0.106 | 0.004 | 0.031 | yes |
| yaw (1 rad) | 0.284 | 0.286 | 0.073 | 0.101 | yes |

PhysX vs. CPU integration of the same controller: identical to 3 decimals (tau and dead time).
Throughput of the vehicle env: 87,900 env-steps/s with 4096 envs (control dt 20 ms), phase-0 gate is 10k.

## X500 (added 2026-12-09)
Pegasus ships only the Iris, so `tools/pegasus_sysid.py --vehicle x500` re-parameterises its articulation
as PX4's Gazebo x500 (2.0 kg, I = (0.0217, 0.0217, 0.04), rotors at +-0.174 m, k = 8.54858e-6,
km = 0.016, 1000 rad/s, ESC map 150 + 850 u) and PX4 runs airframe `22001_dn_x500` (= 4001_gz_x500
parameters without the Gazebo bridge, configs/px4/airframes). Tier 1 preset: `airframe.pegasus_x500`.

A consistent ~30 ms extra dead time on vz and yaw in both vehicles is explained by latency inside the PX4
pipeline (estimator, control/actuator path, simulator I/O). Modelled as `VehicleConfig.actuator_delay_s
= 0.02` (fitted; 0.016-0.024 s pass for both vehicles). With it, Isaac Lab vs. PX4 SITL:

| X500 axis | tau Isaac | tau PX4 | dead Isaac | dead PX4 | ok |
|---|---|---|---|---|---|
| vx | 0.557 | 0.602 | 0.147 | 0.142 | yes |
| vy | 0.557 | 0.613 | 0.147 | 0.152 | yes |
| vz | 0.114 | 0.116 | 0.041 | 0.038 | yes |
| yaw | 0.220 | 0.217 | 0.312 | 0.323 | yes |

The Iris gate still passes with the latency. Note: Pegasus has no motor lag and no rotor drag; the Gazebo
x500 has both, so this validates against *our Pegasus X500*, not against Gazebo.

## Limits
- One Tier 2 run per axis, from hover, one amplitude. Repeat with several amplitudes and seeds before
  trusting the drag fit. vz dead time differs by 27 ms (just inside tolerance).
- The X500 visual is still the Iris mesh (physics are X500). The actuator latency is fitted on one run
  per vehicle.
- The MAVLink path has ~0 transport delay; the ROS 2/XRCE path (dn_ros) adds its own - measure it in
  phase 6 and set `command_delay_s` from that measurement.
