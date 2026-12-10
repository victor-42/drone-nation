# ADR 0008 – Hardware target: AOS 7 EVO indoor build and its sensor rig

Status: accepted (2026-12-10). Supersedes the X500 assumption of ADR 0004 for v1.

## Decision
Victor builds the drone on an **iFlight AOS 7 EVO V1.2** frame. The simulation, scenes, planning and
the local-nav policy target this vehicle from now on. The X500 presets stay available for comparison.

| Part | Choice | Notes |
|---|---|---|
| Frame | AOS 7 EVO V1.2, 293 mm wheelbase, 228 x 284 x 34.5 mm, ~290 g | retailer spec |
| Motors / props | XING 2806.5 1300KV, GemFan 7040, 6S | stock BNF set |
| ESC | 4-in-1, bidirectional DShot (RPM telemetry) | stock BNF ESC or equivalent |
| Flight controller | Pixhawk 6C Mini, PX4 v1.14 | replaces the FPV FC |
| Companion | Raspberry Pi 5 (8 GB), active cooling | ROS 2 Humble, ONNX runtime |
| Front depth | Arducam ToF camera for Raspberry Pi (240x180, ~2 m / ~4 m modes) | cheapest option, chosen by Victor |
| Sides / back | 3x ST VL53L5CX multizone ToF (8x8 zones, 45 x 45 deg, ~4 m indoors) | left, right, back |
| Up | Benewake TF-Luna (2 deg beam, 0.2–8 m) | ceilings, lamps |
| Down | MTF-01 optical flow + range | PX4 EKF2 height + velocity (no GPS indoors) |
| Bear detection | **emulated** in simulation (noisy-ground-truth detector, `dn_sim/sensors/detector.py`) | first hardware flights: detection runs **remotely** (off-board, on the ground station/PC) on a streamed image; the image source on the drone is still open (the Arducam ToF gives no colour image). Model the remote path with a higher detector latency (WiFi + off-board inference) when hardware details are known. |

## Consequences
- **Footprint radius 0.24 m** (146.5 mm + 3.5" prop) instead of 0.38 m → `FlightEnvelope.robot_radius = 0.24`,
  shield `d_safe = 0.32`, scene doors **0.80–1.00 m** (real interior doors; was 1.3–1.7 m for the X500).
- **Mass and dynamics are estimates** until the build is measured (`airframe.aos7_evo()`): 1.0 kg,
  inertia from a point-mass model, ~15 N max thrust per motor → **T/W ≈ 6**. The X500's PX4 gains are
  far too aggressive for it (physics sanity: vx overshoot 33–37 %, tilt 51°); PX4 parameters for the
  AOS 7 are part of this change (airframe file + `PX4Gains` preset) and get re-validated by the sysID gate.
  **Done (ADR 0009):** airframe `22002_dn_aos7` + `aos7_gains()`, ESC map ω = 200 + 2400 u (hover
  u = 0.355, `MPC_THR_HOVER 0.35`), physics sanity passes, sysID gate Tier 1 vs Tier 2 passes on all four
  axes. The physical estimates above are unchanged.
- **Range sensing changes from one forward camera to a 4-sensor rig** (`dn_core/sensor_rig.py`): the
  local policy's 360° range map is now filled by measurements on all four sides, not only by the forward
  camera's memory. The observation meaning changes → `LocalNavSchema.version` bump, policies are retrained.
- **Indoor positioning**: GPS is meaningless indoors; the real drone needs flow + range (+ visual
  odometry later). The sim still gives the autonomy the true pose — a known gap, next step after this ADR.

## Measure (when the parts arrive)
Take-off mass (and per component), inertia (bifilar/trifilar pendulum), thrust and torque curve and motor
time constant on a thrust stand, sensor noise/ranges on real surfaces. Then replace the estimates in
`aos7_evo()` / `aos7_rig()` and repeat the sysID gate against real flight logs.
