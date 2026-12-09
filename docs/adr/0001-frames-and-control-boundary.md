# ADR 0001 – Frames and the control boundary

**Decision.** Internally everything is ENU-like world (z up) and FLU body; yaw is CCW from +x.
The only place that knows about PX4's NED/FRD is `dn_ros.px4_frames`. The control boundary is a
PX4 `TrajectorySetpoint` with velocity + yaw (or yaw rate), sent in offboard mode at 20–50 Hz.

**Why.** Lessons §4: "let the flight controller fly". Velocity setpoints are what NavRL, the ZJU
safety-shielded work and the HUST risk-guided work deploy successfully; nobody who reached real
flight learned attitude or thrust for this task. Keeping one internal convention and converting at a
single boundary avoids sign bugs spreading through the code base.

**Consequences.** Tier 1 needs a model of PX4's velocity loop (`dn_sim.vehicle.px4_like`) that is
calibrated against PX4 SITL (sysID gate, phase 1). Yaw is commanded independently of translation, so
the camera can look somewhere else than where the drone flies.
