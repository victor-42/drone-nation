# ADR 0006 – Demo stack: two links to PX4, switchable autonomy modules

**Context.** Victor wants to fly the X500 in Isaac Sim + Pegasus + PX4 SITL "like real hardware", in
selectable or random generated scenes, take control at any time, and switch autonomy modules
(avoidance layers, trained checkpoints, planners) at runtime, including runs the training agent produces
later.

**Decision.**
1. **Two independent links to PX4, as on a real vehicle.**
   - *Pilot / GCS*: a web GCS (`dn_demo.gcs_link` + `dn_demo.web`) talks MAVLink to PX4's GCS link
     (heartbeat, telemetry, arm/disarm, take-off, land, return, hold, mode changes, parameter writes,
     MANUAL_CONTROL as virtual RC from keyboard/gamepad). No ROS involved; it works with the autonomy
     side stopped or crashed.
   - *Autonomy*: ROS 2 Humble nodes talk to PX4 through the Micro XRCE-DDS agent with `px4_msgs`
     `release/1.14` (built in `~/dn_work/ros_ws`; `~/IdeaProjects/px4_bridge` has px4_msgs `main`,
     which does not match PX4 v1.14.3). Only `dn_ros.nodes.px4_bridge_node` commands PX4
     (`TrajectorySetpoint` velocity + yaw in OFFBOARD).
2. **Pilot in command.** The bridge's executive gets a `STANDBY` mode (additive to
   `dn_ros.executive`): once *engaged* it streams hold setpoints so the pilot can select **Offboard** in
   the GCS; then the autonomy flies. Any other mode chosen by the pilot (or a PX4 failsafe) is an
   immediate hand-over (`MANUAL`), after which the executive returns to `STANDBY` (not commanding).
   The executive never arms or requests modes from `STANDBY`; the old explicit start (`/dn/start`,
   offboard + arm + take-off by the bridge) still exists.
3. **Module manager in the autonomy node** (`dn_demo.autonomy` / `dn_demo.modules`, pure Python,
   unit-tested): avoidance layers `none | straight_shield | vfh | policy:<ref>` behind the deployable
   `act(obs)` interface of `dn_core.policy.local_nav_io`; policies are resolved with
   `dn_learning.registry.find_policy`, the registry is rescanned every 10 s, `policy:latest` /
   `policy:<run>:latest` reload automatically when a newer export appears, `.pt` checkpoints are
   exported to ONNX in a subprocess with a torch python. A failed load keeps the previous layer.
   Behaviours: hold, go-to (global path on the world model, unknown = free), classical search
   (`dn_core.planning` candidates + `ClassicalPlanner`). Commands arrive as JSON on
   `/dn/autonomy/command` (std_msgs/String; usable from the web UI and from `ros2 topic pub`).
4. **Simulator-only parts stay outside the autonomy**: the depth sensor is a separate node
   (`sim_depth_node`) that ray-casts the Tier-1 depth model at the simulator's ground-truth pose and
   publishes a PointCloud2 in the PX4 local frame; on hardware a depth driver replaces it. Isaac's main
   loop only steps the world, streams ground truth over UDP and moves the viewport camera.
5. **Frames.** Everything on the autonomy side is the PX4 local frame expressed in ENU (origin = EKF
   origin = take-off spot). The simulator writes the spawn pose (scene frame) to
   `$DN_RUNS_DIR/demo/session/current.json`; the sensor node and the UI add/subtract it. NED/FRD only
   in `dn_ros.px4_frames` and `dn_demo.gcs_link` (MAVLink decoding), as in ADR 0001.
6. **Scene changes restart Isaac Sim + PX4 + the ROS nodes** (process groups under
   `dn_demo.supervisor`); in-process stage swaps with Pegasus/PX4 are fragile and a restart takes
   ~30-60 s.

**Consequences / pitfalls found while building it.**
- Several PX4 SITL instances on one machine all send their GCS link to udp 14550 with the same
  MAV_SYS_ID, so a GCS listening on 14550 mixes vehicles (the phase-3 evaluation PX4 runs next to the
  demo). The GCS therefore connects to instance 0's own port (udp 18570); PX4 adopts the first sender
  as its partner.
- PX4 SITL under Pegasus runs in a fresh temp dir per launch (no persistent parameters); the GCS
  re-applies an indoor parameter profile on every connect (RTL altitude 60 m and 10 m/s manual speed
  are outdoor defaults; `NAV_MC_ALT_RAD` 0.8 m ends a 1.3 m take-off at 0.5 m).
- With a lock-stepped simulator slower than real time, the XRCE-DDS time-sync offset lags the drifting
  clocks by seconds and PX4 refuses offboard ("Switching to OFFBOARD is currently not available").
  The bridge sends timestamp 0 = "stamped by PX4 on receipt".
- Rendering every physics step halves the real-time factor on a shared GPU; the sim app renders at a
  configurable rate of simulated time (default 30 Hz).
