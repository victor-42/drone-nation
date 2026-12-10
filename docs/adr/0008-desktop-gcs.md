# ADR 0008 – Desktop GCS (Rust/egui) with MAVLink, Zenoh and sim control

**Context.** The demo's web GCS (ADR 0007) was enough to fly the sim, but Victor wants a ground station that
works the same for the simulator and the real drone, runs natively on the workstation/laptop without a ROS
install, survives a dead autonomy, records everything, and still exposes the sim-only tooling (scene
manager, process restarts, training progress). Isaac Sim needs the GPU, which is often busy (training) or
unavailable (driver/library mismatch until a reboot), so GCS work also needs a GPU-free simulator.

**Decision.**
1. **Native Rust/egui application** (`gcs/`): `dn-gcs-core` (GUI-free, unit-tested: links, state, map,
   health/authority, recording/replay, waypoint missions, navball math), `dn-gcs` (eframe/egui desktop app),
   `dn-gcs-cli` (headless probes and scripted flights against the same core, used for automated checks).
2. **MAVLink straight to PX4 for the pilot** (UDP/TCP/serial, MAVLink 2 `common`): arm, modes, take-off/land,
   virtual sticks (`MANUAL_CONTROL` from keyboard/gamepad), telemetry, parameters, `.tlog` recording. This
   link alone makes the vehicle flyable; it is flight-critical, the others are not. PX4 adopts the first UDP
   sender as its partner, so the profiles send from a fixed local port.
3. **ROS link over Zenoh** (`zenoh-bridge-ros2dds` on the vehicle/sim, pure-Rust `zenoh` in the GCS, CDR
   decoded in the GCS): autonomy/executive status, maps, coverage, objects as JSON / `nav_msgs` messages,
   commands on `/dn/autonomy/command`; versioned interface (`docs/GCS_INTERFACE.md`, `iface: 1`). No ROS
   install on the GCS machine; only the routed topics cross the link.
4. **Pilot in command**: the autonomy flies only in Offboard, which only the pilot selects; any other mode is
   an immediate take-over (executive STANDBY). Map click / waypoints only send autonomy go-to goals.
5. **Sim control API** (`/simctl/v1`, HTTP/JSON on the demo supervisor): scene, ground truth, processes, logs,
   training runs. Sim panels appear only while it answers; ground truth is operator display/evaluation only
   and never reaches the autonomy.
6. **SIH backend for GPU-free testing** (`tools/demo.sh --sim sih`): PX4's built-in SIH physics replaces Isaac
   + Pegasus behind the same session/ground-truth contract, so the ROS nodes, the GCS and the evaluation
   tools run unchanged. No rendering and no collisions with the scene (clearance is evaluated from ground
   truth instead); EKF2 noise parameters matched to SIH's sensor noise.
7. **Software OpenGL fallback**: `tools/gcs.sh` restarts the GCS with Mesa (llvmpipe) when the GPU driver
   cannot create a context.

**Consequences.** One GCS binary for sim and hardware (profiles differ only in endpoints); the GCS keeps
flying the vehicle when ROS/the autonomy is down; GCS changes are testable headless (`dn-gcs-cli`) and
without a GPU (SIH). SIH is not a flight-dynamics reference: physics questions still need Isaac. The ROS
interface is versioned and must stay additive within v1.
