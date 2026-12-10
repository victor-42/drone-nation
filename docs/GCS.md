# Desktop GCS (Rust / egui)

The DroneNation ground control station: one native program for the simulator and the real drone, with
two independent links (MAVLink straight to PX4 for the pilot, a Zenoh link to the ROS 2 autonomy) plus the
sim-only control API. Interface: [GCS_INTERFACE.md](GCS_INTERFACE.md); decision record:
[ADR 0011](adr/0011-desktop-gcs.md).

```
gcs/crates/dn-gcs-core   GUI-free core: MAVLink link + vehicle state, ROS/Zenoh link, sim control client,
                         map model, health/authority, recording/replay, waypoint missions, navball math
gcs/crates/dn-gcs        the desktop app (egui/eframe)
gcs/crates/dn-gcs-cli    headless: probe, scripted flight checks, autonomy go-to flights, fake PX4, tlog-info
gcs/config/gcs.toml      profiles (sim, sih, real) and parameter profiles (built in; override with
                         ~/.config/dn-gcs/gcs.toml or --config)
```

## Install

```bash
tools/setup_gcs.sh            # zenoh-bridge-ros2dds -> ~/dn_stack/bin, then cargo build --release of gcs/
tools/setup_gcs.sh --no-bridge  # only build
```

Needs a Rust toolchain (rustup, or the user-space `~/.local/rust-1.91/env.sh` on the workstation - no sudo
there). Binaries: `gcs/target/release/dn-gcs` and `gcs/target/release/dn-gcs-cli`. The vehicle/sim side of
the ROS link is `zenoh-bridge-ros2dds` (started by `tools/demo.sh`, process `zenoh`).

## Start

**Isaac Sim demo (GPU)** - PX4 SITL instance 0:

```bash
tools/demo.sh --no-gcs        # Isaac + Pegasus + PX4 + ROS nodes + zenoh bridge; PX4's GCS link left to us
tools/gcs.sh                  # profile "sim": udpout:127.0.0.1:18570@24570, zenoh tcp/127.0.0.1:7447, simctl :8080
```

**GPU-free SIH demo** - PX4's built-in SIH physics (no rendering, no collisions with the scene; the simulated
depth sensor still ray-casts the generated scene), instance 2 so it can run next to an Isaac demo:

```bash
ROS_DOMAIN_ID=42 tools/demo.sh --sim sih --instance 2 --demo-dir ~/dn_runs/gcs/demo_sih --no-gcs \
    [--zenoh-listen tcp/127.0.0.1:7449]          # another port if a second demo already uses 7447
tools/gcs.sh --profile sih [--zenoh tcp/127.0.0.1:7449]
```

**Real drone**: `tools/gcs.sh --profile real` (telemetry endpoint and Zenoh address in
`~/.config/dn-gcs/gcs.toml`; the sim panels stay hidden because no sim control API answers).

**Replay** of a recorded session: `tools/gcs.sh --replay ~/dn_runs/gcs/recordings/<session>`.

Notes:
* **One GCS per PX4 at a time.** PX4 v1.14 adopts the first UDP sender (address *and* port) as its GCS
  partner for its whole lifetime. The profiles therefore send from a fixed local port
  (`udpout:host:port@local_port`, sim 24570, sih 24572): the CLI and the desktop GCS can take turns
  without restarting PX4, but not run at the same time (the second one gets "cannot bind local port").
  A tool that talks to PX4's GCS port from another port (e.g. a pymavlink script) steals the link until
  PX4 restarts.
* `tools/gcs.sh` falls back to Mesa software OpenGL when the GPU driver cannot create a context (e.g. driver
  /library version mismatch after an update without reboot). Force with `DN_GCS_GL=software`.
* Headless: `gcs/target/release/dn-gcs-cli --profile sih probe` (one JSON snapshot of all links),
  `... flight` (scripted take-off / modes / sticks / ROS / offboard / land check), `... goto` (below).

## Panels

* **Top bar**: IN CONTROL badge (pilot / autonomy / failsafe, from the MAVLink mode refined by the executive
  status), MAVLink rate/RTT/loss, ROS/Zenoh RTT, armed, mode, landed state, battery, sim state + scene,
  recording. Alert strip below (pre-flight problems, link loss, avoidance-layer errors).
* **Pilot (left)**: navball, Arm / Force disarm / Arm + take off (height) / Land, flight-mode buttons, virtual
  sticks (keyboard / gamepad), pre-flight checks, vehicle values.
* **Autonomy (right)**: executive (Engage / Disengage / autonomous take-off), behaviour (hold / go-to /
  search), local avoidance layer (all modules incl. trained policies, activate at runtime), node health
  (topic age / rate), sim processes (restart), autonomy events.
* **Map (centre)**: see below.
* **Bottom tabs**: PX4 messages, MAVLink inspector, parameters (read/write, the `indoor` profile is written on
  connect for the sim profiles), training progress (sim), scene & sim (scene change / random scene, camera,
  logs, stop demo), recording, help.

## Keyboard sticks

Enable "Keyboard sticks" in the pilot panel. W/S forward/back, A/D left/right, Q/E yaw, R/F (or arrow
up/down) climb/descend, Shift = full stick. Fly in Position mode. No input for 0.5 s = neutral sticks.
A gamepad (gilrs) works the same way and wins when its sticks move.

## Map: go-to and waypoints

The map shows the PX4 local frame (ENU, origin = EKF origin). Drag = pan, wheel = zoom, "fit" re-frames.

* **Click** (click mode "autonomy go-to") = one autonomy go-to: `{"op": "goto", "x", "y"}` on
  `/dn/autonomy/command`. The autonomy plans on its own map (unknown = free) and flies with the selected
  avoidance layer - only in **Offboard** (Engage in the autonomy panel, then select Offboard).
* **Waypoints**: **Shift-click** (any click mode) or click mode "add waypoint" appends a waypoint (numbered
  yellow circles, dashed line). The waypoint bar under the toolbar shows the state and has **▶ start**,
  **■ stop** (autonomy holds), **undo last**, **clear**. The sequencing lives in the core
  (`dn_gcs_core::waypoints::WaypointMission`) and is shared with `dn-gcs-cli goto`: each waypoint is sent as an
  autonomy go-to; an intermediate one counts as passed within 0.5 m, the last one within 0.35 m (the
  autonomy's arrive radius) or when the autonomy reports it reached it; a go-to that the autonomy does not
  show after 2 s is re-sent, one it gives up on is retried twice; a leg longer than 90 s fails the mission.
  Mission events go to the PX4 messages log.
* **Layers**: floor plan (sim scene or a floor-plan file), occupancy (autonomy map), coverage (seen by the
  camera), bear hypotheses (what the autonomy believes), trajectory, path/goal, search candidates, simulator
  true pose (white circle), 1 m grid, and **"bears: SIM GROUND TRUTH (not known to the drone)"** - the true
  bear positions from the sim scene, **off by default**, drawn as magenta "GT" diamonds.
* **Frames**: the sim scene is drawn at `scene - spawn + home`, where `home` = PX4 HOME_POSITION (the
  take-off spot in the local frame). PX4's local origin is the EKF origin - in SITL the first, noisy GPS fix,
  measured 0.1-0.8 m away from the take-off spot in SIH - so "scene minus spawn" alone (ADR 0001's
  assumption) puts the floor plan off by that much. The simulated depth sensor likewise places its cloud with
  the vehicle's own position estimate (`dn_demo.sensing.local_frame_offset`), like a real body-mounted camera.

## Navball

The pilot panel (left) starts with a navball: an attitude sphere seen **from behind the aircraft looking
forward**. The yellow aircraft symbol in the centre is fixed; the sphere (sky/ground, horizon, pitch ladder,
heading marks) rotates opposite to the vehicle, exactly like an aircraft attitude indicator.

Code: math in `gcs/crates/dn-gcs-core/src/navball.rs` (GUI-free, unit-tested), painter in
`gcs/crates/dn-gcs/src/navball.rs`, placement in `panels.rs::attitude_ball`.

### Data sources and frames (ADR 0001)

| item | source | frame |
|---|---|---|
| attitude | MAVLink `ATTITUDE` roll/pitch/yaw (`VehicleState::roll/pitch/yaw_ned`, `attitude()`) | body FRD -> world NED, ZYX Euler; roll right +, pitch nose-up +, yaw clockwise from north |
| prograde | `LOCAL_POSITION_NED` velocity, stored as `velocity_enu` | ENU -> NED via `[e,n,u] -> [n,e,-u]` |
| goal | `/dn/autonomy/status.goal` (PX4 local ENU) minus vehicle `position_enu` (fallback: autonomy `position`) | ENU -> NED as above; a 2-element goal gives a horizontal direction |

Rotation `R = Rz(yaw)·Ry(pitch)·Rx(roll)` (body -> NED). A world direction `d` (NED) is projected with
`b = Rᵀ·d` (body FRD) to screen `x = b_y` (right), `y = -b_z` (up), `depth = b_x`; the point is on the visible
front hemisphere if `depth >= 0` (orthographic projection, unit sphere radius = ball radius). The sky/ground
fill uses the inverse (`unproject`): every vertex of a polar screen mesh is mapped back to a world direction
and coloured by the sign of its NED down component.

### Sign conventions (tested)

* **Heading**: the horizon mark under the centre is the compass heading (0 = N, 90 = E). Level, heading N:
  north horizon point at the centre, east at the right rim, west at the left rim, south behind. Heading E
  (yaw = 90°): east at the centre, north at the left rim.
* **Pitch up θ**: the horizon point ahead moves **down** to `y = -sin θ`; the +θ ladder bar is at the centre.
  Pitch down moves the horizon up.
* **Roll right φ** (right wing down): the horizon rotates **counter-clockwise** on screen by φ - its right
  end rises (`y = +sin φ` at the right rim), its left end sinks; the zenith tilts to the left. This is the
  standard attitude-indicator picture (in a right bank the ground rises on the right, where the wing
  points). "Roll right tilts the horizon left" = the horizon's left side goes down.
* **Prograde**: forward level flight -> centre; climbing -> above centre; sliding right -> right of centre.
  Hidden below 0.2 m/s (`PROGRADE_MIN_SPEED`).
* **Goal**: goal straight left of the nose -> left edge (`x = -1`); straight ahead -> centre; below -> below
  centre. Hidden closer than 0.1 m or when the autonomy status is stale/has no goal.
* Markers whose direction is behind the vehicle (`depth < 0`) are clamped to the rim in the same screen
  direction (straight behind -> bottom of the rim) and drawn dimmed/hollow.

### Graphics

* Sky: blue (`#5CA0DE` at the horizon -> `#2256A0` at the zenith); ground: brown (`#96643A` -> `#54341C`);
  limb darkened for a 3-D look.
* Horizon: white 2 px. Faint latitude circles every 10° and meridians every 30°.
* Pitch ladder at the current heading: bars every 10° (wider at multiples of 30°), labels at ±30/±60.
* Heading ticks on the horizon every 10° (longer every 30°), labels N (red) / E / S / W and the numbers 30,
  60, 120, ... every 30° (hidden near the limb).
* Yellow heading index at the top of the bezel; fixed yellow "W" aircraft symbol + centre dot.
* Prograde: green circle with three ticks (left/right/up). Goal: magenta diamond.
* Readout below: `roll ±x.x°  pitch ±x.x°  hdg nnn°` plus a small marker legend (legend symbols are dimmed
  when the marker is currently unavailable).
* No `ATTITUDE` yet: grey disk "no attitude"; attitude received but link lost: ball dimmed, "stale".

### Fake PX4

`mav/fake.rs` leans into its motion (pitch = -atan(0.1·v_fwd), roll = atan(0.1·v_right), 0.3 s first-order
lag) and sends roll/pitch in `ATTITUDE`, so the navball visibly moves when flying the fake PX4 with the
sticks (`dn-gcs-cli fake-px4` + GCS).

### Testing

`cargo test -p dn-gcs-core navball` - unit tests on the pure math: level/heading N, pitch up (horizon
`y = -sin 20°`), roll right 30° (right horizon point `(cos φ, sin φ)`, line angle `+φ`, zenith left), heading
E, project/unproject round trip, orthonormal rotation, ENU<->NED velocity conversion, prograde, goal, rim.
The fake-PX4 integration test (`mav::tests::connect_telemetry_arm_takeoff_land_with_fake_px4`) checks that
forward stick gives a nose-down `ATTITUDE`. Visual check on the SIH demo: see "Verification" below.

## Room test (room-to-room navigation)

`tools/gcs_room_test.py` checks that the GCS gets the drone from one room into another through a door, with
the same commands as the map:

1. picks start (= the scene spawn) and a target in another room from the generated scene (ground truth is
   used **only** to choose and to evaluate): reachable through a door, >= 0.8 m body clearance, 3-7 m
   reference path (`dn_core.planning` distance field on the `FlightEnvelope` free space, robot radius 0.24 m = AOS 7);
2. restarts the scene (POST `/simctl/v1/scene`) so the vehicle rests on the spawn;
3. runs `dn-gcs-cli goto`: connect, pre-flight, arm + take-off 1.3 m, avoidance layer, Engage + Offboard,
   the `WaypointMission` (one go-to = `--method direct`, or door waypoints: 0.8 m in front of the door centre,
   the door centre, 0.8 m behind it, the target = `--method waypoints`), settle, pilot take-over (Position),
   Land, touchdown-disarm retry; records MAVLink `LOCAL_POSITION_NED` and the sim ground truth
   (`/simctl/v1/state` `gt`) at 20 Hz;
4. evaluates the ground-truth trajectory: **success** = final (landed) position in the target room and
   within 0.5 m of the target, min clearance >= 0, landed and disarmed; **nav_success** = the same with the
   hover position just before Land (excludes the landing drift of SIH); min clearance = min over samples of
   (distance from the drone centre to the nearest cell occupied at cruise height in the GT height map) -
   0.24 m; also time, path length, final error, PX4-estimate-vs-GT error.

```bash
# PC, SIH demo running (see Start; here with zenoh on 7449)
$DN_PY -m tools.gcs_room_test --profile sih --zenoh tcp/127.0.0.1:7449 --method waypoints --repeat 3
$DN_PY -m tools.gcs_room_test --pick-only                     # just the chosen start/target
$DN_PY -m tools.gcs_room_test --report <dir>/cli_report.json  # re-evaluate a recorded flight
```

Results: `~/dn_runs/gcs/room_test/<timestamp>/{result.json, cli_report.json, cli.log}`, with `--repeat` also
`summary-<timestamp>.json`. Tests of the pure functions: `tests/test_gcs_room_test.py`.

### Last result (2026-12-10, PC, SIH, scene seed 3 train, VFH+ avoidance)

Start = spawn (4.23, 2.33) in room 2, target (2.78, 6.73) in room 1 through the door at y = 4.53,
x 1.84-3.35 (reference path 5.0 m, target clearance 1.87 m). Door waypoints (2.60, 3.73), (2.60, 4.53),
(2.60, 5.33), then the target.

| method | runs | strict pass | notes |
|---|---|---|---|
| waypoints (door) | 7 (3 + 4) | **6/7** | last batch 4/4: final (landed) error 0.16-0.39 m, hover error 0.18-0.32 m, min clearance 0.17-0.42 m, go-to sequence 7.3-8.6 s, 6.2-6.9 m; the failure: drift 0.8 m after the pilot take-over (Position) |
| direct (one go-to) | 3 (+2 before the fixes) | 1/3 | VFH cuts the door jamb: min clearance 0.20 / -0.03 / 0.01-0.02 m; one take-off fell back to Manual (SIH baro/compass timeouts under CPU load) |

Last run (`~/dn_runs/gcs/room_test/20261210-125349/result.json`): success, final error 0.16 m (landed in
room 1), hover error 0.18 m, min clearance 0.37 m, airborne 31.4 s / 8.0 m (incl. take-off and landing),
waypoint sequence 8.2 s / 6.9 m, PX4 estimate vs ground truth 0.07 m mean / 0.16 m max.

What had to be fixed to get there: PX4 kept its first UDP partner (fixed local port), scene/local frames
(EKF origin != take-off spot: HOME_POSITION shift in the GCS, depth cloud placed with the estimate), SIH
EKF2 noise model (IMU noise), settle at the goal before the take-over. Remaining SIH weak points: the
horizontal hold wanders +-0.3 m and PX4 Position/Land can drift 0.3-0.8 m after the take-over (estimated
velocity bias); the single go-to's corner cutting at doors is an autonomy (VFH sub-goal) issue.

## Verification / parity checklist

Status after the 2026-12-10 session (SIH backend on the PC, Isaac not run).

| item | status |
|---|---|
| `tools/setup_gcs.sh` build (Rust 1.91 user space), `cargo test` / clippy | verified |
| SIH demo + `tools/gcs.sh --profile sih` (Mesa fallback available; GPU driver OK after the reboot) | verified |
| MAVLink link, reconnect CLI <-> GUI without restarting PX4 (fixed local port) | verified |
| ROS/Zenoh link (status, map, coverage, ping RTT), on a non-default port (`--zenoh`) | verified |
| sim control: scene restart, ground truth, scene floor plan on the map | verified |
| GUI buttons by real mouse clicks: Arm + take off, Engage, Offboard, Position, Land, Disarm after touchdown | verified |
| map click go-to (real click) - goal reached, 0.08 m from the target (ground truth) | verified |
| waypoints: shift-click x3 + start through the door (GUI) and `dn-gcs-cli goto` (room test) | verified |
| navball: roll right -> horizon counter-clockwise, pitch up -> horizon down, heading labels | verified (screenshots) |
| keyboard sticks (Position) | works, but see open issue: one run kept a full right stick after the key release |
| IN CONTROL badge pilot / autonomy / PX4 auto | verified |
| Isaac Sim backend (`--profile sim`) | **not verified** this session |
| gamepad, sound, replay, real drone profile | **not verified** this session |

Open issues:
* **Stuck keyboard stick (unexplained)**: in the GUI test, after XTest Shift+D (1.3 s) the GCS kept a right
  stick for ~40 s (vehicle flew 40 m east in Position mode through the - non-colliding - SIH walls) until
  "Keyboard sticks" was unticked; a repeat on the ground did not reproduce it. A stick watchdog (neutral after
  a long unchanged deflection / on focus loss) is not implemented.
* Engage while PX4 is still in Takeoff makes the autonomy hold at the current (low) height: Engage after
  the take-off has finished.
* SIH hover wander and post-take-over drift (above); direct go-to door corner cutting (above).
