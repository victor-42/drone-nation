# DroneNation demo: fly the AOS 7 EVO in Isaac Sim + PX4 like real hardware

One command starts Isaac Sim (GUI) with Pegasus and PX4 SITL in a generated indoor scene, the Micro
XRCE-DDS agent, the ROS 2 autonomy nodes and a browser GCS. You fly the drone yourself over MAVLink and
hand control to the autonomy whenever you like; avoidance layers, trained policies and planners can be
switched while it flies. Design and pitfalls: [ADR 0007](adr/0007-demo-stack.md).

## Start / stop

On the GPU workstation (Ubuntu 22.04, ROS 2 Humble, `~/dn_stack` from `tools/setup_workstation.sh`):

```bash
cd ~/IdeaProjects/drone-nation   # the workstation clone of main
tools/setup_demo.sh          # once: px4_msgs release/1.14 workspace + demo venv (idempotent)
tools/demo.sh                # scene seed 3, desktop GCS (tools/gcs.sh) pops up, web UI on http://127.0.0.1:8080
tools/demo.sh --random --split test      # random held-out scene
tools/demo.sh --seed 42 --avoidance policy:latest
tools/demo.sh --host 0.0.0.0 --gcs web   # pilot from the browser instead (Tailscale: http://100.80.165.27:8080)
```

Stop: `Ctrl-C` in that terminal, the **Stop demo** button (Scene & sim tab), or `tools/demo_stop.sh`.
All processes (Isaac, PX4, agent, nodes, desktop GCS) are stopped; logs stay in `$DN_RUNS_DIR/demo/logs/`.

Options (`tools/demo.sh --help`): `--rtf 1` (the sim never runs faster than real time; 0 = unlimited),
`--render-hz 30` (viewport frames per simulated second), `--camera follow|top|free`, `--headless`,
`--gcs desktop|web|none` (pilot link: the Rust desktop GCS - default, auto-built with `tools/setup_gcs.sh`
and falls back to `web` if missing -, the browser's own MAVLink panel, or none for QGroundControl),
`--no-profile`, `--gcs-url`, `--port`,
`--vehicle aos7|x500|iris` (default aos7, ADR 0009), `--instance i` (PX4 SITL instance i next to another
demo: XRCE udp 8888+i, topics /px4_i/fmu, GCS udp 18570+i; also set `ROS_DOMAIN_ID`, `--port`, `--demo-dir`).
Scripted check: `$DN_PY -m tools.demo_check --url http://127.0.0.1:<port> [--timeout-scale N]` (N > 1 when the
sim runs slower than real time).

Start-up takes ~25-60 s (Isaac + PX4); wait until the header shows `PX4 link ok` and
`sim: running`, then ~15 s more for the EKF before arming.

## What runs

```
 browser (web GCS) ──HTTP/WebSocket── dn_demo.launch (FastAPI + process supervisor)
                                         │  MAVLink (udp 18570, PX4 GCS link)  ──────────┐
                                         │  ROS 2 /dn/autonomy/command, /status, /map    │
 Isaac Sim GUI  dn_demo.sim_app  ── Pegasus X500 ── PX4 SITL v1.14.3 (instance 0) ◄──────┘
      │ ground truth (UDP)                               ▲ uXRCE-DDS (udp 8888, MicroXRCEAgent)
      ▼                                                  │
 dn_ros.nodes.sim_depth_node ──/dn/sensor/depth──► dn_ros.nodes.autonomy_node ──/dn/velocity_setpoint──►
                                                    (world model, behaviours,   dn_ros.nodes.px4_bridge_node
                                                     avoidance layer)            (executive, offboard)
```

- **Pilot side (MAVLink, no ROS):** the GCS link talks to PX4 directly, exactly like QGroundControl:
  heartbeat, telemetry, arm/disarm, take-off, land, return, hold, flight modes, parameter writes and
  `MANUAL_CONTROL` (virtual RC; PX4 SITL uses `COM_RC_IN_MODE=1`). It keeps working if every ROS
  process is down.
- **Autonomy side (ROS 2 Humble + uXRCE-DDS + px4_msgs release/1.14):** only the bridge commands PX4
  (`TrajectorySetpoint` velocity + yaw) and only while PX4 is in **Offboard**.
- **Simulated depth:** the Tier-1 depth-camera model ray-cast in the scene at the simulator's true pose,
  published as a PointCloud2 in the PX4 local frame. Not a rendered camera yet.

## Using the web GCS

**Pilot panel (left).** *Arm + take off* (PX4 Takeoff mode to the given altitude, default 1.3 m), Land,
Return, Hold, flight modes (Position, Altitude, Stabilized, Hold, Offboard). *Apply indoor parameter
profile* writes take-off/RTL altitudes and indoor speeds (also done automatically on every connect,
because PX4 SITL under Pegasus starts without saved parameters).
Manual control: tick **Keyboard sticks** (W/S forward/back, A/D left/right, Q/E yaw, R/F or ↑/↓ up/down,
Shift = full stick) or plug in a gamepad (mode 2: left stick throttle/yaw, right stick pitch/roll).
Fly in **Position** mode. Without input the sticks are neutral.
After landing, PX4 does not auto-disarm in this sim (see known issues): use **Disarm after touchdown**.

**Map (centre).** Scene ground truth (walls, furniture, bears = orange dots; operator view only), the PX4
estimate (blue triangle, purple in Offboard), the simulator's true pose (white ring), the trail, the
autonomy's world model (green = free, red = occupied), its path, sub-goal and goal. Click on the map to
send a go-to goal to the autonomy.

**Autonomy panel (right).**
- *Engage* (default on start): the bridge streams hold setpoints so PX4 accepts **Offboard**. Then select
  the **Offboard** flight mode in the pilot panel: the autonomy flies its current behaviour. Select any
  other mode (e.g. Position) to take control back - the autonomy stops commanding at once.
  *Autonomous take-off* lets the bridge request offboard, arm and climb by itself.
- *Behaviour*: Hold, Go to goal (click on the map), Search (classical frontier/next-best-view planner on
  the world model), Reset world model.
- *Local avoidance layer*: `none` (no avoidance, for comparison), straight + CBF shield, VFH+ + shield
  (default), `policy:latest` (newest trained policy; reloads by itself when a newer export appears) and
  every export/checkpoint of every run in `$DN_RUNS_DIR/local_nav` (the list rescans every 10 s). `.pt`
  checkpoints are exported to ONNX on the fly (into `$DN_RUNS_DIR/demo/exports`). A policy whose schema
  does not match is refused and the previous layer stays active.

**Tabs (bottom).** PX4 messages + GCS events + MAVLink inspector; **Training progress** (all runs with
state/stage/best metric/checkpoints/exports, metric curves, stages, eval reports, "use as avoidance");
**Scene & sim** (seed / split / random scene -> restarts Isaac + PX4 + nodes; viewport camera follow /
top / free; process status, logs, restart a single ROS node after editing its code; Stop demo).

Autonomy from a terminal (same topic the UI uses):
```bash
source tools/demo_env.sh
ros2 topic pub --once /dn/autonomy/command std_msgs/String '{data: "{\"op\": \"set_avoidance\", \"id\": \"straight_shield\"}"}'
ros2 topic pub --once /dn/autonomy/command std_msgs/String '{data: "{\"op\": \"goto\", \"x\": 2.0, \"y\": -1.0}"}'
ros2 topic echo /dn/autonomy/status
```

Scripted end-to-end check of a running demo through the web API (what a pilot does), with ground-truth
clearance per flight mode: `source tools/demo_env.sh && $DN_PY -m tools.demo_check`
(report in `$DN_RUNS_DIR/demo/checks/`).

## Feature status (2026-12-09, PC run, see `$DN_RUNS_DIR/demo/checks/`)

Verified on the workstation:
- [x] `tools/demo.sh` starts Isaac Sim GUI (on Victor's display :1), Pegasus X500, PX4 SITL, XRCE agent,
      3 ROS 2 nodes and the web GCS; `tools/demo_stop.sh` / Ctrl-C stops all of them.
- [x] GCS MAVLink link: telemetry (mode, armed, attitude, position, velocity, battery, GPS, landed state,
      status texts, command acks), parameter writes, indoor profile on connect.
- [x] Arm + take-off to 1.3 m (PX4 Takeoff mode), Position / Altitude / Hold / Return / Land / Offboard
      mode switches accepted by PX4.
- [x] Manual flight with virtual sticks (MANUAL_CONTROL): via the web socket (scripted) and via keyboard
      in the browser UI (strafe and yaw observed).
- [x] Pilot switches to Offboard -> autonomy flies (executive MISSION); go-to with VFH+ reached a goal
      3.5 m away (0.34 m final error) in scene 73693 (test split); min ground-truth clearance of the drone
      centre 0.85 m.
- [x] Runtime switch of the avoidance layer while flying: straight+shield, `policy:latest` (phase-3 run
      `p3_main_r2`, ONNX) flew a go-to leg; a `.pt` checkpoint was exported to ONNX on the fly and loaded.
- [x] Pilot take-over by selecting Position in the GCS: autonomy back to STANDBY within ~0.9 s (API
      polling resolution), drone stops.
- [x] Classical search behaviour: 12 viewpoints in 75 s, known area 35 -> 137 m², min clearance 0.45 m
      (robot radius 0.38 m).
- [x] Scene change from the UI/API (seeds 79452 val, 73693 test): Isaac + PX4 + nodes restart, GCS
      reconnects (~25 s).
- [x] Training progress view with the live phase-3 runs (curves, eval reports); new checkpoints appear
      in the avoidance list without restart (observed it000200 -> it000250 of `p3_main_r2` while running);
      `policy:latest` following a newer run is unit-tested.
- [x] Web GCS reachable over Tailscale with `--host 0.0.0.0` (checked from another tailnet machine).
- [x] Land + "Disarm after touchdown".

Not verified / missing:
- [ ] Gamepad (no gamepad attached to the test machine; code path = keyboard path).
- [ ] QGroundControl instead of the web GCS (`--no-gcs`); QGC is not installed. Note: other PX4 SITL
      instances on the machine (phase-3 evaluations) also send to udp 14550 with system id 1.
- [ ] Web GCS from Victor's laptop specifically (only another tailnet host was used). The web GCS has no
      authentication: bind it to 127.0.0.1 (default) or a trusted network only.
- [ ] Rendered depth / RGB camera of the drone (depth is the Tier-1 ray-cast model at the true pose); no
      object detector in the demo (bears are not "found" by the autonomy: `/dn/autonomy/objects` is always
      empty). The bears are in the Isaac stage (`/World/DNScene/Objects/teddy_bear_NN`, brown sphere
      placeholders with semantic label `teddy_bear`, no collider; scene USD v3); check a scene with
      `python -m tools.bear_check --seed 3` (pxr only) or `$ISAACSIM_PYTHON -m tools.bear_check --seed 3 --kit`.
      Live stage + RTX images: see *Bear check* below.
- [ ] Learned search scorer (only the classical planner is wired).

Known issues:
- PX4's land detector stays in `LANDING` after touchdown with the Pegasus X500 (thrust setpoint keeps
  toggling between 0.12 and 0.25 on the ground), so PX4 never auto-disarms. Use *Disarm after touchdown*
  (force disarm, only allowed when resting on the floor).
- PX4 v1.14 **Return** climbs above `RTL_RETURN_ALT` (observed 3.3 m) and flies straight home - not
  indoor-safe; walls/ceilings are not considered. Prefer Hold / Land / Position indoors.
- The sim real-time factor drops to ~0.5-0.8 while training jobs use the GPU (`[sim_app] ... real-time
  factor` in `logs/sim.log`); PX4 is lock-stepped, so everything just runs slower.
- Manual flight has no avoidance (like a real drone); the pilot can hit walls.

## Bear check

Live Isaac stage, loaded like the demo (`dn_sim.tier2.pegasus_world.add_scene`, used by `make_world`: scene
USD regenerated - a cached file whose content differs is replaced - and referenced at `/World/DNScene`, dome
+ sun light), check of every bear against `Scene.objects`, then RTX images (headless, no PX4):

    source ~/dn_stack/env.sh
    DN_RUNS_DIR=~/dn_runs/gcs/bears $ISAACSIM_PYTHON -m tools.render_bears --seed 3 [--vehicle] \
        --out ~/dn_runs/gcs/bears/render_v2
    DN_RUNS_DIR=~/dn_runs/gcs/bears $ISAACSIM_PYTHON -m tools.bear_check --seed 3 --kit   # check only

Output: `bear_<id>.png` (camera 1.3 m high, 1.5-2.5 m from the bear, free line of sight, yaw at the bear),
`drone_start.png` (take-off spot, 1.3 m, start yaw, 69 deg FOV), `drone_best.png` (same spot, yaw seeing most
bears), `overview.png` (top view), `bears.json` (check rows + camera poses). `--vehicle` spawns the X500 via
`make_world` (vehicle id 9, PX4 not launched). Exit code 0 = OK. ~2-3 min on the PC.

Last result (2026-12-10, seed 3 train, PC, Isaac Sim 5.1, `--vehicle`): live check OK - all 5 bears at
`/World/DNScene/Objects/teddy_bear_0N`, origin error 0.0000 m, visible, label `teddy_bear`, 7 sphere geoms,
no collider; bottoms 0.000 m (floor) and 0.738 m for #2 on the table top (support 0.738). In the images
all 5 are clearly recognisable caramel-brown teddy shapes (body, head, ears, arms, snout) with contact
shadows, standing on the floor next to the furniture (#2 on the purple table); the overview shows all 5 and
the X500 at the take-off spot at their scene positions. The demo's start view (yaw -7 deg) faces a wall
~1 m away; from the take-off spot only bear #1 is in view (yaw 95 deg). Cosmetic: the sun gives a
specular glare in the top view.
