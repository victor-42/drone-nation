# GCS ⇄ drone interface (version 1)

The desktop GCS (`gcs/`, [GCS.md](GCS.md), [ADR 0011](adr/0011-desktop-gcs.md)) talks to the vehicle over two
independent links plus, in simulation only, a third control API:

| link | transport | purpose | flight-critical |
|---|---|---|---|
| MAVLink | UDP / TCP / serial, MAVLink 2 `common` | pilot: arm, modes, take-off/land, virtual sticks, telemetry, parameters | **yes** – the GCS is fully flyable with this link alone |
| ROS link | Zenoh (`zenoh-bridge-ros2dds` on the vehicle ⇄ pure-Rust `zenoh` in the GCS) | autonomy information and control (this document) | no |
| sim control | HTTP/JSON, `/simctl/v1` on the demo supervisor | scene manager, processes, logs, training runs | no (sim only) |

## Versioning rules

* **Major version** `INTERFACE_VERSION = 1` (Rust: `dn_gcs_core::ros::interface`, Python: `dn_demo.autonomy.GCS_IFACE`).
  Every JSON status message carries `"iface": 1`; commands carry it too (optional for senders).
* **Additive changes** (new fields, new topics, new command ops) keep the major version. Receivers ignore
  unknown fields and tolerate missing ones.
* **Breaking changes** (renamed/removed fields, changed units/frames/meaning) bump the major version. The GCS
  shows "uses GCS interface vN, this GCS supports v1: update the GCS" and keeps working on MAVLink.
* Messages without `iface` are the pre-GCS web-dashboard format ("v0"): still decoded, the v1-only panels
  (coverage, objects, "since" times, RTT) stay empty.
* Standard ROS messages are used where they exist (`nav_msgs/OccupancyGrid`); everything else is JSON in
  `std_msgs/String` so no custom message package is needed on either side (the GCS has no ROS install).

## Frames and units

All positions are the **PX4 local frame expressed in ENU** (x east, y north, z up; origin = EKF origin =
take-off spot), metres, radians, yaw CCW from east (ADR 0001). NED/FRD never appears in this interface.
Times: `stamp`, `*_since`, event `t` are Unix wall-clock seconds of the vehicle computer.

## Transport: Zenoh

* Vehicle/sim: `zenoh-bridge-ros2dds -c configs/zenoh/bridge.json5 -l tcp/<addr>:7447` (router mode,
  started by `tools/demo.sh` as process `zenoh`; on the drone with `-l tcp/0.0.0.0:7447` on the WiFi).
  The config routes **only** the topics below (no `/fmu/*`, no point clouds).
* GCS: Zenoh peer, multicast scouting off, connects to the configured endpoint (`profiles.<p>.zenoh`).
* Key expression = ROS topic without the leading `/` (`/dn/autonomy/status` → `dn/autonomy/status`); with a
  bridge namespace `-n /drone1` the GCS config sets `zenoh_prefix = "drone1"`.
* Payload = the DDS serialized data unchanged: 4-byte CDR encapsulation header (`00 01 00 00`, little endian)
  + CDR body. The GCS decodes `std_msgs/String` and `nav_msgs/OccupancyGrid` itself (`ros/cdr.rs`).

## Topics (vehicle → GCS)

| topic | type | rate | publisher |
|---|---|---|---|
| `/dn/autonomy/status` | std_msgs/String (JSON) | 4 Hz | `dn_ros/nodes/autonomy_node.py` |
| `/dn/executive/status` | std_msgs/String (JSON) | 5 Hz | `dn_ros/nodes/px4_bridge_node.py` |
| `/dn/autonomy/map` | nav_msgs/OccupancyGrid | 1 Hz | autonomy node (occupancy) |
| `/dn/autonomy/coverage` | nav_msgs/OccupancyGrid | 0.5 Hz | autonomy node (coverage) |
| `/dn/autonomy/objects` | std_msgs/String (JSON) | 1 Hz | autonomy node (object belief) |
| `/dn/sensor/detections` | std_msgs/String (JSON) | 5 Hz | `dn_ros/nodes/sim_depth_node.py` (sim) / detector |
| `/dn/gcs/pong` | std_msgs/String (JSON) | on ping | autonomy node |

### `/dn/autonomy/status`
```json
{"iface": 1, "node": "dn_autonomy", "stamp": 1796856047.2,
 "behaviour": "goto", "behaviour_since": 1796856040.0, "behaviours": ["hold", "goto", "search"],
 "avoidance": "vfh", "avoidance_since": 1796855000.0, "avoidance_path": null, "avoidance_error": null,
 "loading": null, "last_error": null,
 "position": [0.1, 0.2, 1.3], "yaw": 0.5, "goal": [2.0, -1.0, 1.3], "subgoal": [1.0, -0.4, 1.3],
 "hold_point": null, "path": [[0.1, 0.2], [2.0, -1.0]],
 "candidate_kind": "frontier", "n_candidates": 12,
 "candidates": [{"x": 2.0, "y": -1.0, "yaw": 0.3, "kind": "frontier", "selected": true}],
 "v_cmd": [0.4, -0.2, 0.0], "action": [0.4, -0.2, 0.0], "known_area_m2": 35.2, "seen_area_m2": 12.0,
 "plan_ms": 40.0, "step_ms": 1.2, "n_depth": 1234, "odom_age": 0.01,
 "shield": {"interventions": 4, "steps": 1000},
 "events": [{"t": 1796856040.0, "text": "goto (2.0, -1.0, 1.3)"}],
 "modules": [{"id": "vfh", "label": "VFH+ + CBF shield", "kind": "baseline", "path": null, "run": null,
              "run_state": null, "created": null}]}
```
`modules` = every selectable avoidance layer (baselines, `policy:latest`, each export/checkpoint of each run
in the registry; rescanned every 10 s). `shield.*` is `null` for layers without a counting shield.
`candidates` = the last search planner candidates (≤ 40), `selected` = the one being flown to.

### `/dn/executive/status`
```json
{"iface": 1, "node": "dn_px4_bridge", "stamp": 1796856047.2,
 "mode": "mission", "mode_since": 1796856041.0, "engaged": true, "in_control": "autonomy",
 "nav_state": "offboard", "armed": true, "streaming": true, "estimate_age": 0.01, "setpoint_age": 0.03,
 "position": [0.1, 0.2, 1.3], "n_odom": 52311, "events": [{"t": 1796856041.0, "text": "offboard -> MISSION"}]}
```
`mode` ∈ `idle prestream arming takeoff mission hover_failsafe landing manual done standby`
(`dn_ros.executive.Mode`). `in_control` = `autonomy` while the executive commands PX4 (mission, takeoff,
landing, hover_failsafe, …) **and** PX4 is in offboard/auto-land, else `pilot`. The GCS's "IN CONTROL"
badge is derived from the MAVLink mode first (authoritative, works without this link) and refined with this.

### `/dn/autonomy/map` and `/dn/autonomy/coverage` (nav_msgs/OccupancyGrid)
`header.frame_id = "dn_local"` (PX4 local ENU), `info.origin` = corner of cell (0, 0), identity orientation,
row-major with x fastest.
* map: `-1` unknown, `0` free, `100` occupied (2.5D slab occupancy, 2× coarsened, max-pooled).
* coverage: `-1` no depth surface known, `0` surface known but not yet seen by the RGB camera within
  detection range, `100` seen (searched).

### `/dn/autonomy/objects`
```json
{"iface": 1, "stamp": 1796856047.2, "frame": "dn_local",
 "objects": [{"id": 3, "class": "teddy_bear", "position": [2.1, 0.4, 0.3], "confidence": 0.82,
              "confirmed": false, "n_detections": 4, "n_close": 1, "closest_view_m": 2.9}]}
```
Object belief hypotheses (`dn_core.mapping.belief.ObjectBeliefMap`), fed by `AutonomyCore.on_detections`
from `/dn/sensor/detections` (below) - this is the operator's "registered / written down" view of what the
autonomy itself believes, as opposed to the GCS's own privileged "should have seen" layer (built from the
sim's ground truth directly, never sent to the vehicle). `n_close` = detections from inside
`confirm_range`; `closest_view_m` = the nearest distance it was ever detected from (`null` before the first
detection).

### `/dn/sensor/detections`
```json
[{"class": "teddy_bear", "confidence": 0.9, "position": [2.1, 0.4, 0.3]}]
```
std_msgs/String JSON list, 5 Hz, PX4 local frame. In the sim, published by `dn_ros/nodes/sim_depth_node.py`
(`NoisyGTDetector.visible`): a bear is in this list exactly when it is inside the front camera's cone and
range **and** enough of it is unobstructed (line of sight through the height field) - the geometric
capability of a modern CV object detector, with no position noise, confidence model or false positives
(unlike `NoisyGTDetector.detect`, used by the training environments). On the real drone this is published
by whatever runs the actual detector; `AutonomyCore` never sees a true bear position, only this list.

### `/dn/gcs/pong`
`{"iface": 1, "id": 17, "t": 1796856047.1, "node": "dn_autonomy"}` – echo of a `ping` command. The GCS
pings every 2 s and shows the round trip (GCS → bridge → DDS → node → back) as the ROS link latency.

## Commands (GCS → vehicle): `/dn/autonomy/command` (std_msgs/String JSON)

| op | fields | handled by | effect |
|---|---|---|---|
| `set_avoidance` | `id` (module id from `modules`) | autonomy | load the layer in the background; on failure the previous layer stays, `avoidance_error` is set |
| `set_behaviour` | `name` ∈ `behaviours` | autonomy | hold / goto (needs a goal) / search |
| `goto` | `x`, `y`, optional `z` (local ENU, m) | autonomy | set goal and behaviour goto (flies only in Offboard) |
| `reset_map` | – | autonomy | clear world model |
| `refresh_modules` | – | autonomy | rescan the run registry now |
| `engage` / `disengage` | – | bridge | stream hold setpoints so the pilot may select Offboard / stop |
| `start` | – | bridge | autonomous take-off (bridge requests offboard + arm) |
| `ping` | `id`, `t` | autonomy | reply on `/dn/gcs/pong` |

Example: `{"op": "goto", "x": 2.0, "y": -1.0, "iface": 1}`. The same topic is used by the web dashboard and
`ros2 topic pub` (docs/DEMO.md).

## Sim control API v1 (HTTP/JSON, sim only)

Served by the demo supervisor (`dn_demo/web/server.py`, same port as the web dashboard, default
`http://127.0.0.1:8080`). The GCS shows its sim panels only while `GET /simctl/v1/info` answers with
`{"api": "dn.simctl", "version": 1}`.

| method | path | body / answer |
|---|---|---|
| GET | `/simctl/v1/info` | `{"api", "version", "features", "procs", "logs"}` |
| GET | `/simctl/v1/state` | `{"t", "session": {seed, split, spawn, ready, ...}, "gt": {"p", "q", "v"} \| null, "launcher": {"state", "procs"}}` |
| GET | `/simctl/v1/scene` | scene JSON (`dn_sim.scenes.export.scene_to_dict`) + `session`; floor plan for the map (spawn = PX4 local origin) |
| POST | `/simctl/v1/scene` | `{"seed": int \| null \| "random", "split": "train" \| "val" \| "test" \| null}` → restart Isaac + PX4 + nodes |
| POST | `/simctl/v1/camera` | `{"mode": "follow" \| "top" \| "free"}` |
| GET | `/simctl/v1/logs/{name}?n=120` | `{"name", "text"}` (sim, bridge, autonomy, depth, xrce, zenoh) |
| POST | `/simctl/v1/procs/{name}/restart` | restart one ROS node (bridge, autonomy, depth) or the zenoh bridge |
| POST | `/simctl/v1/shutdown` | stop the whole demo |
| GET | `/simctl/v1/runs`, `/simctl/v1/runs/{task}/{id}`, `/simctl/v1/reports` | training progress (`dn_demo.progress`) |

Ground truth (`gt`) and the scene (incl. bear positions) are operator information from the simulator; they are
never sent to the autonomy (privileged-information rule). The scene's `objects` (id, class, position = centre,
size, placement, room) are the true bear positions; the native GCS shows them only in the map layer
"bears: SIM GROUND TRUTH (not known to the drone)", which is off by default and drawn differently (magenta
"GT" diamonds) from the autonomy's "bear hypotheses" (orange / green rings from `/dn/autonomy/objects`).

## Changelog
* **v1** (2026-12): first versioned interface. Added `iface`, `node`, `stamp`, `*_since`, `behaviours`,
  `candidates`, `seen_area_m2`, `shield`, `last_error` to the autonomy status; `iface`, `node`, `stamp`,
  `mode_since`, `in_control` to the executive status; new topics coverage / objects / pong; op `ping`;
  `/simctl/v1`. All additive: the web dashboard and `tools/demo_check.py` are unaffected.
