# Navball (section to merge into docs/GCS.md)

`docs/GCS.md` does not exist on branch `gcs` (base of `gcs-navball`); merge this section into it
when it lands.

## Navball

The pilot panel (left) starts with a navball: an attitude sphere seen **from behind the aircraft
looking forward**. The yellow aircraft symbol in the centre is fixed; the sphere (sky/ground,
horizon, pitch ladder, heading marks) rotates opposite to the vehicle, exactly like an aircraft
attitude indicator.

Code: math in `gcs/crates/dn-gcs-core/src/navball.rs` (GUI-free, unit-tested), painter in
`gcs/crates/dn-gcs/src/navball.rs`, placement in `panels.rs::attitude_ball`.

### Data sources and frames (ADR 0001)

| item | source | frame |
|---|---|---|
| attitude | MAVLink `ATTITUDE` roll/pitch/yaw (`VehicleState::roll/pitch/yaw_ned`, `attitude()`) | body FRD -> world NED, ZYX Euler; roll right +, pitch nose-up +, yaw clockwise from north |
| prograde | `LOCAL_POSITION_NED` velocity, stored as `velocity_enu` | ENU -> NED via `[e,n,u] -> [n,e,-u]` |
| goal | `/dn/autonomy/status.goal` (PX4 local ENU) minus vehicle `position_enu` (fallback: autonomy `position`) | ENU -> NED as above; a 2-element goal gives a horizontal direction |

Rotation `R = Rz(yaw)·Ry(pitch)·Rx(roll)` (body -> NED). A world direction `d` (NED) is projected
with `b = Rᵀ·d` (body FRD) to screen `x = b_y` (right), `y = -b_z` (up), `depth = b_x`; the point is
on the visible front hemisphere if `depth >= 0` (orthographic projection, unit sphere radius = ball
radius). The sky/ground fill uses the inverse (`unproject`): every vertex of a polar screen mesh is
mapped back to a world direction and coloured by the sign of its NED down component.

### Sign conventions (tested)

* **Heading**: the horizon mark under the centre is the compass heading (0 = N, 90 = E). Level,
  heading N: north horizon point at the centre, east at the right rim, west at the left rim, south
  behind. Heading E (yaw = 90°): east at the centre, north at the left rim.
* **Pitch up θ**: the horizon point ahead moves **down** to `y = -sin θ`; the +θ ladder bar is at the
  centre. Pitch down moves the horizon up.
* **Roll right φ** (right wing down): the horizon rotates **counter-clockwise** on screen by φ - its
  right end rises (`y = +sin φ` at the right rim), its left end sinks; the zenith tilts to the left.
  This is the standard attitude-indicator picture (in a right bank the ground rises on the right,
  where the wing points). "Roll right tilts the horizon left" = the horizon's left side goes down.
* **Prograde**: forward level flight -> centre; climbing -> above centre; sliding right -> right of
  centre. Hidden below 0.2 m/s (`PROGRADE_MIN_SPEED`).
* **Goal**: goal straight left of the nose -> left edge (`x = -1`); straight ahead -> centre; below ->
  below centre. Hidden closer than 0.1 m or when the autonomy status is stale/has no goal.
* Markers whose direction is behind the vehicle (`depth < 0`) are clamped to the rim in the same
  screen direction (straight behind -> bottom of the rim) and drawn dimmed/hollow.

### Graphics

* Sky: blue (`#5CA0DE` at the horizon -> `#2256A0` at the zenith); ground: brown (`#96643A` ->
  `#54341C`); limb darkened for a 3-D look.
* Horizon: white 2 px. Faint latitude circles every 10° and meridians every 30°.
* Pitch ladder at the current heading: bars every 10° (wider at multiples of 30°), labels at ±30/±60.
* Heading ticks on the horizon every 10° (longer every 30°), labels N (red) / E / S / W and the
  numbers 30, 60, 120, ... every 30° (hidden near the limb).
* Yellow heading index at the top of the bezel; fixed yellow "W" aircraft symbol + centre dot.
* Prograde: green circle with three ticks (left/right/up). Goal: magenta diamond.
* Readout below: `roll ±x.x°  pitch ±x.x°  hdg nnn°` plus a small marker legend (legend symbols are
  dimmed when the marker is currently unavailable).
* No `ATTITUDE` yet: grey disk "no attitude"; attitude received but link lost: ball dimmed, "stale".

### Fake PX4

`mav/fake.rs` now leans into its motion (pitch = -atan(0.1·v_fwd), roll = atan(0.1·v_right), 0.3 s
first-order lag) and sends roll/pitch in `ATTITUDE`, so the navball visibly moves when flying the
fake PX4 with the sticks (`dn-gcs-cli fake-px4` + GCS, or the GCS `fake` profile if configured).

### Testing

`cargo test -p dn-gcs-core navball` - 10 unit tests on the pure math: level/heading N, pitch up
(horizon `y = -sin 20°`), roll right 30° (right horizon point `(cos φ, sin φ)`, line angle `+φ`,
zenith left), heading E, project/unproject round trip, orthonormal rotation, ENU<->NED velocity
conversion, prograde (centre/above/right/hidden/behind->rim), goal (left edge/centre/2-D goal/below/
reached/behind->rim), rim stays inside the unit disk. The fake-PX4 integration test
(`mav::tests::connect_telemetry_arm_takeoff_land_with_fake_px4`) checks that forward stick gives a
nose-down `ATTITUDE`, `VehicleState::attitude()` is set and the prograde marker sits above the centre.
The egui painting itself was compiled and clippy-checked but not rendered headlessly on the server
(no display); check visually on a desktop.
