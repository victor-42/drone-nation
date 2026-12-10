# ADR 0013: Sim v2 - true 3D world, generated flats, sensor realism v2

*Status: accepted on branch `sim-v2`, 2026-12-10. Numbers: docs/results/sim_v2/, docs/STATUS.md ("Sim v2").
Avoidance results on v2: ADR 0014.*

## Context

ADR 0002 chose a 2.5D height field: no overhangs, nothing to fly or hide under, doors floor-to-ceiling,
bears never occlude. Victor decided (2026-12-10): go TRUE 3D, generated scenes only (no external
datasets). Branch `search-v2` (ADR 0012) defines the sim-side contract this branch implements: a
`DetectionModel` (p_detect(dist, off_axis, visible_fraction), fp_rate, latency), rendered `visible_fraction`
per detection, and the bear placement prior (`ScenePriorSpec`). Base of this branch: `hw-sensors` (AOS 7 range
rig, ADR 0010) merged with `main` (= `hw-vehicle`, AOS 7 vehicle model, ADR 0009).

## Decisions

### 1. World representation: voxel columns (`dn_core/voxel_world.py`)
- Per 5 cm x 5 cm cell one int64: bit k = voxel [5k, 5k+5) cm solid, 63 bits = 0-3.15 m (above every
  generated ceiling, 2.5-2.8 m). Ceiling is a plane, floor z <= 0, outside the grid is solid.
- Why not layered intervals or a dense 3D grid: a column is one gather, a point query one shift, a drone
  cylinder test one AND with a z-band mask per body cell; OR-pooling coarsens conservatively. A flat of
  200 m^2 is ~80k cells = 0.6 MB; 128 scenes fit easily on the GPU.
- numpy (`VoxelWorld.solid / raymarch / line_of_sight / blocking`) and torch (`torch_solid`,
  `torch_band_mask`: pure tensor ops, no host syncs, `torch.compile`-able).
- Thin parts keep at least one voxel (table tops 4 cm, shelf boards 3 cm, chair legs 4 cm, door leaves).
- 2.5D compatibility: `VoxelWorld.from_heightfield` (z < height) and `Scene.world()` for old scenes;
  `projected_height(z_cap=2 m)` keeps `Scene.height` valid for legacy consumers (search env, demo, Tier 2):
  overhangs below 2 m become columns (conservative for free space), lintels above 2 m are dropped.

### 2. Local-nav env on voxels (`dn_sim/tasks/local_nav.py`, `world: voxel`)
- Rays (range rig, privileged ranges) march against the voxel bits at 5 cm (native scene resolution); the
  drone is a cylinder (radius 0.24 m, +-0.12 m) tested against all 5 cm voxel columns it touches.
- Planning grids (episode pool, cost-to-go, critic clearance) stay at 10 cm: the flight-slab clearance is
  computed at 5 cm and min-pooled (conservative by < 5 cm), so 0.8 m doors stay plannable for the 0.34 m
  inflation radius. Slab = (cruise - 0.35, cruise + 0.35) = 0.95-1.65 m, the same rule as the 2.5D
  envelope (for a height field the two are identical).
- Legacy path unchanged: `world: 2p5d` + `scene_generator: indoor_v1` (defaults) give bit-identical
  observations to before (existing tests incl. the deployable-builder replay pass).

### 3. Scenes v2: generated flats (`dn_sim/scenes/flat_v2.py`)
- Layout: corridor spine (1.1-1.4 m) with room strips on both sides and an optional end block (1-2 rooms);
  6-12 rooms + corridor, outline 80-200 m^2, ceiling 2.5-2.8 m. Dead ends: corridor end, single-door rooms.
- Doors 0.8-1.0 m with a 2.0-2.1 m lintel; leaf 4 cm, open (90 deg), half-open (65-80 deg, sticks into the
  room) or closed. A closed door may seal a bedroom/office/bath (30 %): sealed rooms get no bears, starts or
  people; any other closed door must leave its room reachable, else it is opened.
- Room types: living, kitchen, bedroom, kids room, office, bath (+ corridor); the largest room is the living
  room, the smallest a bath. Furniture sets per type are built from 3D parts: beds on legs (0.2 m under),
  bunk beds, sofas / armchairs (seat + back + arms), table groups with chairs (legs, seat, back), coffee
  tables, desks + office chair, open shelves (boards every 0.35-0.42 m), divider shelves, wardrobes, cabinets
  on legs, TV board + TV, kitchen run with wall cabinets (1.45-2.15 m), fridge, tub, sink + mirror, toilet,
  floor lamps (pole + shade), plants, toy boxes, coat racks, pianos / bar stools (test split only), hanging
  lamps (bottom 1.35-1.6 m over tables, else 1.85-2.15 m).
- Clutter: free-standing pieces keep 0.7-0.9 m to each other and to walls (narrow passages), door keep-outs 1 m.
- Materials per part: dark (sofas, TV board, piano: 40 % of sofas) and reflective (mirror wardrobes 30 %,
  TV, fridge 50 %, bathroom mirror) -> ToF failure modes (section 5).
- Curriculum knobs: `area`, `rooms`, `clutter` (furniture count scale, 0 = empty), `p_door_closed`,
  `p_door_half`, `lamp_prob`, `furniture_gap`, `num_dynamic_actors`, `num_objects`, `num_distractors`.

### 4. Bears and look-alikes (search-v2 prior contract)
- `FlatPriorSpec` copies `ScenePriorSpec` (branch search-v2, dn_core/search/priors.py): modes on furniture
  0.45 / beside 0.25 / hidden 0.15 / open floor 0.15; room weights kids 4, bedroom 2, living 2, office 0.7,
  dining (= kitchen with table) 0.7, other (bath, corridor) 1; support weights bed 3, sofa 3, box 1.5, shelf
  1.5, cabinet 1, table 1, desk 1, piano 0.5 (others 0.5); support top <= 1.4 m; separation 1.5 m; >= 1 m
  from take-off. Room type comes from the generator (not inferred from furniture as in the abstract env).
- The 0.15 'hidden' share is split: hidden beside furniture (wall or other furniture within 0.6 m behind)
  0.10, under furniture (tables, desks, beds, partly under: centre 0-0.15 m inside the edge) 0.03, inside a
  shelf (between boards) 0.02 - the v2 additions ADR 0012 allowed. **search-v2 must re-measure the runtime
  prior densities on these scenes.**
- The mode is drawn once per bear and up to 40 spots are tried in that mode (drawing a new mode per attempt
  under-represented hidden bears: 2 % instead of 15 %).
- Look-alikes (`Scene.distractors`): cushions on beds/sofas and plush toys on supports in kids rooms,
  bedrooms and living rooms, 2-8 per flat.

### 5. Sensor realism v2 (`dn_sim/sensors/realism.py`, `detector_v2.py`) - all ASSUMPTIONS
- ToF (front Arducam ToF + 3x VL53L5CX): dark surfaces -> zone dropout 50 % beyond 1.5 m; reflective
  surfaces -> dropout 30 % and ghost returns 0.3-1.5 m behind the surface 15 %; multipath near concave
  corners (within 0.25 m of two perpendicular blocking faces) -> long bias |N(0, 0.03 + 0.03 d)| with 50 %.
  On top of the ADR 0010 per-zone noise and 3 % dropouts.
- VIO drift: random walk, 0.02 m/sqrt(s) per horizontal axis, 0.01 m/sqrt(s) vertical, 0.3 deg/sqrt(s) yaw,
  reset at episode start. The actor's range memory lives in the drifting odometry frame and the sub-goal is
  read through it (env `_to_odom`, `_goal_seen`); rewards, collisions and the critic use the truth.
- Detector camera: 80 x 60 px depth + instance render (69 x 42 deg, -15 deg pitch, 5 m) ray-marched through
  the voxels; bears and look-alikes are spheres. `visible_fraction` = first-surface pixels / unoccluded
  pixels (sub-pixel objects: centre line of sight). `VisibilityDetectionModel` = search-v2's logistic model
  (same defaults) + a hard 10 % minimum visible fraction. Look-alike false positives = p_detect x confusion
  (plush toy 0.15, cushion 0.04); background FPs Poisson(0.02)/frame; whole-frame dropouts 5 % (WiFi to
  the remote detector); latency 0.3 s carried as exposure stamp. `Detection.visible_fraction` added.
- Bear detection stays EMULATED (runs remotely on first hardware).

### 6. Schema
- `LocalNavSchema.version = 3` is required by the env for `world: voxel`, realism or drift (same dims,
  different observation semantics). Phase-3 / hw checkpoints (v1/v2 fingerprints) are refused by the
  eval (`check_actor_schema`) and the ONNX runtime; verified on the PC for the phase-3 best and the AOS 7
  smoke policy.

### 7. Scene gate in 3D (`dn_sim/scenes/solvability_v2.py`, `tools/scene_gate.py --generator flat_v2`)
Every non-sealed room reachable at cruise height (5 cm slab clearance >= 0.34 m); every bear seen from a
reachable cruise-height position within 4 m (>= 25 % of 7 probe points in 3D line of sight through the
voxels, inside the camera's vertical FOV), one such view within 2.5 m. Unsolvable draws are re-drawn with
deterministic sub-seeds.

## Results (2026-12-10)

- **Scene gate, 1000 flats: 1000/1000 solvable**; 817 on the first draw, 152 second, 24 third, 7 more.
  Rejected draws: 162 'bear never visible', 49 'never confirmable', 12 'unreachable room'. 6-12 rooms,
  outline 80-201 m^2 (rooms 73-188 m^2 net), 9753 doors 0.80-1.00 m (592 closed, 3290 half-open), 103 flats
  with a sealed room, 4.37 bears / flat, 5.05 look-alikes / flat; 152 s on 3 CPU workers.
  Bear modes after the gate: on furniture 47 %, beside 24 %, open floor 15 %, hidden beside 10.5 %, in shelf
  1.7 %, under furniture 1.1 % (hidden total 13.3 % vs 15 % in the contract - the gate removes some
  unseeable hidden spots). `docs/results/sim_v2/scene_gate_flat_v2_1000.json.gz`.
- **Renders looked at**: seeds 3, 7 (top-down + 3D cutaway), 11, seed-3 living room interior.
  Top-down: corridor with rooms on both sides, door gaps with lintels, open / half-open / closed leaves,
  fly-under furniture tinted blue, bears red, look-alikes orange. 3D: rooms without ceiling, furniture
  blocks, red bears on furniture.
- **Throughput** (RTX 3090, 4096 envs, `tools/pc/simv2_profile.sh`, median of 3, GPU shared with other
  agents' jobs, PC load 22-30 - noisy): before (2.5D, hw-sensors + main) px4_like 32.8k / reduced 22.9k
  env-steps/s; after, legacy 2.5D path 24.1k / 29.3k; **after, sim-v2 (voxel + flats + realism + drift)
  px4_like 21.6k / reduced 27.1k**; peak VRAM 1.39 GB. Phase-0 gate (>= 10k): passed. Env init 56 s for
  8 flats on the loaded PC (14 s for 8 v1 scenes); `docs/results/sim_v2/profile/`.

## Consequences / open
- All sensor-realism rates, the detector parameters, the 0.3 s latency and the VIO drift are assumptions
  until measured on the AOS 7 build; only configs change then.
- Not modelled: per-sensor frame rates, sunlight on the VL53L5CX, motion blur, people in the detector
  render (people are cylinders in the range sensing only), dynamic doors.
- 2.5D consumers (abstract search env on search-v2, Tier-2 Pegasus/USD export, demo) still see the
  projected height field; the USD export of flats (parts -> cubes) is not done yet.
- The search side (search-v2) needs: re-measured runtime-prior densities on flat_v2, and to switch its
  detector to `RenderedDetector` / `VisibilityDetectionModel` when it moves to 3D scenes.
