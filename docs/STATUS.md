# Status of the v1 draft

*Last updated 2026-12-09. Branch `main`.*

## What exists and is verified (CPU, no Isaac / ROS / PX4)

| Area | Module | Verified by |
|---|---|---|
| Typed interfaces, versioned schemas, YAML configs with type checks | `dn_core/interfaces.py`, `schemas.py`, `config.py` | unit tests (coercion of `1e-3`, tuple lengths, list overrides, unknown keys) |
| Procedural 2.5D indoor scenes, splits, held-out furniture for test | `dn_sim/scenes/indoor.py` | determinism, split ratios, held-out kinds only in test, wall thickness, objects never inside solids |
| FOV-aware solvability check | `dn_sim/scenes/solvability.py` | 59/60 random scenes solvable; narrow doors and unseeable objects are detected |
| Scene export (JSON → USD builder) | `dn_sim/scenes/export.py` | JSON round-trip reproduces the height field exactly; USD builder **not run** |
| Depth camera with stereo noise, noisy-GT detector | `dn_sim/sensors/` | ray-cast distances, occlusion, FOV, recall falls with range |
| Slab occupancy (2.5D free-space evidence), RGB coverage, object belief | `dn_core/mapping/` | wall/free accuracy vs ground truth, mid-height furniture not erased, belief confirms only close repeated detections, false positives are pruned |
| Candidates (frontier / NBV / verify), classical / random / oracle planners, TSP | `dn_core/planning/` | reachability of every candidate, dead-frontier feedback, verify views inside the 3D confirm range |
| Abstract search env + baseline harness with CIs | `dn_sim/tasks/search_abstract.py`, `tools/run_baselines.py` | oracle finds 100 % (env is solvable), results below |
| PX4-like vehicle (velocity→attitude→rate cascade, CA-normalised allocation, motor lag, delay, DR) | `dn_sim/vehicle/` | `tools/physics_sanity.py`: 25/25 checks, nominal and randomised |
| SysID helpers (FOPDT fit, step metrics, Tier1-vs-Tier2 comparison) | `dn_sim/vehicle/sysid.py` | fit recovers known time constant and delay |
| CBF velocity shield (fails closed), VFH+ and straight+shield baselines | `dn_core/planning/shield.py`, `local_baselines.py` | QP vs brute force, narrow gap → stop, floor returns ignored |
| 360° ego-motion-compensated range memory (numpy, deployable) | `dn_core/perception/range_map.py` | ego-motion, forgetting, see-through clearing; torch binning matches numpy exactly |
| Local-nav task (torch, vectorised; CPU stand-in for Isaac Lab) | `dn_sim/tasks/local_nav.py` | shapes vs schema, hover safe, ramming collides, terminal obs, non-blind first obs |
| Recurrent asymmetric PPO, risk head, collapse guard, checkpoints with schema check, run index | `dn_learning/` | GRU step == sequence unroll, tanh log-prob, checkpoint round-trip + mismatch refusal, training smoke runs |
| Attention scorer + BC/DAgger pipeline | `dn_learning/train_scorer.py` | learns a synthetic teacher to > 80 % accuracy; closed-loop eval wired |
| ONNX export with schema fingerprint | `dn_learning/export.py` | onnxruntime output == torch (1e-10) |
| PX4 frames, offboard mission executive with failsafes | `dn_ros/px4_frames.py`, `executive.py` | quaternion/yaw/velocity conversions, hand-over in every flight mode, stale/future/NaN inputs, no arming without estimate, timeouts, rate limiting |

Test suite: `python -m pytest` → 80 tests, all green (≈ 1–2 min on 4 CPU cores).
An independent three-way code review found 40 issues in the first draft; the critical and major ones
are fixed (see git history), remaining minor ones are listed below.

## Baselines on the abstract search env (val split, 20 episodes, 95 % bootstrap CI)

`python -m tools.run_baselines --planners oracle classical random --episodes 20 --split val`
(runs/baselines/val20_v5_mapbounds.json). Since 2026-12-09 the world-model map is a fixed 40 x 40 m
window around the take-off point; before, it was sized from the generated scene, which told the planner
the building's extent (privileged). The `known_fraction` planner feature became `known_area`
(scorer schema v2; older scorer checkpoints are refused).

| Planner | found fraction | all found | time to all (s, censored at 300) | time to first (s) |
|---|---|---|---|---|
| oracle (privileged) | 1.000 [1.00, 1.00] | 1.00 [1.00, 1.00] | 26 [24, 29] | 7.8 [7.1, 8.6] |
| classical (gain/cost + TSP) | 0.965 [0.93, 1.00] | 0.85 [0.70, 1.00] | 159 [127, 195] | 15.8 [10.8, 22.9] |
| random candidate | 0.895 [0.83, 0.95] | 0.60 [0.40, 0.80] | 219 [180, 257] | 47.2 [34.6, 61.1] |

Paired over the same seeds: classical - random time-to-all = **-60 s, CI [-109, -11]** (resolved:
classical is faster); found fraction +0.07, CI [-0.00, +0.14] (not resolved).
Ablation with the old scene-sized map (`map_bounds_from_scene=true`,
runs/baselines/val20_v5_ablation_scenebounds.json): classical unchanged (T_all +2 s, CI [-24, +28]),
random +24 s, CI [-3, +54] - the leak did not inflate the classical numbers measurably.
Classical is still ~130 s slower than the oracle.

## Local-nav pipeline check (CPU, not a real training run)

`python -m dn_learning.train_local_nav --name sanity_empty iterations=100 "env.scene.furniture_per_room=[0, 0]"`
(32 envs, rooms with walls and doors only, ~100k env steps, ~650 steps/s on 4 cores):

| iterations | episodes | success | collision |
|---|---|---|---|
| 1–20 | 101 | 0.14 | 0.82 |
| 41–60 | 232 | 0.23 | 0.75 |
| 81–100 | 271 | 0.35 | 0.63 |

PPO learns (explained variance 0.61, no collapse), but this is far from converged and only shows
that the pipeline works. VFH+ with the shield reaches its goals in the same env (smoke eval).
Real training belongs on the GPU (Isaac Lab, ≥ 10k steps/s target).

## Phase 1 on the GPU workstation (Isaac Sim 5.1 + Isaac Lab v2.3.2 + PX4 v1.14.3 + Pegasus v5.1.0)

Setup: `tools/setup_workstation.sh` (user space, pinned versions). Details and numbers: ADR 0005.
- Vehicle env in Isaac Lab (`dn_sim/isaac/quad_isaac.py`) flies with the shared PX4-like controller;
  hover holds, PhysX and CPU integration agree to 3 decimals.
- Throughput: 87,900 env-steps/s at 4096 envs (phase-0 gate 10k: passed).
- PX4 SITL in Pegasus flown in OFFBOARD via MAVLink (`tools/pegasus_sysid.py`).
- **sysID gate Tier 1 vs Tier 2: PASS on all four axes for the Iris and the X500** (Pegasus X500 +
  PX4 airframe 22001_dn_x500), after fixing the yaw loop, the yaw desaturation and adding a 20 ms
  PX4-internal latency. Not yet: repeated / multi-amplitude sysID.

## Phase 2 (started)
- Scene gate: `python -m tools.scene_gate --n 1000` -> **1000/1000 solvable** (974 on the first draw,
  26 needed a re-draw; 19 s on 4 cores). runs/scenes/scene_gate_1000.json.
- Local-nav task on the RTX 3090 (torch env on cuda, no Isaac): ~9,800 env-steps/s at 4096 envs
  (CPU: ~560). Launch-bound (Python per step), init 50 s for 4096 envs - both to optimise.
- Generated scenes render in Isaac Sim (`tools/isaac_scene_view.py`, USD export with colours + floor).
  Lighting/materials are placeholders; the top-down view is too close.
- Next: depth noise statistics, RGB camera on the Pegasus X500 in a generated scene, dynamic actors in
  USD, local-nav throughput work.

## Demo stack (branch `demo`)

`tools/demo.sh` on the workstation: Isaac Sim GUI + Pegasus X500 + PX4 SITL + XRCE-DDS agent + ROS 2
bridge/autonomy/sim-depth nodes + a web GCS (MAVLink directly to PX4). Pilot flies manually, hands over
to the autonomy by selecting Offboard, takes back by selecting any other mode; avoidance layers
(VFH+, straight+shield, none, trained ONNX/.pt policies from the run registry) and behaviours (hold,
go-to, classical search) switch at runtime; scenes change from the UI. Verified end to end on the PC
(`tools/demo_check.py`, all steps pass except PX4's own auto-disarm after landing). Details, feature
list and known issues: [DEMO.md](DEMO.md), [ADR 0006](adr/0006-demo-stack.md).
`dn_ros/nodes/px4_bridge_node.py` is no longer a draft: it ran against PX4 SITL via uXRCE-DDS.

## Scaffolds / not run yet

- `dn_sim/isaac/local_nav_isaac.py` — Isaac Lab task (config consistency is tested; no Isaac here).
- `docker/Dockerfile.isaac` — pinned Isaac Sim 5.1 + Isaac Lab + Pegasus + PX4 v1.14.3, not built.
- `build_usd_stage` in `dn_sim/scenes/export.py` — needs `pxr`.

## Known limitations / open items

- Local-nav training on CPU is slow (~500–900 env-steps/s); real training belongs on the GPU (Isaac).
  The CPU env proves the pipeline, not policy quality.
- 2.5D world: no overhangs, bears never occlude, doors floor-to-ceiling (ADR 0002).
- Fixed cruise height; bears only on supports ≤ 1.4 m (ADR 0003).
- Drag / angular-drag / yaw normalisation of the PX4-like model are placeholders until the sysID gate.
- PPO resume from a checkpoint is not implemented yet (optimizer, LR and RNG are saved).
- Detector noise model is uncalibrated (phase 4: calibrate against YOLO on rendered frames).
- Classical planner: 4/20 episodes hit the time budget; mostly objects next to furniture that are
  detected only rarely (partial occlusion). Multi-height / closer verify views would help.

## Decisions needed (PLAN §8)

1. Airframe: X500 (needs ≥ 1.3 m doors in sim) or a 250–500 g indoor frame (ADR 0004).
2. Object classes: bears only vs open vocabulary.
3. Speed target for the local policy (default 2 m/s cap, 1.5 m/s cruise).
4. GPU machine for Isaac Lab and how jobs are started there.
