# Status of the v1 draft

*Last updated 2026-12-10: AOS 7 vehicle (ADR 0009), sensor rig (ADR 0010), Sim v2 (ADR 0013/0014), phase 3 on the AOS 7 + rig (section "Phase 3 - AOS 7"). Older phase-3 numbers (old camera / X500) are kept for reference.*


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
| PX4-like vehicle (velocity→attitude→rate cascade, CA-normalised allocation, motor lag, delay, DR) | `dn_sim/vehicle/` | `tools/physics_sanity.py`: 25/25 checks, nominal and randomised (AOS 7 default; `--airframe x500` also 25/25, 2026-12-10) |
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
- **AOS 7 EVO (default vehicle since 2026-12-10, branch `hw-vehicle`, ADR 0009): sysID gate PASS on all
  four axes** - Pegasus AOS 7 + PX4 airframe 22002_dn_aos7 vs Tier 1 (tau error <= 11 %, dead time
  <= 12 ms; vx/vy tau 0.23-0.25 s, vz 0.10 s, yaw 0.22 s in PX4) and Isaac Lab PhysX == CPU to 3
  decimals. `actuator_delay_s` 0.02 kept (0.00-0.03 pass). Gains tuned model-based
  (`tools/tune_px4_gains.py`), identical in `aos7_gains()` and the PX4 airframe (test-enforced).
  Physics sanity 25/25 nominal and randomised (vx rise 0.40 s, overshoot 1.9 %). Vehicle env 49.7k env-steps/s at 4096 envs (GPU shared). Tier 2 smoke
  seed 3 (VFH + shield): goal reached in 4.1 s, min clearance 0.35 m. All AOS 7 physics are estimates
  until the build is measured (ADR 0008).

## Phase 2 (started)
- Scene gate: `python -m tools.scene_gate --n 1000` -> **1000/1000 solvable** (974 on the first draw,
  26 needed a re-draw; 19 s on 4 cores). runs/scenes/scene_gate_1000.json.
- Local-nav task on the RTX 3090 (torch env on cuda, no Isaac): ~9,800 env-steps/s at 4096 envs
  (CPU: ~560). Launch-bound (Python per step), init 50 s for 4096 envs - both to optimise.
- Generated scenes render in Isaac Sim (`tools/isaac_scene_view.py`, USD export with colours + floor).
  Lighting/materials are placeholders; the top-down view is too close.
- Next: depth noise statistics, RGB camera on the Pegasus X500 in a generated scene, dynamic actors in
  USD, local-nav throughput work.

## Phase 3: local-nav policy (RTX 3090) - gate NOT passed

Decisions and setup: ADR 0006. Run store `$DN_RUNS_DIR=~/dn_runs` on the workstation; summary copies of
every report quoted here are in `docs/results/phase3/`.

**Training runs** (`python -m tools.runs list`):

| run | what | iterations | best val (mean success static+dynamic, val split, 128 eps each) |
|---|---|---|---|
| `20261209-184555_p3_main_d56a20d15b4b` | first attempt, default reward weights: learned to crash on purpose (ADR 0006 §5); stopped | 144 | 0.160 (it 25) |
| `20261209-190747_p3_main_r2_307a0306af2b` | **main run**, `configs/train/local_nav_gpu.yaml`, 5-stage curriculum, 147 M env steps, 1 h 53 min | 1120 | **0.879** (it 975: static 0.906, dynamic 0.852) |
| `20261209-210145_p3_ft_98d1fbcb44f3` | fine-tune of main best (no entropy bonus, crash -40, lower LR); stopped, no gain | 126 | 0.859 (it 50) |
| `20261209-211610_p3_ft_facevel_efe67e92b016` | fine-tune with 50 % face-commanded-velocity yaw | 300 | 0.852 (it 175; val mix includes the new yaw mode) |

The policy evaluated below is the main run's `best.pt` / `exports/best.onnx` (iteration 975, chosen on the
val split only).

**Tier 1 held-out test** (`python -m dn_learning.eval_local_nav --policy <main run>:best --shielded
--baselines vfh straight_shield --split test --episodes 256`): 32 test-split scenes (held-out furniture
kinds), Tier-2 vehicle (nominal Pegasus X500 + PX4-like controller, no randomisation), same 256 planned
episodes for every controller, 1.5-5 m sub-goals, 95 % bootstrap CIs.
Reports: `test_20261209-212231_main.json`, `test_20261209-213518_main_facevel.json`.

| condition | policy | policy + CBF shield | VFH+ (+shield) | straight + shield | policy - VFH (paired) |
|---|---|---|---|---|---|
| static, yaw faces sub-goal | **0.906** [0.871, 0.941] | 0.902 [0.863, 0.941] | 0.789 [0.738, 0.836] | 0.750 [0.695, 0.801] | +0.117 [0.066, 0.168] |
| dynamic (1-3 people), yaw faces sub-goal | **0.805** [0.758, 0.852] | 0.809 [0.762, 0.855] | 0.668 [0.613, 0.723] | 0.637 [0.582, 0.691] | +0.137 [0.082, 0.191] |
| static, yaw faces commanded velocity | 0.855 [0.812, 0.898] | 0.887 [0.848, 0.926] | 0.785 [0.734, 0.832] | 0.770 [0.719, 0.820] | +0.070 [0.027, 0.117] |
| dynamic, yaw faces commanded velocity | 0.727 [0.676, 0.777] | 0.723 [0.668, 0.773] | 0.668 [0.613, 0.723] | 0.664 [0.605, 0.723] | +0.059 [0.016, 0.105] |
| static, training yaw mix (50 % goal / 30 % fixed / 20 % spin) | 0.844 [0.801, 0.891] | 0.848 [0.801, 0.891] | 0.773 [0.723, 0.824] | 0.734 [0.680, 0.789] | +0.070 [0.016, 0.125] |
| dynamic, training yaw mix | 0.730 [0.680, 0.785] | 0.727 [0.672, 0.781] | 0.656 [0.602, 0.715] | 0.621 [0.566, 0.676] | +0.074 [0.023, 0.129] |

Success = reaching the sub-goal (0.3 m) within 20 s without collision; failures are almost all collisions
(time-outs <= 2.7 %). Speed (path length / time, successful episodes): policy 1.37 m/s static and
1.36 m/s dynamic (yaw facing the goal), VFH 1.11 / 1.09 m/s; the action limit is 2 m/s. The CBF shield
intervenes in 39 % (static) / 43 % (dynamic) of the policy's steps and does not change its success in
Tier 1 (paired difference +0.004 [-0.023, 0.031], static).
The policy beats both baselines in every condition (all paired CIs above 0). The classical planners
collide often (VFH+ 0.195 static): they command 1.5 m/s and rely on the shield, which assumes a fast
velocity response, while the PX4-like vehicle responds with tau ~0.55 s plus dead time (ADR 0005).

**Tier 2 through PX4 SITL** (`python -m tools.tier2_eval_local_nav --policy <main run>:best --shielded
--baseline vfh --split test --n_scenes 30 --legs 3`): Isaac Sim 5.1 + Pegasus X500 + PX4 v1.14.3
(instance 1), headless, 30 test-split scenes, a chain of 3 sub-goals (3-5 m path distance) per scene,
static scenes only, yaw faces the sub-goal, collision = the Tier-1 rule on the ground-truth height map.
After a collision the remaining legs of the scene are not flown. 59 min wall for 90 launches.
Report: `tier2_20261209-210144.json`.

| controller | legs flown | success (flown legs) | success (all 90 planned legs) | collision | collision-free scenes | speed (succ.) |
|---|---|---|---|---|---|---|
| policy (ONNX) | 82 | 0.866 [0.793, 0.939] | 0.789 [0.700, 0.867] | 0.134 [0.061, 0.207] | 0.633 [0.467, 0.800] | 1.48 m/s |
| **policy + CBF shield** | 88 | **0.943** [0.886, 0.989] | **0.922** [0.867, 0.967] | 0.045 [0.011, 0.091] | 0.867 [0.733, 0.967] | 1.37 m/s |
| VFH+ (+shield) | 73 | 0.808 [0.712, 0.890] | 0.656 [0.556, 0.744] | 0.192 [0.110, 0.288] | 0.533 [0.367, 0.700] | 1.22 m/s |

Paired over the 30 scenes (share of planned legs reached): policy+shield - VFH = +0.267 [0.111, 0.422];
policy - VFH = +0.133 [-0.022, 0.289] (not resolved). Unlike Tier 1, the shield clearly helps through
PX4 (+0.133 [0.033, 0.244] per scene vs. the bare policy).

**Gate (PLAN §5, phase 3): not passed.**
- Held-out static >= 95 %: no - best 0.906 [0.871, 0.941] (CI excludes 0.95).
- Held-out dynamic >= 90 % at 1.5-2 m/s: no - 0.805 [0.758, 0.852]; mean speed 1.36 m/s, below 1.5.
- Beats the baselines: yes, in every Tier-1 condition (paired CIs > 0) and in Tier 2 with the shield.
- Same policy >= 90 % in Tier 2 through PX4: policy + shield 0.922 of all planned legs (0.943 of flown
  legs), CI lower bound 0.867; the bare policy 0.789. Static scenes only, 30 scenes.
- Why it falls short: validation success plateaued from iteration ~550 (val 0.88-0.93 static) and two
  fine-tunes did not move it; nearly all failures are collisions (time-outs <= 2.7 %), more with people
  in the scene. Next steps: (1) the depth sensor model - the actor
  sees an 87 deg camera and a 1.5 s memory; a longer / denser memory or a second camera would remove
  the blind-side collisions (the mix-yaw conditions are 6-8 points worse than face-goal); (2) make the
  shield part of training (the policy learns to fly with it - Tier 2 shows the combination is what works
  through PX4) and tune its margin for the PX4 response; (3) a speed incentive or curriculum on v_max to
  reach 1.5-2 m/s; (4) people in Tier 2 (moving USD actors) - Tier 2 is static only for now; (5) more
  Tier-2 scenes (30 scenes gives +-8 points).

**Tooling added in phase 3** (see ADR 0006): resumable runs (`--resume`, SIGTERM-safe), `stages.json`,
`status.json` with stage/iteration/best, periodic val evals in `eval/`, `best.pt` + `exports/best.onnx`
/ `final.onnx`, `init_from` fine-tuning, `python -m tools.runs list|show|compare|table`,
`tools/profile_local_nav.py`, plan-based paired evaluation (`dn_learning/eval_local_nav.py`), Tier-2
evaluation (`tools/tier2_eval_local_nav.py` + `tools/tier2_local_nav_worker.py`).
Throughput (4096 envs, `profile_*.json`): reduced 48.4k, px4_like 41.7k env-steps/s (23.9k without the
CUDA graph); env init 15-17 s.

## Phase 3 - AOS 7 + sensor rig (2026-12-10)

Policy `20261210-134340_p3a_main_a4139e3b4fa1` (`configs/train/local_nav_aos7.yaml`: AOS 7 EVO, PX4-like
controller with the AOS 7 tune, 4-sensor range rig, schema v2, hard-route curriculum weight for door /
< 1 m passages; 1220 iterations, best val 0.9375 at it 1200). Fine-tune `20261210-171340_p3a_ft_bbefca11f218`
(people + doors, `local_nav_aos7_ft.yaml`) gave no gain (static 0.965, dynamic 0.887 - identical). Results:
`docs/results/phase3_aos7/`, PC `~/dn_runs/phase3_aos7/`.

Tier 1, test split, 256 episodes per condition, same episodes for all controllers (success [95 % CI]):

| condition | policy | policy + shield | VFH+ | policy - VFH+ (paired) |
|---|---|---|---|---|
| static, face goal | **0.965** [0.941, 0.984] | 0.965 | 0.953 | +0.012 [-0.020, 0.043] |
| people, face goal | **0.887** [0.848, 0.922] | 0.875 | 0.855 | +0.031 [-0.004, 0.070] |
| static, mixed yaw | 0.926 | 0.910 | 0.926 | +0.000 [-0.039, 0.039] |
| people, mixed yaw | 0.855 | 0.836 | 0.832 | +0.023 [-0.016, 0.066] |

Mean speed of successful episodes 1.52-1.55 m/s (policy), 1.37-1.39 (policy + shield), 1.11-1.13 (VFH+).
Doors remain the weak spot (static, face goal, 81 door episodes: policy 0.889, + shield 0.938).

**Gate (PLAN §5 phase 3; dynamic target lowered to 85 % on 2026-12-10, ADR 0006 amendment):**
- static >= 95 %: **yes** (0.965).
- dynamic >= 85 %: **yes** (0.887; the old 90 % target was missed).
- 1.5-2 m/s: **yes** (1.52-1.55 m/s).
- beats the classical baselines: **not shown** - +0.0 to +0.03 over VFH+, every paired CI includes 0 (VFH+ itself
  gained a lot from the 360 deg range rig).
- same policy >= 90 % in Tier 2 through PX4 (Pegasus AOS 7 + airframe 22002, instance 5): **not yet** - run
  still in progress at the merge; partial result on the 16 test scenes finished by all three controllers
  (48 planned legs): policy + shield 0.750 of planned legs (0 collisions), policy 0.604 (4 collisions),
  VFH+ 0.583 (2 collisions). Final report when done: `~/dn_runs/phase3_aos7/tier2/tier2_aos7.json` on the PC.

## Sensor rig (ADR 0010, branch `hw-sensors`, 2026-12-10)

All range sensing now comes from the AOS 7 rig (front Arducam ToF + left/right/back VL53L5CX, policy;
up TF-Luna / down MTF-01 exposed as `aux_ranges`, not in the policy). LocalNavSchema v2 (old local-nav
checkpoints are refused - **the phase-3 policy must be retrained**). Old camera = `rig_preset=x500_d435`.
Detection stays the emulated noisy-GT detector, latency 0.3 s (assumed remote inference). Result files:
`docs/results/hw_sensors/` (code commit eb21ac1, before = 3d56753).

- **Throughput** (RTX 3090, 4096 envs, median of 3): reduced 44.6k -> **109k** env-steps/s, px4_like
  38.2k -> **74.8k** (sensing `torch.compile`d; eager rig 16.1k); peak VRAM 1.4 GB. Phase-0 gate 10k: passed.
- **Scene gate** (`tools/scene_gate --n 1000`, doors 0.8-1.0 m, furniture gaps 0.7-0.9 m, radius 0.24 m):
  **1000/1000 solvable**; 981 on the first draw, 17 on the 2nd, 2 on the 3rd; the 21 rejected draws: 11
  "objects never confirmable", 10 "objects never visible" (none for narrow passages); 6.4 s on 8 workers.
  Rendered scene seeds 0 and 7 (`scene_0.png`, `scene_7.png`; classical planner finds 4/4 bears in 56 s / 132 s).
- **Abstract search baselines** (val, 20 episodes, same seeds as the table above, `val20_rig.json`):
  oracle 1.000 / T_all 24 s [22, 27]; classical found 0.988 [0.96, 1.00], all 0.95 [0.85, 1.00], T_all
  121 s [91, 156], T_first 21.7 s [16.3, 27.0]; random found 0.963 [0.93, 1.00], all 0.85 [0.70, 1.00],
  T_all 173 s [144, 205]. Paired vs the v5 numbers above: classical T_all -39 s [-86, +10] (not resolved),
  random T_all -46 s [-81, -10], random found +0.07 [+0.03, +0.11] (scenes changed too: furniture gaps,
  doors - pairing by seed only). Rig vs camera ablation on the new code (`sensing=camera`, latency 0.1):
  classical T_all -16 s [-63, +34], not resolved. Classical - random with the rig: T_all -53 s [-84, -22].
- **Local-nav baselines** (test split, 32 scenes, 256 planned episodes per condition, sysID'd **X500
  PX4-like model** - the AOS 7 gains are on `hw-vehicle`, not merged; AOS 7 envelope, hard collisions):
  - static, yaw to goal: VFH+ **0.836** [0.785, 0.879], straight+shield 0.781 [0.730, 0.832]
  - dynamic, yaw to goal: VFH+ 0.742 [0.688, 0.793], straight+shield 0.680 [0.621, 0.734]
  - static, yaw mix: VFH+ 0.832 [0.785, 0.875], straight+shield 0.773 [0.723, 0.824]
  - dynamic, yaw mix: VFH+ 0.734 [0.680, 0.789], straight+shield 0.684 [0.625, 0.738]
  - rig - old camera (same episodes), VFH+: +0.062 [0.020, 0.105], +0.043 [0.000, 0.086], +0.086
    [0.047, 0.125], +0.074 [0.031, 0.117]; on door routes +0.16..+0.24.
  - (phase-3 table, old camera/scenes: VFH+ 0.789 / 0.668 / 0.773 / 0.656 - not paired, different scenes.)
  - **Doors dominate the failures**: 81/256 episodes cross a door; VFH+ 0.47-0.52 success there (failures
    ~0.45 collisions), routes without a passage < 1.0 m: 0.99 (static). The retrained policy must be
    judged on door routes (`subsets` in the eval report).
  - **VFH+ clearance sweep** (manager's hypothesis that 1.5 m is too conservative): 0.8 / 0.7 / 0.6 m are
    worse or equal on all, door and narrow routes (e.g. 0.6 m door routes -0.123 [-0.235, 0.000] static,
    -0.136 [-0.247, -0.012] dynamic) -> **default kept at 1.5 m** (ADR 0010).
- Tools: `eval_local_nav --vfh_variants`, per-episode `door` / `width_m` / `narrow` tags + subset reports,
  `tools/compare_baselines.py`, `tools/analyze_hw_sensors_eval.py`.

## Sim v2: true 3D world (ADR 0013/0014, branch `sim-v2`, 2026-12-10)

Base: `hw-sensors` + `main` (AOS 7 vehicle). Result files: `docs/results/sim_v2/`.

- **World**: 5 cm voxel columns (`dn_core/voxel_world.py`, numpy + torch); local-nav `world: voxel` casts the rig
  rays and tests the drone cylinder against voxels (fly under tables, thin legs, shelf gaps, lamps, door leaves
  and lintels). Legacy `world: 2p5d` path unchanged (old tests / checkpoints).
- **Scenes v2** (`dn_sim/scenes/flat_v2.py`, generated only): corridor flats with 6-12 rooms (living, kitchen,
  bedroom, kids room, office, bath), 80-200 m^2, doors 0.8-1.0 m open / half-open / closed (sealed rooms),
  3D furniture parts, bears per the search-v2 prior contract (+ under furniture / in shelves), cushions and
  plush toys as look-alikes; clutter / door / lamp / area knobs for curricula.
- **Scene gate** (`tools/scene_gate.py --generator flat_v2 --n 1000`, 3D line of sight, radius 0.24 m):
  **1000/1000 solvable**, 817 on the first draw; rejected draws: 162 bear never visible, 49 never
  confirmable, 12 unreachable room. Renders of seeds 3, 7, 11 (top-down + 3D) looked at.
- **Sensor realism v2**: ToF dropouts on dark surfaces, specular dropouts + ghost returns, corner multipath,
  VIO drift on everything the actor sees; 80 x 60 rendered detector frames -> `visible_fraction`,
  `VisibilityDetectionModel` (search-v2 DetectionModel), look-alike false positives, frame dropouts, 0.3 s
  latency. All rates are assumptions (ADR 0013 §5). LocalNavSchema v3 (v1/v2 checkpoints refused).
- **Throughput** (RTX 3090, 4096 envs, median of 3, GPU shared with other agents): before px4_like 32.8k /
  reduced 22.9k; sim-v2 px4_like **21.6k** / reduced **27.1k** env-steps/s, 1.39 GB VRAM. Gate >= 10k: passed.
- **Avoidance on v2** (ADR 0014; 32 test flats, AOS 7 PX4-like, realism + drift, 256 paired episodes):
  VFH+ static **0.855** [0.809, 0.895], with people 0.758 [0.699, 0.809] at ~1.0 m/s; straight+shield 0.727 /
  0.633; VFH - straight +0.129 [0.082, 0.180] / +0.125 [0.078, 0.176]. Door routes (109/256): VFH+ 0.688 /
  0.642. Phase-3 and AOS 7 smoke checkpoints are refused (schema).
  **First v2 policy (2026-12-11, `20261210-232920_v2_ft_crashfix_6911e01243e1`, 750-iteration fine-tune
  from phase3-aos7)**: static 0.805 (+shield 0.820) vs VFH+ 0.871 - policy - VFH+ **-0.066 [-0.117, -0.016]**
  (resolved *against* the policy); dynamic 0.727/0.742 vs VFH+ 0.762, diff -0.035/-0.020 (CI includes 0, not
  resolved). Faster than VFH+ (1.44/1.18 m/s vs 1.03 m/s) but not yet as reliable - doors are the weak point
  (static door routes: policy 0.606 vs VFH+ 0.716). **Gate (beats VFH+ with a resolved CI): not passed** -
  expected for a 750-it fine-tune onto the much harder 3D/hard-collision env (ADR 0014); next step is a
  longer fine-tune or the paused from-scratch `v2_main` run.

## Demo stack

`tools/demo.sh` on the workstation: Isaac Sim GUI + Pegasus AOS 7 EVO (default; X500/Iris selectable) + PX4 SITL + XRCE-DDS agent + ROS 2
bridge/autonomy/sim-depth nodes + a web GCS (MAVLink directly to PX4). Pilot flies manually, hands over
to the autonomy by selecting Offboard, takes back by selecting any other mode; avoidance layers
(VFH+, straight+shield, none, trained ONNX/.pt policies from the run registry) and behaviours (hold,
go-to, classical search) switch at runtime; scenes change from the UI. Verified end to end on the PC
(`tools/demo_check.py`, all steps pass except PX4's own auto-disarm after landing). Details, feature
list and known issues: [DEMO.md](DEMO.md), [ADR 0007](adr/0007-demo-stack.md).
`dn_ros/nodes/px4_bridge_node.py` is no longer a draft: it ran against PX4 SITL via uXRCE-DDS.

Desktop GCS (Rust/egui, `gcs/`, [GCS.md](GCS.md), ADR 0011) replaces the web GCS for daily use; the web GCS stays.
Verified on main (2026-12-10, PC, Isaac demo, AOS 7, instance 0): `dn-gcs-cli --profile sim flight` all steps PASS
(connect, pre-flight, take-off, modes, manual sticks, ROS/Zenoh + layer switch, offboard go-to + pilot take-over,
land); room test (`tools.gcs_room_test`) 4/4 PASS (2 door-waypoint missions, 2 direct go-tos through the door);
GUI screenshot checked (links green, navball, floor plan, trained AOS 7 policies listed). GPU-free backend: PX4 SIH
(`tools/demo.sh --sim sih --instance 2`, generic quad, no scene collisions - link/UI tests only).

## Search v2 (ADR 0012) - code merged, gate evaluated: NOT passed

Belief grid + detector-model interface, placement priors, v2 observation (egocentric maps + candidate tokens),
`SearchV2Scorer` (CNN + attention, privileged critic), BC/DAgger/PPO trainer, ONNX runtime. First training run
(`~/dn_runs/search_v2/20261210-115638_v2_main_2391bc2f90c4`, best val median time-to-all 125.75 s) never had its
gate run. **Retrained 2026-12-11** after the cone+occlusion detector and bear-placement fixes
(`20261210-232951_v2_main_crashfix_8d63e3aa6231`, best val median time-to-all **80.5 s**) and gate-evaluated
(`tools.run_baselines --stage large --split test --episodes 200 --gate learned`, 200 test seeds, paired vs
classical): found fraction 0.942 vs classical 0.939, all-found rate 0.765 vs 0.725, but median time-to-all
313.75 s vs classical's 289.125 s - **gate (>= 20 % lower median time-to-all, resolved CI) NOT passed**
(median_reduction -0.085, CI [-0.244, +0.058] - a statistical tie, not a resolved loss or win). False confirms
equal (0 for both), path length and nav aborts both slightly better for the learned planner. Ablations
(`v2_abl_coverage`, `v2_abl_noprior`) were never progressed past iteration 0 and were not rerun. Details:
ADR 0012 §7.

## Scaffolds / not run yet

- `dn_sim/isaac/local_nav_isaac.py` — Isaac Lab task (config consistency is tested; no Isaac here).
- `docker/Dockerfile.isaac` — pinned Isaac Sim 5.1 + Isaac Lab + Pegasus + PX4 v1.14.3, not built.
- `build_usd_stage` in `dn_sim/scenes/export.py` — needs `pxr`.

## Known limitations / open items

- Local-nav training on CPU is slow (~500–900 env-steps/s); real training belongs on the GPU (Isaac).
  The CPU env proves the pipeline, not policy quality.
- 2.5D world: no overhangs, bears never occlude, doors floor-to-ceiling (ADR 0002) - lifted on `sim-v2` for local
  nav and the detector (ADR 0013); the abstract search env, Tier 2 / USD export and demo still use 2.5D.
- Fixed cruise height; bears only on supports ≤ 1.4 m (ADR 0003).
- Drag / angular-drag / yaw normalisation of the PX4-like model are placeholders until the sysID gate.
- Resume restores optimiser, LR, all RNGs, stage and iteration, but episodes in flight restart (not
  bit-identical to an uninterrupted run).
- Detector noise model is uncalibrated (phase 4: calibrate against YOLO on rendered frames).
- Classical planner: 4/20 episodes hit the time budget; mostly objects next to furniture that are
  detected only rarely (partial occlusion). Multi-height / closer verify views would help.

## Decisions needed (PLAN §8)

1. ~~Airframe~~: decided - iFlight AOS 7 EVO (ADR 0008/0009).
2. Object classes: bears only vs open vocabulary.
3. Speed target for the local policy (default 2 m/s cap, 1.5 m/s cruise).
4. GPU machine for Isaac Lab and how jobs are started there.
