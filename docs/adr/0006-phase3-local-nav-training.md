# ADR 0006: Phase-3 training setup for the local-nav policy

Status: accepted (2026-12-09), branch `phase3`

## Decisions

### 1. Train in the torch `LocalNavEnv` on CUDA; no Isaac Lab port in phase 3
- The torch env implements the observation/action schema that is deployed (`LocalNavSchema` v1,
  `dn_core/policy/local_nav_io.py` reproduces its observation exactly) and the PX4-like vehicle that
  passed the sysID gate against PX4 SITL (ADR 0005). An Isaac Lab port would add PhysX contacts and RTX
  sensors, neither of which the 2.5D local-nav task needs (collisions are height-map tests, depth is a
  ray cast in the same height map in Tier 1 *and* in the Tier-2 tool).
- Throughput after the work below (RTX 3090, 4096 envs, 128 scenes, random actions,
  `tools/profile_local_nav.py`, reports in `$DN_RUNS_DIR/profiles/local_nav_4096_*.json`; a headless
  Tier-2 Isaac Sim was running on the same GPU): reduced vehicle 48.4k env-steps/s, px4_like 41.7k with
  the CUDA graph (23.9k without); phase 2 measured ~9.8k (reduced, launch-bound). The main run
  (147 M env steps, 1120 iterations, 45 validations) took 1 h 53 min (stages.json: 19:08-21:01).
- Revisit an Isaac Lab port when the task needs 3D geometry (overhangs, ADR 0002) or rendered depth.

### 2. Throughput work on the torch env
- **Episode pool** (`LocalNavConfig.goals_per_scene`, `start_candidates`, `pool_max_dist`): per scene
  32 goals with precomputed cost-to-go fields on the device and up to 256 start cells with path distance
  (multi-source scipy Dijkstra on a reused graph). Resets only index into the pool (vectorised numpy, no
  Dijkstra in the step loop). Env init ~50 s (phase 2) -> 15-17 s (4096 envs, 128 scenes).
- **CUDA graph** for the PX4-like vehicle (`LocalNavConfig.cuda_graph`, default on, cuda only): all 25
  physics sub-steps (2 ms) of one 50 ms control step are replayed as one captured graph; vehicle step
  88 ms -> 15 ms at 4096 envs. Same arithmetic as the eager path (`tests/test_vehicle_graph.py`).
- No host sync per physics step (`ground.any()` removed; identical result).
- Not done: the depth ray cast is compute-bound (128 rays x 100 samples per env) and is now the largest
  cost; a hierarchical (coarse-then-fine) ray march would roughly halve the step time.

### 3. Vehicle and domain randomisation
- Early stages use the reduced velocity model (fast); from stage `px4_static` on, `px4_like` with the
  Tier-2 X500 (Pegasus X500 + PX4 airframe 22001_dn_x500: ESC map 150 + 850 u, PX4's allocation geometry
  and KM) and randomisation: mass x[0.85, 1.15], inertia x[0.8, 1.2], motor lag x[0.08, 1.3] of the Gazebo
  x500 (12.5/25 ms -> 1-16 ms, includes Pegasus' ~instant motors), drag x[0, 2] of the placeholder drag
  (includes Pegasus' zero drag), hover-thrust estimate error +-0.05, setpoint delay 20-80 ms; PX4-internal
  actuator latency 20 ms (ADR 0005) always on.
- Held-out evaluation uses the nominal Tier-2 vehicle (`pegasus_x500`, no randomisation).

### 4. Curriculum (configs/train/local_nav_gpu.yaml)
Cumulative stage overrides; a stage that changes scenes or the vehicle rebuilds the env with a new seed
(new scenes), policy and optimiser carry over:
`empty_soft` (no furniture, soft collisions) -> `empty_hard` -> `furniture` (2-5 pieces per room) ->
`px4_static` (px4_like + DR) -> `px4_dynamic` (0-3 walking people per scene).

### 5. Reward balance (lesson: dense penalties vs. termination)
The first run (`20261209-184555_p3_main_d56a20d15b4b`, stopped at iteration 144) used the default weights
(clearance -0.5/m, collision -10). The discounted sum of the dense near-wall penalty (~-0.13 per step,
horizon ~100 steps) exceeded the crash penalty, so the policy learned to end episodes by diving out of
the flight volume (success 0 %, collision 100 %, episodes ~2 s). The main config uses collision -25,
clearance -0.2, smoothness -0.02, time -0.005, person clearance -0.5. Rule: keep
(max dense penalty per step) / (1 - gamma) well below the crash penalty.

### 6. Run bookkeeping (registry contract, `dn_learning/registry.py`)
Every run: `config.yaml` (effective config, the curriculum as actually run), `stages.json`, `status.json`
(state, stage, iteration, best), `metrics.jsonl` (global iteration, `stage`), periodic `eval/val_it*.json`
(fixed val-split episode plan, static and dynamic, 95 % CIs), `ckpt/it*.pt` + `best.pt` (by mean val
success) + `final.pt`, `exports/best.onnx` + `final.onnx`. Resume (`--resume <run>`) restores weights,
optimiser, adaptive LR, torch/CUDA RNGs, env and vehicle RNGs, stage and iteration; episodes that were in
flight restart (not bit-identical to an uninterrupted run). SIGTERM/SIGHUP stop cleanly with a checkpoint.
`python -m tools.runs list|show|compare` reads the registry.

### 7. Evaluation protocol
- Fixed **episode plans** (scene, start, goal, yaw schedule, initial velocity) drawn once from the env's
  pool: every controller flies exactly the same episodes, each counted once (fixes the old per-env quota
  bias), and differences are paired (`paired_difference_ci`).
- Held-out test split (32 scenes incl. held-out furniture kinds), 256 episodes per condition, conditions
  static / dynamic (1-3 people), each with the yaw facing the sub-goal (as in tools/tier2_smoke), facing
  the commanded velocity (yaw mode 3, `yaw_face_velocity_prob`) and with the training yaw mix (50 % face
  goal, 30 % fixed, 20 % spinning). Policies are also evaluated behind the CBF shield (`--shielded`).
- Tier 2: `tools/tier2_eval_local_nav.py`, one headless Isaac Sim + Pegasus + PX4 SITL (instance 1)
  process per scene and controller, the same planned chain of 3-5 m sub-goals for each controller,
  collision = the Tier-1 rule on the ground-truth height map.

## Consequences (results in docs/STATUS.md, phase-3 section)
- The policy beats VFH+ and straight+shield on every held-out condition, but misses the phase-3 gate
  (static 0.906, dynamic 0.805 at ~1.4 m/s in Tier 1).
- Deploy the policy **behind the CBF shield**: in Tier 2 through PX4 the shield lifts the policy from
  0.789 to 0.922 of planned legs (it does not change Tier-1 success), so the shield belongs into
  training next (PLAN §3.2), together with a richer depth memory and a speed curriculum.

## Amendment 2026-12-10: dynamic target lowered to 85 %

Decision by Victor: the Tier-1 gate with moving people is lowered from >= 90 % to **>= 85 %** success on
held-out scenes (the other gate items are unchanged: >= 95 % static, 1.5-2 m/s, beats the classical baselines,
same policy >= 90 % in Tier 2 through PX4). Reason: with the AOS 7 + range-sensor rig, narrow doors
(0.8-1.0 m) and furniture gaps (0.7-0.9 m), people blocking a door are the dominant failure; the policy reaches
0.887 [0.844, 0.922] (`20261210-134340_p3a_main`, 256 test episodes), and a people/door fine-tune did not
improve it. Results: docs/STATUS.md "Phase 3 - AOS 7 + sensor rig".

