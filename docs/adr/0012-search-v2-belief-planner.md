# ADR 0012: Search model v2 (belief map, priors, learned scorer)

*Status: accepted for phase 5 (branch `search-v2`), 2026-12-10. A retrained v2 scorer was gate-evaluated
on 2026-12-11: gate NOT passed (statistical tie with classical on time-to-all, not a 20 % win). Results:
section 7 and docs/STATUS.md ("Search v2").*

## Context

Phase 5 (PLAN §5) needs a search planner that beats the classical NBV baseline by a resolved margin on
time-to-find-all. The v1 search stack had a binary RGB-coverage map, object hypotheses for confirmation,
uniform-ish bear placement and a token-only attention scorer trained by BC on the classical planner.
Victor decided that the simulator goes true 3D on branch `sim-v2` (scenes, sensors, raycast, grid, local
nav, vehicle are owned there). This branch owns the search model and keeps it behind interfaces so the
switch to 3D scenes is small.

## Decisions

### 1. Probabilistic belief grid (`dn_core/search/belief_grid.py`)
- Per cell of the fixed take-off window (coverage grid, 0.2 m): P(bear centre in cell), stored as an
  accumulated log-likelihood ratio on top of a prior that is recomputed from onboard geometry:
  `P = sigmoid(logit(prior) + llr)`.
- Per detector frame (the depth frame captured with the RGB image; applied when the detection arrives,
  i.e. after the detector latency, 0.3 s):
  - **miss**: each surface cell hit by a depth return inside the RGB frustum, not near a detection,
    gets `llr += log(1 - p_d(dist, off_axis, visible=1))` (one update per cell per frame, max p_d over
    rays). On the optical axis a miss at 1.5 m (p_d ~ 0.9) gives llr ~ -2.6, at 4 m (p_d ~ 0.28) ~ -0.32
    (unit test).
  - **detection**: cells around the 3D estimate get `log(1 + p_d * conf * g / p_fp_cell)` (Gaussian g,
    sigma 0.10 + 0.04 m per m), capped at 3.0 per frame because frames are correlated and real false
    positives repeat.
  - **found**: cells within 0.5 m of a confirmed hypothesis are cleared.
- Confirmation itself stays with the existing `ObjectBeliefMap` hypotheses (close-range, repeated
  detections), so the false-confirm rule is unchanged and comparable with v1.
- `mode="coverage"` turns the planning map into the old binary 'not yet seen' map (ablation).
- Pure numpy, no ground truth: `tests/test_search_v2.py::test_v2_observation_shapes_and_onboard_replay`
  replays an episode's recorded depth frames / detections / confirmations into a fresh world model +
  belief grid and reproduces the scorer observation within 1e-5.

### 2. Detector model interface (`dn_core/search/detection_model.py`)
`DetectionModel` protocol: `p_detect(dist, off_axis, visible_fraction)`, `fp_rate`, `latency`.
`LogisticDetectionModel` mirrors the emulated noisy-GT detector (recall 0.95 near, halves at 3.5 m,
edge penalty 0.3, visibility floor 0.5, 0.02 FP/frame, 69 x 42 deg RGB FOV, -15 deg pitch). The detector
stays EMULATED; on hardware it runs remotely with ~0.3 s latency, so the env default latency is now 0.3 s
(was 0.1 s). The parameters must be re-fitted from YOLO precision/recall (phase 4) - only the config
changes. **sim-v2 must provide** a rendered `visible_fraction` per detection (and ideally per surface
cell) so occlusion enters p_d instead of the 2.5D "surface hit = visible" rule.

### 3. Placement priors - the contract (`dn_core/search/priors.py`)
- **Generative (sim only), `ScenePriorSpec`**: room type from the furniture in the room (bed -> kids room
  with p 0.5 else bedroom; sofa -> living room; desk -> office; table -> dining; only boxes/cabinets/
  shelves/wardrobes -> storage; else other). Room weights kids 4, bedroom 2, living 2, office 0.7,
  dining 0.7, storage 0.5, other 1. Modes: on furniture 0.45 (support weights bed 3, sofa 3, box 1.5,
  shelf 1.5, cabinet 1, table 1, desk 1, piano 0.5; top <= 1.4 m), beside furniture 0.25, **hidden**
  0.15 (beside furniture with a wall or another piece within 0.6 m behind it: partly occluded), open floor
  0.15 (rooms weighted by type x area). Bears keep the generator's count, separation (1.5 m), footprint
  and solvability rules; >= 1 m from take-off. Implemented for the abstract env in
  `dn_sim/tasks/search_abstract.py::place_objects_with_prior` (the scene generator is not edited).
  **sim-v2 adopts this distribution in its 3D generator** (and may add under-table / on-shelf-inside
  placements once the camera can see them; then the runtime densities are re-measured).
- **Runtime (deployable), `RuntimePrior`**: only from what the drone observed - surface heights from its
  own depth returns: classes unknown / floor / support (0.25-1.45 m) / floor near a support / tall /
  floor near tall. Densities (bears per m^2) measured with `tools/calibrate_search_prior.py` on 300
  flat-stage train scenes (docs/results/search_v2/prior_calibration_flat.json): support 0.144, near
  support 0.050, near tall 0.013, open floor 0.008, unknown 0.032 (mean). Semantic labels (room type,
  furniture class) may enter only through `observed_labels` from the drone's own perception; GT room
  labels never reach the actor.

### 4. Observation and architecture (`dn_core/search/observation.py`, `dn_learning/models.py`)
- Map: 6 x 64 x 64 egocentric crop (0.4 m blocks, 25.6 m, heading frame) of the take-off-window maps:
  belief mass, RGB-seen fraction, occupied, known free, frontier, inside-window mask.
- Candidate tokens (21): map position, Euclidean distance, **planner path cost**, travel time
  (path / speed + yaw + dwell), **abort risk** p_fail(path), expected time incl. recovery, expected
  detections under the belief at the candidate's view (+ within confirm range), coverage gain, yaw
  change, confidence, kind one-hot, local unknown / seen fraction, local belief mass, gain per time.
- Global (8): time fraction, confirmed, explored m^2, seen m^2, candidate count, unresolved hypotheses,
  total belief mass, time left.
- `NavModelConfig` (travel time + stuck/abort risk) is calibrated from the latest local-nav evaluation
  (~/dn_runs/avo_eval/eval_main_aos7env.json, AOS-7 envelope, test split, 1.5-5 m legs: success 0.816
  static / 0.766 dynamic -> 0.20 abort per 3.25 m leg; speed 1.25 m/s between VFH+ 1.11 and the policy
  1.37 m/s; 3 s recovery). The abstract env now also *simulates* aborts with this model
  (`nav_failures=true`): the leg stops at a random point, 3 s hover, replan.
- `SearchV2Scorer`: CNN map encoder (3 conv, 16x16 feature map) -> features sampled at each candidate's
  map position (grid_sample) are concatenated to the token; a global token (globals + pooled map);
  2-layer transformer over [global, candidates]; one logit per candidate. The value head (critic) takes
  the trunk + **privileged** features and is not exported. Single-step horizon (multi-step was optional
  and is not implemented).
- Schema `search_v2` v1 includes the planning-map mode and prior on/off, so ablation checkpoints and
  ONNX exports are refused by a runtime configured differently.

### 5. Training (`dn_learning/train_search.py`)
1. **Privileged teacher** (`TeacherPlanner`, `env.teacher_costs`): for each deployable candidate,
   known path cost + GT geodesic distance from the candidate to the nearest unfound bear (minus a 1.5 m
   view radius) + 0.3 m per rad of yaw. It is restricted to the candidate set the student sees.
2. **BC + DAgger**: soft labels softmax(-teacher cost / 1 m); 400 teacher episodes (stage mix room 25 %,
   flat 50 %, large 25 %) + 2 DAgger rounds of 150 episodes with the student acting at beta 0.5 / 0.8,
   labels always from the teacher.
3. **PPO fine-tune**, asymmetric: actor = student, critic gets GT progress features
   (`critic_features`: unfound count, GT path distance to the nearest/second unfound bear, ...).
   Semi-MDP discount 0.995 per second of mission time, reward +10 found, +5 all found, -10 false confirm,
   -0.05/s, HEADER-style -0.02 per metre of teacher regret, 0.05 BC loss for stability.
   Curriculum room (6 it) -> flat (14) -> large (10), 28 episodes per iteration.
4. Run registry as for local nav (`RunLogger` task `search_v2`): status.json, stages.json, metrics,
   eval/val_*.json, ckpt bc_final/it*/best/final, exports/*.onnx; SIGTERM saves a resumable checkpoint;
   `--resume`. Model selection on the val split only (median time-to-all of 16 flat episodes).
- Curriculum stages (`STAGES` in search_abstract, config only): room 4.5-6.5 x 4-6 m, 1 room, 1-3
  bears, 120 s; flat = generator default 10-16 x 8-13 m, <= 6 rooms, 3-5 bears, 300 s; large 16-22 x
  12-16 m, <= 9 rooms, 4-6 bears, 480 s, 24 m map half extent.

### 6. Privileged-information audit
| quantity | actor (deployable) | where privileged info is used |
|---|---|---|
| bear positions | never | teacher costs, critic features, oracle, scoring |
| scene extent / room count / room types | never (fixed 40 m / 48 m window around take-off) | placement prior (sim), evaluation |
| reachability | known-free map path costs only; unreachable goals cost 4 s | env flight on the GT flight map |
| abort risk | model of path length (config) | the env samples aborts with the same model |
| prior | observed surface heights only | ScenePriorSpec places bears (sim) |
| detector | `DetectionModel` config; detections with 0.3 s latency | noisy-GT detector (sim) |
The observation-replay test enforces the actor column.

### 7. Results and gate (2026-12-11)
Retrained (`20261210-232951_v2_main_crashfix_8d63e3aa6231`, same BC->DAgger->PPO pipeline, run after the
cone+occlusion detector and bear-placement fixes - `6e20f00`, `c3c3bbd`) to pick up those changes: best
val median time-to-all (censored) **80.5 s** at PPO it 25 (room->flat->large curriculum), finished cleanly
(no crashes, unlike the avoidance GPU job the same night). That is well below the prior run's 125.75 s on
the same metric, though the two runs are not on identical code/scenes so the improvement isn't attributable
to one change.

Phase-5 gate (`tools.run_baselines --stage large --split test --episodes 200 --gate learned`, exported
`exports/best.onnx`, paired against classical on the same 200 seeds):

| planner | found fraction | all found | median time-to-all (censored, s) |
|---|---|---|---|
| oracle (privileged) | 1.000 [1.00, 1.00] | 1.00 [1.00, 1.00] | 44.5 |
| **learned** | 0.942 [0.924, 0.959] | 0.765 [0.705, 0.82] | 313.75 |
| classical | 0.939 [0.922, 0.954] | 0.725 [0.66, 0.79] | 289.125 |
| random | 0.820 [0.795, 0.844] | 0.39 [0.325, 0.46] | 480.0 |

`GATE {"median_reduction": [-0.085, -0.244, +0.058], "false_confirm_diff": [0,0,0], "passed_time": false,
"passed_false_confirms": true, "passed": false}`. **Gate (>= 20 % lower median time-to-all vs classical,
resolved CI): NOT passed** - the point estimate is a median time-to-all *2 % slower* than classical (not
20 % faster), and the CI [-24 %, +6 %] straddles zero, so the result is a statistical tie, not a resolved
loss either. On the other measures the learned planner is at least as good as classical on this run: found
fraction and all-found rate are both slightly higher (0.765 vs 0.725), path length is shorter (175 m vs
192 m), nav aborts are fewer (11.5 vs 12.5), and false confirms are equal (0 for both) - it isn't failing
to find bears or confirming false ones, it is simply not *faster* by the required margin. Report:
`~/dn_runs/search_v2/eval/gate_crashfix_test_large.json`.

Next steps to close the gap: more PPO iterations (this run did only 30 total, well short of what the
avoidance policies use), a value-function / advantage check given `explained_variance` was still
climbing (0.52->0.69) rather than plateaued, and/or comparing the single-step scorer's candidate choices
against the teacher's regret directly rather than only the end-to-end time-to-all metric.

## Consequences
- Baseline numbers are not comparable with STATUS 'phase 2' baselines: latency 0.3 s, speed 1.25 m/s,
  nav aborts and prior placement make every planner slower; all planners were rerun on the same seeds.
- The env is ~0.5-0.8 s CPU per decision (candidate generation + depth ray marching dominate), so PPO
  is sample-limited (~1k episodes); the GPU only trains the small network.
- **sim-v2 must provide**: (1) a `Scene`-like object with objects and the placement metadata from
  ScenePriorSpec; (2) depth frames as `DepthPoints` and detections as `Detection` (same messages);
  (3) `visible_fraction` per detection; (4) a ground-truth flight map / path oracle for the env's flight
  and the teacher's geodesic distances. The belief grid, priors, observation and scorer need no change
  for 3D as long as the planning map stays a 2D grid over the flight slab; a 3D belief (per voxel
  surface) would bump the schema.
