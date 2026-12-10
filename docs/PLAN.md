# DroneNation v1: Plan for the new repository

*Draft, 2026-12-09. Builds on [LESSONS_LEARNED.md](LESSONS_LEARNED.md).*

## 0. Goal and constraints

**Mission (only goal for now):** find all objects of a given type (teddy bears first) in an unknown, cluttered indoor space, in the least time, without collisions.

**Required capabilities**
- **Smart obstacle avoidance.** It must plan around obstacles, handle moving obstacles and go through tight gaps, not just brake in front of walls.
- **Generalization.** It must work in rooms, layouts, clutter and object placements it has never seen, not just one warehouse.
- **A realistic path to hardware.** PX4 is the flight controller. There are two simulation tiers:
  - **Tier 1, training:** Isaac Lab, *without* PX4. A modelled "PX4-like" velocity controller stands in for it.
  - **Tier 2, validation:** Isaac Sim + **Pegasus Simulator** + **PX4 SITL**.
  - **Tier 3, later:** a real drone.

---

## 1. What the state of the art says (and what we take from it)

| Source | What they do | What we take |
|---|---|---|
| **Zhang et al., ZJU / FAST Lab, 2026**: *High-Speed Vision-Based Flight in Clutter with Safety-Shielded RL* ([arXiv 2602.08653](https://arxiv.org/html/2602.08653)) | PPO in **Isaac Lab**, 1,000 parallel drones, 16 procedural scenes. The actor sees a noisy 100×60 depth image + velocity + attitude + goal, with a GRU. The critic gets noise-free state (asymmetric). At deployment a **CBF-QP safety filter** corrects commands (~13% of steps, ~91 µs). **PX4 tracks the output at 100 Hz.** Real flights up to 7 m/s, 80 to 100% success. | The recipe for our learned avoidance: Isaac Lab, asymmetric actor-critic, noise, a GRU and a safety shield, with PX4 as the tracker. |
| **NavRL**, Xu et al., CMU 2024/25 ([arXiv 2409.15634](https://arxiv.org/html/2409.15634v2)) | PPO in Isaac Sim, up to 1,024 drones. Static obstacles come in as **ray-cast range matrices from a voxel map**, dynamic obstacles as a list (position, velocity, size). The output is a **3D velocity command**, capped at 2 m/s. A velocity-obstacle LP shield sits on top. Zero-shot on a real drone with a Jetson Orin NX, with pedestrians. NavRL++ (2026) adds system-level sim-to-real fixes. | Use **velocity setpoints** as the action, and feed **map-derived range features** instead of raw pixels. That separates the policy from camera specifics. Handle dynamic obstacles explicitly. |
| **Anticipatory Risk-Guided RL**, HUST 2026 ([arXiv 2607.23565](https://arxiv.org/html/2607.23565)) | Input is a stack of 15 range maps (34 az × 6 el bins, very close to our old sector memory) + goal + velocity, through a CNN + TCN. The output is body-frame velocity. An **auxiliary head predicts a collision-risk map**, supervised by privileged sim state during training only. Isaac Sim / OmniDrones, Jetson Orin NX + D435i + PX4, zero-shot. | Our **sector-memory idea was on the right track**. Add a time stack and a privileged auxiliary risk target. |
| **Depth Transfer**, TU Delft 2025 ([arXiv 2505.12428](https://arxiv.org/html/2505.12428)) | Train on clean sim depth, then align a real stereo-depth encoder into the same latent space with adversarial domain adaptation. Nearly 2× avoidance success with stereo input. Beats EGO-Planner in AvoidBench. | Plan for a **depth-encoder adaptation step** before hardware, not just noise injection. |
| **Mastering cluttered tracks**, SJTU, RA-L 2025 ([arXiv 2512.09571](https://arxiv.org/pdf/2512.09571)) | Isaac Lab-based "DiffLab" with **calibrated drag and control delay**. Two phases: soft-collision training first, then hard-collision fine-tuning. Adaptive noise curriculum, Lipschitz smoothness loss. A 0.46 kg drone at over 5 m/s. | Calibrate the dynamics and delay. Use the **soft-then-hard collision curriculum** and smoothness regularization. |
| **HyperDrone**, UC Berkeley 2026 ([arXiv 2610.28950](https://arxiv.org/pdf/2610.28950)) and **Aerial Gym**, NTNU 2025 ([arXiv 2503.01471](https://www.arxiv.org/pdf/2503.01471)) | GPU ray-cast or ray-traced rendering at very high FPS. HyperDrone trains on **ProcTHOR** indoor scenes. Aerial Gym has GPU depth ray-casting about 10× faster than native rendering. | We don't need RTX rendering for depth during training. **GPU ray-cast depth** is enough and fast. ProcTHOR-style procedural houses are a ready source of indoor variety. |
| **ARiADNE / HEADER / GRATE**, NUS 2023 to 2025 ([ARiADNE](https://arxiv.org/pdf/2301.11575), [HEADER](https://arxiv.org/html/2510.15679v1), [GRATE](https://arxiv.org/pdf/2509.12863.pdf)) | RL exploration planners that use **attention over a graph of candidate viewpoints**. HEADER uses an **expert-guided reward**: a privileged planner gives the "right" waypoint and the policy is rewarded for matching it. GRATE (graph transformer + SAC) reports about 21% less time than TARE/FAEL. All of them work on real robots. | This is what PlannerCX should have been: an attention scorer over real candidates, trained with **dense expert-guided reward** instead of sparse bear rewards plus imagination. |
| **FUEL** (HKUST) and **Shield AI Nova 2** ([Shield AI](https://shield.ai/autonomy-for-the-world-indoor-exploration-with-nova-2/)) | FUEL clusters frontiers, orders them with a TSP and refines viewpoints. Nova 2 (industry, indoor GPS-denied clearing) found that plain **frontier exploration doesn't scale well in 3D** and uses **sampled next-best views ranked by information gain** on a 5 cm 3D map. | The classical baseline and candidate generator: **information-gain next-best-view plus frontier clusters**. |
| **VLFM**, Boston Dynamics AI Institute 2023 ([arXiv 2312.03275](https://arxiv.org/pdf/2312.03275)) and **UAV-ON** benchmark 2025 ([arXiv 2508.00288](https://arxiv.org/pdf/2508.00288)) | VLFM scores frontiers with a vision-language model, deployed zero-shot on Spot. UAV-ON shows that pure LLM/VLM drone object search is still weak: ≤7.3% success and more than 30% collisions. | **Semantic priors help** (bears are more likely on sofas and shelves than on the ceiling), but language models shouldn't fly the drone. Use them as an optional scorer feature later. |
| **Skydio Deep Neural Pilot** ([Skydio blog](https://www.skydio.com/blog/deep-neural-pilot-skydio-2)) | A learned pilot trained by imitating the production **classical planner** as the teacher (CEILing), from about 3 h of logs. Skydio says it didn't yet beat the planner. | **Classical teacher, then learned student.** This is cheap, data-efficient bootstrapping, and the teacher stays as a fallback and baseline. |

**Common pattern across the systems that work on real drones:** a learned *local* policy outputs **velocity setpoints** from **depth-derived features**. PX4 or a geometric controller tracks them. A **safety filter** sits on top. Above that, a **graph or map-based planner** picks viewpoints. *Nobody* who reached real flight learned attitude or thrust for this kind of task.

---

## 2. Target architecture

```
                 ┌───────────────────────────────────────────────────────┐
  0.5–2 Hz       │ SEARCH PLANNER (learned scorer + classical fallback)  │
                 │  candidates: frontier/NBV viewpoints, detections to   │
                 │  verify, doorways  → attention scorer → goal + look-at│
                 └───────────────▲───────────────────────┬───────────────┘
                                 │ maps, beliefs         │ Goal(pos, yaw/look-at)
  ┌──────────────────────────────┴───────┐       ┌───────▼───────────────────┐
  │ WORLD MODEL (classical)              │       │ GLOBAL PATH (A*/JPS on    │
  │  • occupancy voxel map (nvblox-like) │──────▶│ voxel map) → sub-goals    │
  │  • coverage / "seen" map             │       └───────┬───────────────────┘
  │  • object belief map (per class)     │               │ next sub-goal (≤5 m)
  └───▲─────────────────────────▲────────┘       ┌───────▼───────────────────┐
      │                         │      20–50 Hz  │ LOCAL NAV POLICY (RL)     │
  ┌───┴────────────┐   ┌────────┴────────┐       │ depth-range stack + vel + │
  │ PERCEPTION     │   │ STATE ESTIMATE  │──────▶│ sub-goal → v_cmd, yaw_rate│
  │ detector (GT+  │   │ sim: GT+noise   │       └───────┬───────────────────┘
  │ noise → YOLO)  │   │ real: EKF2/VIO  │       ┌───────▼───────────────────┐
  └───▲────────────┘   └────────▲────────┘       │ SAFETY SHIELD (CBF/VO)    │
      │ RGB, depth              │ IMU, pose      └───────┬───────────────────┘
  ┌───┴─────────────────────────┴──────────────────────┐ │ velocity + yaw setpoint
  │ VEHICLE: Tier1 Isaac Lab + "PX4-like" vel loop model│◀┘ (TrajectorySetpoint)
  │          Tier2 Isaac Sim + Pegasus + PX4 SITL       │
  │          Tier3 real drone + PX4                     │
  └─────────────────────────────────────────────────────┘
```

**Why this split**
- **Avoidance is learned where learning shines:** reactive, dynamic, depth-driven behaviour. It works on a *local* sub-goal at most 5 m away, so it doesn't have to know about the mission.
- **Search is learned where it pays off:** which viewpoint to visit next, where bears are likely, how to order rooms. It runs on a map, not on pixels, so it trains fast in an abstract env and generalizes across layouts.
- **Everything in between stays classical** (mapping, global path, detection-to-3D, safety). Those parts are well-solved, debuggable, and needed on hardware anyway.
- **The camera heading is independent:** the planner sends a look-at point. Yaw is commanded separately from translation, and PX4 does this natively.

---

## 3. Components in detail

### 3.1 Vehicle and the "PX4-like" model (Tier 1)
- Use a **real airframe** (Holybro X500 v2, or a smaller indoor frame once chosen) with mass, inertia, thrust/torque coefficients and drag from its PX4/Gazebo model.
- In Tier 1, **don't learn attitude control.** Use a GPU-batched geometric or PID cascade (velocity loop, then attitude, then rates) that **imitates PX4's multicopter controller**, with its gains taken from PX4's default parameters.
- **System identification gate:** record step responses of velocity and yaw-rate setpoints in Tier 2 (Pegasus + PX4) and fit the Tier 1 model to them (lag, overshoot, delay). Randomize around the fitted values in training (mass ±15%, delay 20 to 80 ms, response time ±30%). The SJTU and ZJU papers both emphasize calibrated delay and drag.
- **Physics sanity test suite** (lesson #2): hover, step responses and attitude limits, run automatically in CI before any training.

### 3.2 Local nav policy: the "smart avoidance"
- **Inputs (actor):**
  - A stack of the last N **range maps** (azimuth × elevation bins, our sector memory upgraded) from the depth camera plus a short-term local voxel memory.
  - Body velocity and gravity direction.
  - The sub-goal in body frame.
  - The previous action.
  - Optionally a dynamic-obstacle list (NavRL style).
- **Critic (privileged):** true obstacle geometry and velocities, true distance-to-collision, and a Dijkstra cost-to-go.
- **Outputs:** body-frame velocity (bounded by `v_max`) + yaw rate, or yaw *setpoint* when the planner demands a look-at. Use a Beta or tanh-squashed distribution.
- **Training:**
  - PPO, recurrent (GRU) or TCN, on GPU-vectorized Isaac Lab envs (target ≥ 50k env-steps/s, versus about 1.5k before).
  - Curriculum: soft collisions, then hard collisions. Static clutter first, then moving obstacles (people, swinging doors). Then narrow gaps and doorways.
  - Rewards: progress along the Dijkstra field, collision, a CBF-style safety margin, smoothness. Use the **auxiliary collision-risk head** (HUST).
- **Safety shield at deployment:** CBF-QP or VO-LP on the commanded velocity. Log how often it intervenes; that is a key health metric.
- **Baselines it must beat:** (a) a velocity safety filter alone, and (b) a classical local planner (VFH+ or an EGO-Planner-style optimizer in Tier 2), on the same scenes.
- **Sim-to-real for depth:** a realistic stereo noise model (range-dependent error, holes, edge flicker, minimum range) in Tier 1. Later, a Depth-Transfer-style encoder alignment with real D435-class data.

### 3.3 World model (classical, shared by sim and real)
- **Occupancy:** a GPU TSDF/ESDF or voxel map (nvblox-style; runs on Jetson in Isaac ROS). In Tier 1 we can build it cheaply from ray-cast depth.
- **Coverage map:** which surfaces have been *seen by the RGB camera* within detection range and angle. This is different from occupancy: a bear behind a sofa is "known free space" but "not seen".
- **Object belief map:** per class, a probabilistic grid or set of 3D hypotheses. Detections are fused with depth (box centre plus median depth), and missed detections lower the belief.

### 3.4 Perception
- One `Detection` message: class, confidence, 2D box, 3D estimate, covariance, timestamp.
- Backends:
  1. **Noisy GT** for training: occlusion-aware, with range- and angle-dependent recall, false positives and latency.
  2. **YOLO** on rendered RGB in Tier 2, fine-tuned on synthetic bears with randomized textures, lighting and occlusion. Try an **open-vocabulary** model (YOLO-World / YOLOE class) for "any given type".
  3. The same model on real images later.
- Calibrate backend 1's noise from backend 2's measured precision and recall per distance and angle.

### 3.5 Search planner
- **Candidates** (from the world model): next-best-view samples ranked by information gain (unseen surface area visible), frontier-cluster viewpoints, verification views for uncertain detections, and doorway/staging points into unvisited rooms. Keep the reachability and approach logic from v0.
- **Classical baseline (built first):** an info-gain / travel-time ratio with TSP ordering over clusters (FUEL / Nova 2 style). Plus **random-candidate** and **oracle** baselines (lesson #4).
- **Learned scorer:** an attention / graph transformer over candidate tokens + drone token + room-graph tokens, choosing goal + look-at.
  - Trained first by **imitation of the oracle or classical planner** (Skydio-style teacher/student).
  - Then PPO with **expert-guided dense reward** (HEADER) plus time-to-find reward.
  - Privileged critic.
- **Semantic priors** (phase 2): features such as "candidate is near furniture of type X". Optionally a VLM-derived prior per room (VLFM idea), never in the control loop.
- **Training env:** a fast abstract env (a 2.5D grid world with the same candidate generator and a detection model) for millions of decisions, then fine-tuning in Tier 1 with the real local policy flying.

### 3.6 Environments and generalization
- **Procedural indoor generator:** rooms and corridors, doors, furniture from asset libraries (Isaac assets, ProcTHOR-like layouts), random clutter. **Bears are placed by a prior**: on or under furniture, partly occluded, at varying scale, texture and pose.
- **Dynamic elements:** walking people (simple scripted motion), moving boxes, opening doors.
- **Splits:** a train set, a held-out validation set, and a **held-out test set of layouts and assets never used in training**. Report generalization on the test set only.
- **Solvability check** for every generated scenario: every bear reachable and visible from somewhere (lesson #4).

### 3.7 Tier 2: Isaac Sim + Pegasus + PX4 SITL
- Pin Pegasus to the versions it is tested on (currently **Isaac Sim 5.1 + PX4 v1.14.3**, Ubuntu 22.04, per [Pegasus docs](https://pegasussimulator.github.io/PegasusSimulator/source/setup/installation.html)). Check whether a newer PX4 works before upgrading.
- Use the same scenes, same airframe and same sensors as Tier 1, so policies move between tiers without code changes.
- **Runtime:** ROS 2 nodes (perception, world model, planner, local policy as ONNX/TensorRT, shield). They talk to PX4 via `px4_msgs` / XRCE-DDS in **offboard mode**, sending `TrajectorySetpoint` (velocity + yaw / yaw rate). The same nodes run later on a companion computer.
- **Uses:** system ID for Tier 1, closed-loop regression tests ("mission suite"), and timing and latency checks.

---

## 4. Repository structure (rough)

```
drone-nation/
├── docs/                    # LESSONS_LEARNED, PLAN, ADRs (one decision per file)
├── configs/                 # Hydra/YAML: vehicle, sensors, scenes, tasks, training runs
├── dn_core/                 # pure-Python, sim-agnostic: typed interfaces, math, schemas
│   ├── interfaces/          # StateEstimate, Setpoint, DepthFrame, Detection, Goal, ...
│   ├── mapping/             # occupancy, coverage, object belief
│   ├── planning/            # candidates, classical planner, global path, shield
│   └── perception/          # detection backends behind one interface
├── dn_sim/                  # Tier 1: Isaac Lab tasks, vehicle model, procedural scenes
│   ├── vehicle/             # airframe params, PX4-like controller, sysID fitting
│   ├── scenes/              # procedural indoor generator, asset sets, solvability checks
│   └── tasks/               # local_nav, search (abstract + full), eval suites
├── dn_learning/             # policies, trainers, imitation, export (ONNX/TensorRT)
├── dn_ros/                  # Tier 2/3 runtime: ROS 2 nodes, launch, PX4 offboard bridge
├── tools/                   # physics sanity checks, viz/telemetry, run index, reports
├── tests/                   # unit + smoke (1k-step train, ckpt round-trip, sanity)
└── docker/                  # pinned Isaac Sim/Lab + Pegasus + PX4 images
```

Ground rules (from the lessons):
- Every run saves its full config and schema version next to its checkpoints, and runs are tracked (W&B or MLflow).
- Training and evaluation share one step function.
- No machine-specific paths.
- No weights, venvs or logs in git (use git-LFS or an artifact store).

---

## 5. Phases and exit criteria

| # | Phase | Main work | Exit criterion (gate) |
|---|---|---|---|
| 0 | **Foundation** (1 to 2 wk) | Repo skeleton, interfaces, configs, Docker with pinned Isaac Sim/Lab, CI, experiment tracking | CI green; an empty Isaac Lab task runs ≥ 10k steps/s |
| 1 | **Vehicle + PX4 tier up** (2 to 3 wk) | Airframe model and PX4-like controller in Isaac Lab; Pegasus + PX4 SITL with one scene; step-response sysID; physics sanity suite | Tier 1 velocity step responses match Tier 2 within agreed tolerance; sanity suite passes |
| 2 | **Scenes + sensors** (2 to 3 wk) | Procedural indoor generator, GPU ray-cast depth with noise model, RGB in Tier 2, solvability checks, dynamic actors | 1,000 random scenes, all solvable; depth noise statistics documented |
| 3 | **Local nav policy** (4 to 6 wk) | Point-to-sub-goal task, curriculum, asymmetric PPO, risk head, shield; classical baselines | Held-out scenes: ≥ 95% success static, ≥ 85% dynamic (lowered from 90 % on 2026-12-10, ADR 0006) at 1.5 to 2 m/s, beating baselines; same policy ≥ 90% in Tier 2 through PX4 |
| 4 | **World model + perception** (3 to 4 wk, partly parallel to 3) | Occupancy, coverage and belief maps; noisy-GT detector; YOLO fine-tune on synthetic bears; calibration | Detector precision/recall curves measured; noisy-GT matches YOLO stats |
| 5 | **Search planner** (4 to 6 wk) | Abstract search env; oracle, random and classical NBV/TSP baselines; imitation then RL attention scorer | Learned scorer beats classical by a clear, statistically resolved margin on time-to-find-all (held-out layouts, ≥ 200 episodes, CIs) |
| 6 | **Full-stack integration** (3 to 4 wk) | Planner + local policy + maps + detector in Tier 1, then in Tier 2 via ROS 2 + PX4 | End-to-end mission suite in Tier 2: ≥ 90% find-all, 0 collisions on held-out scenes; time-to-find reported |
| 7 | **Hardware prep** (later) | Airframe and companion computer choice, depth-encoder adaptation, HIL, tethered or netted flights | Separate plan |

Rough total to a full Tier 2 mission: **5 to 7 months part-time**. That's in line with v0, but this time it leads to something that flies through PX4.

---

## 6. Metrics (from the first day of each phase)
- **Mission:** time to find all objects, time to first find, fraction found within the time budget, path length, energy proxy.
- **Safety:** collisions per 100 m, minimum clearance, shield intervention rate.
- **Generalization:** every number reported on the held-out test layouts, with seeds and 95% confidence intervals.
- **Sim-to-sim:** the same metric in Tier 1 vs Tier 2. The gap is a tracked number, not an anecdote.

---

## 7. Main risks and mitigations

| Risk | Mitigation |
|---|---|
| The Tier 1 PX4-like model differs from real PX4, so the policy fails in Tier 2 | SysID gate in phase 1, randomization around the fitted values, and Tier 2 regression from phase 3 on |
| Isaac Lab, Isaac Sim and Pegasus version drift | One pinned Docker image for both tiers. Upgrade only on purpose, with the sanity suite |
| The learned planner again fails to beat classical | Classical is the shipping default; RL is an upgrade that must earn its place (§5 gate). Imitation first makes "at least as good" likely |
| Throughput lower than planned | GPU ray-cast depth instead of RTX rendering; abstract env for the planner; profile in phase 0 |
| Indoor state estimation on hardware (no GPS) | Train with estimator noise and drift now; decide on VIO, optical flow or mocap before phase 7 |
| Scope creep (VLMs, swarms, interception) | Out of scope until phase 6 passes |

---

## 8. Decisions needed from Victor
1. **Target airframe class:** X500-size (1 to 2 kg, matches Pegasus defaults) or a smaller indoor frame (about 250 to 500 g)? This sets mass, speeds and gap sizes.
2. **Target object classes:** bears only, or open-vocabulary from the start?
3. **Speed target** for the local policy: 1.5 to 2 m/s (indoor-safe, my recommendation) or higher?
4. **Compute:** the GPU machine for Isaac Lab training, and whether a second machine runs Tier 2 nightly.
5. **Your answer #2 got cut off** ("yes the drone…"). Please finish it. I've assumed it means a real drone is planned eventually.
