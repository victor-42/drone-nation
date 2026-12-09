# DroneNation: Lessons Learned (drone-nation-0, Jan to Oct 2026)

*Written 2026-12-09 as the starting point for the new `drone-nation` repository.*
*Sources: the `drone-nation-0` repo (48 commits, 2026-01-11 to 2026-10-22), its `report/index.md`, `train_sim/flight_control/next_improvements.md` and the other design notes and dev logs, the Aug 2026 planner-proposal chat, and project memory.*

The new repo is meant to move toward a **realistic setup**: software-in-the-loop flight controllers (PX4 first, others later) and possibly real drones. Every lesson below is written with that move in mind. Each one says what happened, what we learned, and what it means for the new repo.

---

## 0. TL;DR: the ten lessons that matter most

1. **Most of the effort went into the part a real drone already has.** Roughly two-thirds of the ~280 hours went into teaching RL to *fly* (hover, attitude, heading, station keeping). PX4 does that out of the box, and does it better. Our own Jan 2026 blueprint said "do not assign full low-level flight to RL for PoC", and we did it anyway. In the new repo, PX4 (or another FC) flies. RL decides *where to go and where to look*.
2. **Check the physics before you train.** The first weeks of "not converging" were a drone body that weighed **47,124 kg**: it was in free fall in every episode, whatever the policy did. A 5-minute throttle sweep would have caught it. Every new sim, vehicle or FC gets a scripted, non-learned sanity test before any training.
3. **Our Isaac drone was not a real drone.** It used a hand-tuned rigid body (1 kg, inertia about 5 to 10 times a real 1 kg quad), force and torque applied straight to the body, a 60 Hz P-loop, no motors, no estimator, no latency and no sensor noise. Policies trained on that will not carry over to PX4 or real hardware without rework. See §2 and §9.
4. **Check that the environment is solvable before blaming the policy.** In the PlannerCX sim-sim, 60% of the bears could not be reached, frontier and sighting targets almost never passed the reachability filter, and the approach step stopped 1.4 m short of the "found" radius. Weeks of "the planner doesn't learn" were mostly environment bugs. Run an oracle and a random baseline first.
5. **Baselines from day one.** At the end, the learned planner (PlannerCX, best 69% of bears found) still **loses to picking a random candidate (87%)**. A classical frontier or coverage planner should be the default that any RL planner has to beat.
6. **Pick the observation and action interface for the real system, not for the simulator.** Things that only exist in sim (ground-truth poses, a perfect depth raycast, instant detections) crept into the observation and reward. Design the interface from what PX4, a real depth camera and a real detector actually give you, then build the sim to produce the same thing (noise, latency and dropouts included).
7. **Treat sim speed as a requirement, not a bonus.** ProjectAirSim with PX4 and ROS couldn't run fast or in parallel, which forced the Isaac pivot. In Isaac we still got only about 1,000 to 1,500 steps per second, because of a CPU/NumPy env loop driving SB3. Decide on purpose which layer trains in which simulator.
8. **Use one shared network only when the tasks don't fight each other.** Heading and translation on one shared trunk collapsed four times in a row. Splitting the branches fixed it. Later we merged them back. Changing the architecture blind cost weeks each time.
9. **Training tooling bugs look like RL problems.** Examples: resume silently dropped hyperparameters, eval stepped physics twice ("trains well, evals badly"), an unbounded list made runs slower over time, `log_std` collapsed on warm starts, and a zero-centred action head was biased against hover throttle. Each of these looked like "the policy doesn't learn".
10. **Track experiments and keep the repo clean.** Checkpoints and run logs were deleted when architectures changed, so run counts are now estimates. There are ~500 KB of design markdown spread over 20+ files, hard-coded `/home/victor/...` paths, and a venv, a 6.5 MB YOLO weight file and 7 MB PDFs inside the repo. The new repo needs experiment tracking, versioned configs and a clean layout from the first commit.

---

## 1. What we built (short timeline)

| When (2026) | Stage | Outcome |
|---|---|---|
| Jan | **PX4 SITL + ROS 2 + ProjectAirSim** stack (XRCE-DDS agent, `main_controller` ROS package, launch file, WSL2 support) | Working. First flight, random-waypoint fly-out and back. |
| Mar to Apr | Vision and tooling: RGB camera, YOLOv8n detector node, System Monitor GUI, `run_sim_stack.py` | Working end-to-end demo mission through PX4 with a scripted baseline policy. |
| Apr to May | Scaling research: sim speed-up, parallel PX4 instances, multi-drone collision test | Showed ProjectAirSim + PX4 can't give the throughput RL needs. |
| May to Jul | **Isaac Sim pivot**, AntBrain v1 (PPO, SB3, curriculum) | Waypoint following worked once the mass bug was fixed. Heading collapsed 4 times. |
| Jul | AntBrainV2 (split translation/heading branches) | First fully stable heading-aware waypoint following (~98% success). |
| Jul | Planning detour: GlobalPlanner, split-brain v2 to v4, WorldModel, GPlan, GPlanPointer | Dead end. The self-supervised world model collapsed and GPlan never got above ~40% success. |
| Jul to Aug | Env v2: full warehouse, 16x12 raycast "stereo depth" instead of lidar, 360° sector memory; AntBrainNext, AntBrainCX | ~92% / ~77% on scattered waypoints. **Station keeping with heading never solved (0%).** |
| Aug to Oct | PlannerCX (Dreamer-style world model + pointer over candidates) in a NumPy "sim-sim" | Best 69% of bears found. Below random candidate choice (87%). Not yet run in Isaac or on PX4. |

Status at handover: the **full stack (planner + AntBrain + detector) has never run end-to-end in Isaac, and no learned policy has ever flown through PX4.** The only thing that ever flew through PX4 was the scripted baseline mission from April.

---

## 2. Open question answered: what mass does the drone have in Isaac Sim?

**Answer: 1.0 kg.** It is set by hand, overriding the asset's own mass. Everything else that defines how the drone flies is hand-tuned around that number.

Where: `train_sim/envs/world/env_builder.py`, the "Spawn drone" section of `build_scene()`. `EnvBuilderV2` (full warehouse) inherits it unchanged.

| Parameter | Value | Note |
|---|---|---|
| Asset | `Isaac/Robots/Crazyflie/cf2x.usd` | Real Crazyflie: ~27 g. The 4 rotor links and joints are deactivated (`SetActive(False)`), leaving one rigid body. |
| **Mass** | **1.0 kg** (`UsdPhysics.MassAPI ... CreateMassAttr().Set(1.0)`) | Chosen so that `drone_max_thrust = 19.62 N` (= 2 × 9.81) puts hover at 50% throttle. |
| Diagonal inertia | **(0.15, 0.15, 0.2) kg·m²** | Chosen for **control-loop stability**, not realism. A real ~1 to 1.5 kg quad is roughly 0.01 to 0.03 kg·m². So the sim drone is about **5 to 15 times slower to rotate** than a real one. |
| Linear / angular damping | 0.15 / 2.5 (PhysX) | Artificial. The angular damping in particular hides instability that a real airframe wouldn't have. |
| Max thrust | 19.62 N total, applied as one body-z force | Thrust-to-weight 2.0. No per-motor thrust, no motor lag, no mixer. |
| Hover throttle | 0.5 nominal, 0.50 to 0.52 measured | In the policy's normalized action space [-1, 1], hover is at 0. |
| Physics / control rate | 60 Hz, one action per physics step | The attitude and rate loops are P-only, with no sub-stepping. |

**How we got there** (from `next_improvements.md`):

1. The stock `Quadcopter/quadcopter.usd` had no explicit mass, and PhysX auto-computed **47,123.9 kg**. Full throttle fell exactly like zero throttle. This alone explains every "not converging" run before the fix.
2. Setting the mass to 1 kg and then switching to the cleaner Crazyflie asset fixed control authority. But cf2x's tiny 9 cm geometry gave an auto-computed inertia of about 1.7e-5 kg·m², so a 15° roll command snapped the drone to 95° in one step.
3. Inertia 0.02 then gave a bang-bang oscillation at about 100 rad/s. A discrete P-loop at 1/60 s is only stable when `Kp·dt/I` is below about 1 to 2, and here it was 3.75. Inertia 0.15 puts that ratio at about 0.5.

**For comparison,** the ProjectAirSim/PX4 config (`sim_config/robot_quadrotor_px4_sitl.jsonc`) uses a **1.0 kg frame plus 4 × 0.055 kg props = 1.22 kg**, with box inertia (0.18 × 0.11 × 0.04 m) and drag coefficient 0.325. So **the two simulators in this project never modelled the same vehicle.**

**Lesson for the new repo:** inertia was turned into a tuning knob to make a crude 60 Hz controller stable. The vehicle model should come from a real airframe (for example the PX4 x500 / Holybro X500 v2 parameters, or whatever frame we actually buy), with motors and a real rate controller (PX4's). The *simulator* should never be tuned to make the *policy* work.

---

## 3. Simulation and physics

**What happened**
- ProjectAirSim (Unreal-based) was realistic and PX4-native, but it ran as one instance at real time. Speed-up via clock scaling broke PX4 sync (`lock-step: false`), ROS QoS depth 1 dropped messages, and YOLO couldn't keep up. `run_sim_stack.py` even has to kill duplicate simulators by force.
- Isaac Sim was adopted for throughput. But the training envs drive Isaac through `omni.isaac.core` `RigidPrimView` with a **NumPy/CPU step loop and SB3**, about 1,000 to 1,500 steps/s. That is far below what GPU-tensor Isaac Lab envs reach.
- The planner layer moved further down, to pure Python "sim-sim" envs (GPlan, `SyntheticSearchEnv`), to get enough rollouts. Those envs had their own geometry bugs (§6).
- Collision detection was unreliable early on (missed fast collisions, false triggers).
- USD composition gotcha: `RemovePrim()` on referenced content silently does nothing. `SetActive(False)` is the right call.
- Hard-coded asset paths (`/home/victor/isaac/Assets/Isaac/4.5`) tie the code to one machine and one Isaac version.

**Lessons**
- Use **three fidelity tiers, on purpose**:
  1. a fast abstract env for the planner (thousands of episodes per minute),
  2. a GPU-parallel physics env (Isaac Lab) for anything that needs dynamics or sensors,
  3. PX4 SITL with realistic timing for validation, plus HIL or real flight later.
  Each tier must expose **the same interface** to the layer being trained, and each needs an automated check that it agrees with the tier above.
- If Isaac stays in the stack, use **Isaac Lab's GPU env API** (vectorized torch tensors, no per-env Python loops) instead of hand-rolled NumPy VecEnvs. For PX4 SITL in Isaac, look at **Pegasus Simulator**, which already bridges Isaac Sim to PX4/ArduPilot over MAVLink, before building our own bridge.
- **Version-pin the simulator and assets**, and resolve asset paths through config or environment variables.
- **Simulator choice is still open** for the PX4 tier. Gazebo (gz) is PX4's first-class SITL target. Pegasus/Isaac gives better rendering and the same physics we know. Project AirSim is now community-maintained (IAMAI) after Microsoft stepped back. Decide based on PX4 lockstep support, multi-vehicle support and camera realism, not on what we used before.

---

## 4. Control interface: the biggest PX4 / real-drone gap

**What happened**
- AntBrain outputs `[desired_roll, desired_pitch, desired_yaw_rate, thrust]`, a "PX4 angle-mode-style" command. In sim, though, it feeds **our own** P-only attitude cascade (`att_kp`, `att_rate_kp`), which applies torque directly to a rigid body at 60 Hz.
- Real PX4 runs EKF2, then position, velocity, attitude and rate PID loops at 250 to 1000 Hz, then a mixer, then ESCs and motors with their own dynamics. Normalized thrust in PX4 depends on `MPC_THR_HOVER`, battery voltage and the airframe.
- The ROS 2 `PolicyControllerNode` only ever sent `VehicleCommand`s from a scripted baseline. The PPO adapter (JSON over `std_msgs/String` on `/dn/ppo/action`) was never connected to a trained network.

**Lessons**
- **Let the flight controller fly.** The most transferable boundary for a learned policy is a **PX4 offboard setpoint**: position + yaw, or velocity + yaw rate (`TrajectorySetpoint`), at 10 to 50 Hz. Attitude or rate setpoints only make sense with a high-fidelity vehicle model *and* domain randomization, and they gain little for search.
- That moves AntBrain's job (go to point X while looking in direction Y and not hitting anything) to **PX4 position control plus a local obstacle-avoidance layer**. The avoidance layer can be classical (VFH, ego-planner style, or PX4's collision prevention) or a small learned velocity-setpoint policy trained against PX4-in-the-loop dynamics.
- **Independent heading is a genuine requirement** for search: the camera looks one way while the drone flies another. PX4 supports this through a yaw setpoint plus position/velocity setpoints, with no custom control needed. (`gui_control_demo.py`'s strafe mode had already shown this is a control problem, not a learning problem.)
- Use typed ROS 2 messages (or a small typed IDL), not JSON strings. Put a timestamp on every message and check for staleness.
- Run PX4 with **lockstep** in SITL, so sim speed changes don't silently change controller behaviour.

---

## 5. Low-level RL (AntBrain family)

**What happened (abridged)**
- Physics first: the 47 t mass, then the articulated rotors acting as pendulums, then tiny inertia, then the discrete-loop instability (§2).
- Action-space design: a zero-centred Gaussian head plus a [0, 1] throttle range produced a structural bias below hover. The policy slowly sank (mean throttle 0.489, then 0.366). Fixed by normalizing every action to [-1, 1] with hover at 0. SB3's default `log_std_init = 0` (std 1) was larger than the whole roll/pitch range, so it was changed to -1.
- Reward scale: squared velocity and spin terms, tuned while the drone couldn't move, exploded once it could. The value loss (20k to 44k) used up the `max_grad_norm` budget and starved the policy. Fixed by clipping reward inputs and halving weights.
- Heading collapse ×4 (`bold-eagle`, `nimble-finch`, `eager-osprey`, `clever-otter`). The real cause was a shared trunk where heading gradients overwrote translation. A split architecture (V2) with gradient-isolation tests fixed it. Later we merged it back into one fully connected network, which worked for `waypoint_heading` but still fails the full obstacle course.
- Station keeping (with or without heading) never succeeded (0%), and **got worse the longer it trained**: the earliest checkpoints beat the final ones.
- 60+ hours of compute were burned on runs that couldn't learn. `bold-eagle` used 9 of its 10 compute hours before the problem was diagnosed.

**Lessons**
- **Scripted controller first, RL second.** If a hand-written PD controller can't hover in your env, no policy will. Keep `gui_control_demo.py`-style checks as automated tests.
- Use **per-step traces, not sparse samples**. One bug looked "converged" only because the sparse sampling happened to land on a plausible value.
- Watch `value_loss`, `explained_variance`, entropy and `log_std`, not just episode reward. Add automatic collapse guards (`CollapseGuardCallback` was a good idea, so keep it).
- Normalize actions around the physically neutral point, and scale exploration noise to the real action range.
- Clip or bound every reward term, and re-check the weights whenever the physics changes.
- Curriculum was essential and messy: in practice it went advance, get stuck, retrain the earlier stage, advance again. Keep the curriculum declarative (config) and log which stage each checkpoint came from.
- **Changing semantics breaks checkpoints.** Changing the meaning of an action (rates to angles) while keeping the dimension count silently invalidated old checkpoints. Version the observation and action schemas and refuse to load mismatched checkpoints.
- If any low-level learned policy survives into the new repo, train it **against PX4's controller in the loop** (or a faithful model of it), with randomized mass, inertia, motor constants, latency and sensor noise.

---

## 6. High-level planner (GlobalPlanner, GPlan, WorldModel, PlannerCX)

**What happened**
- Six planner designs in about three months: CNN over a privileged map, ConvGRU belief map, self-supervised topological world model (collapsed in ~20 batches: 16 lidar rays don't carry enough appearance signal for place recognition), deterministic v4 scorer (unit-tested, **never flown live**), GPlan graph-transformer (50+ runs, ≤40% success), GPlanPointer, and PlannerCX (Dreamer-style world model + pointer over candidates).
- PlannerCX's sim-sim was where most of the work actually went. The bugs found there:
  - The candidate set collapsed to one forced choice on 99.9% of steps.
  - 95.9% of steps left the drone unmoved.
  - Only 5 of 2,922 frontier centroids and 1 of 248 bear sightings passed the reachability filter.
  - The trained policy **never left its start room**.
  - **Only 40% of bears were reachable at all**, and even an oracle found only ~35%.
  - The critic diverged to a loss over 70,000. It was bootstrapping imagined returns off itself.
  - The learned reward model never predicted a bear find, so the imagined policy gradient was mostly noise.
- After the fixes: random candidate choice 87%, greedy rule 36%, PlannerCX best 69%. Every seed peaks between iterations 800 and 1,600 and then drifts. Evaluation noise is about ±7 points over 40 episodes.

**Lessons**
- **Run the oracle and random baselines before training anything.** If an oracle can't solve the env and random can't make progress, the problem is the env.
- **The action space carries most of the difficulty.** A pointer over *meaningful, reachable* candidates (frontiers, unresolved detections, doorways) was the right step. The fixed 8×8 grid had no coverage signal at all.
- **Imagination-based training needs a reward model that can predict the sparse event.** Ours couldn't, so anchor on real returns (AWR, real-return critic) and add imagination only once it measurably helps.
- **Start classical and add learning on top.** A frontier planner (FUEL style: frontier clusters, TSP ordering, viewpoint refinement) is the baseline *and* a strong source of candidates. Learn a *scorer* or prior over its candidates (for example, where objects tend to hide) instead of learning the whole planner.
- Use enough evaluation episodes and seeds to resolve differences. ±7 points of noise hides most of the changes we tried to measure.
- The hierarchy itself (slow planner above a fast "go there, look there, don't crash" layer, with a stable interface between them) held up through every redesign. **Keep it**, and let PX4 plus avoidance be the lower layer.

---

## 7. Perception and detection

**What happened**
- In the PX4/ProjectAirSim stack, a YOLOv8n node on the RGB stream worked in the live demo (heuristic detector as a fallback). It was bottlenecked when the sim was sped up.
- In Isaac training, "detection" was a **ground-truth distance and occlusion raycast** (`detect_closest_bear`). Bears had their colliders removed so the depth raycast wouldn't treat them as walls.
- Depth was a **16×12 raycast grid** with a "RealSense-like" FOV of 87° × 58°, range 0.2 to 15 m, and **no noise, no holes, no latency**.
- The interface-stability plan from the Aug proposal (keep the detector swappable from GT to YOLO, inject noise from the start) was never carried out in training.

**Lessons**
- Define one `Detection` interface (class, confidence, bearing/box, timestamp, optional 3D estimate) and make **every** backend (GT, noisy GT, YOLO on rendered frames, YOLO on a real camera) produce it.
- Train the planner on **noisy GT**: missed detections, false positives, range-dependent confidence and latency, calibrated against what YOLO actually does on rendered frames.
- Model the depth sensor like the part we would buy: resolution, noise growing with range, invalid pixels on thin or reflective objects, minimum range.
- Teddy bears as targets: keep the asset set, but randomize pose, scale, texture and partial occlusion. Hidden objects are the whole point.

---

## 8. Training infrastructure and tooling

**What happened**
- SB3 PPO with custom VecEnvs. A 95 KB `eval.py`, an 83 KB `train.py` and a 50 KB `world_state.py` with many responsibilities each.
- Bugs that looked like learning failures: `--seed-from` dropped most hyperparameters, `eval.py` double-stepped physics, the unbounded `completed_episodes` list degraded FPS from ~591 over time, and `--checkpoint latest` found nothing for unfinished runs.
- Good tools we built: the live telemetry GUI (attitude, depth panorama, trends), best-path plots per checkpoint, `run_curriculum.py` with time-boxed stages, collapse guard, and per-cause termination logging.
- The PlannerCX sim-sim trained on the Mac's CPU at 6 to 9 s per iteration. Isaac runs needed the Linux GPU machine. WSL2 was used for the PX4 stack.

**Lessons**
- Store **one config object per run** (Hydra or plain YAML + dataclasses), saved next to the checkpoint. A resume restores *everything* from it.
- Use **experiment tracking** (W&B, MLflow or plain TensorBoard plus a run index). Never delete runs. Archive them, so later reports aren't based on guesses.
- Training and evaluation should share **one step function**. Eval should be a mode, not a second implementation.
- Keep modules small with clear jobs: sim adapter, env (task, reward, termination), policy, trainer, evaluator, visualizer.
- Use CI-runnable smoke tests: physics sanity, schema/shape checks, a 1,000-step training run, and checkpoint save/load round-trip.
- Settle the compute target early: which machine runs Isaac or SITL, and how jobs start there remotely.

---

## 9. Sim-to-real gap inventory

| Aspect | drone-nation-0 assumption | Reality with PX4 / a real drone | What to do in the new repo |
|---|---|---|---|
| Vehicle model | 1 kg rigid body, inertia 0.15 kg·m², fake damping, T/W 2 | Real airframe parameters, motor and prop dynamics, drag, ground effect | Use a real airframe model and randomize ±20% |
| Low-level control | Our own 60 Hz P cascade | PX4 PID at 250 to 1000 Hz, EKF2, mixer | PX4 in the loop, with offboard setpoints |
| State estimate | Ground-truth pose, velocity and attitude | EKF2 estimate (drift, especially indoors without GPS) | Feed estimator output, and plan for VIO or optical flow indoors |
| Indoor positioning | Implicitly perfect | No GPS indoors. Needs VIO, mocap, UWB or optical flow | Decide early; it shapes the whole stack |
| Depth sensing | 16×12 perfect raycast | Noisy stereo depth, holes, min range, latency | Realistic sensor model plus noise |
| Detection | GT distance and occlusion check | YOLO: misses, false positives, latency | One `Detection` interface, noisy GT in training |
| Timing | Every module synchronous, 60 Hz | Async ROS 2 topics, delays, dropped messages | Lockstep SITL plus randomized latency |
| Collisions | Proximity check; crash just ends the episode | A crash is expensive | Hard safety layer (geofence, PX4 collision prevention), conservative margins |
| Battery / time | Not modelled | Flight time limit, voltage sag affects thrust | Model the energy budget in the planner |
| Rooms | Warehouse layout plus random boxes | Unknown real rooms | Procedural rooms, plus a 3D scan of the target room |

---

## 10. What carries over, what to drop, what to change

**Carry over**
- The **hierarchical split**: a slow planner (0.5 to 2 Hz) above a fast "go there, look there, avoid" layer, with a stable goal interface between them.
- The **independent camera heading** requirement and the 3D heading-direction representation.
- The **pointer over real candidates** action space, plus the reachability, staging-point and close-approach logic from `search_detection_utils.py`.
- The **360° decaying obstacle-sector memory**: a cheap, real-sensor-compatible local map. It is also a good input for a learned avoidance layer.
- **Curriculum training** with time-boxed stages, the collapse guard, and per-cause termination logging.
- The **ROS 2 + XRCE-DDS + PX4** wiring and launch experience from January, and the System Monitor and telemetry GUIs as ideas.
- The reward-component menu (§8 of the report) as a starting point, especially the room-entry bonus and coverage reward for the planner.
- The Aug proposal's ideas we never got to: asymmetric actor-critic (privileged critic), noise injection from the start, and a BC warm start from a frontier heuristic.

**Drop**
- RL for attitude or thrust control (AntBrain as a flight controller).
- The hand-tuned Isaac rigid-body vehicle and its 60 Hz P cascade.
- Self-supervised world models and Dreamer-style imagination at the planner level, until a simple baseline is beaten.
- JSON-over-String ROS messages, hard-coded paths, and committed venvs, weights and PDFs.
- The ProjectAirSim example-script dump (~200 files copied from upstream).

**Change**
- Make **PX4 (and later other FCs) the real control boundary**, with an FC-agnostic adapter (MAVLink/MAVSDK or ROS 2 `px4_msgs`), so ArduPilot or Betaflight-class FCs can be swapped in.
- Make a **classical frontier planner the default**. RL has to beat it.
- **Interfaces before models**: write the typed contracts (state estimate, setpoint, depth frame, detection, planner goal) first, and make sim, SITL and real hardware all implement them.
- **Measure everything against the actual goal**: time to find all objects (and time to first find), collisions, and coverage over time, on fixed seed sets, with confidence intervals.

---

## 11. Principles for the new repo (not the structure yet)

1. **Real-first interfaces.** Every observation the policy uses must be obtainable on the real drone. Privileged information is allowed only for critics, oracles and evaluation.
2. **The FC flies.** Learning happens at or above the setpoint level unless there's a measured reason otherwise.
3. **Validate the env before training**: physics sanity script, oracle solvability, random and classical baselines.
4. **Reproducibility**: pinned sim and asset versions, saved run configs, tracked experiments, archived checkpoints with schema versions.
5. **Fidelity ladder**: abstract, then GPU sim, then PX4 SITL with lockstep, then HIL, then a tethered or netted real flight. Promote a policy only after it passes the gate at each rung.
6. **Safety layer independent of learning**: geofence, minimum clearance, failsafe land and RC override, active from the first real flight.
7. **One document per decision.** Lessons and decisions live in `docs/`, short and current, not 500 KB of addenda.

---

## 12. Open questions to settle before building

- **Simulator for the PX4 tier:** Gazebo (official PX4 SITL), Isaac Sim + Pegasus (keeps our assets and Isaac know-how), or Project AirSim (community-maintained now)?
- **Indoor state estimation** on a real drone: optical flow + rangefinder, VIO (for example a stereo camera with an onboard computer), or mocap for a lab setup?
- **Target airframe and compute:** which frame (x500-class, or a smaller indoor-safe frame), which companion computer (Jetson-class or Raspberry Pi), which depth camera?
- **Does any learned low-level layer survive?** For example, a learned local-avoidance policy that outputs velocity setpoints, versus a fully classical avoidance layer.
- **Which other FCs matter?** ArduPilot is easy through MAVLink. Betaflight-class FCs would need a very different interface (rates only, no position control).

---

### Sources (external)
- [Pegasus Simulator](https://pegasussimulator.github.io/PegasusSimulator) (Isaac Sim + PX4/ArduPilot) and [paper](https://arxiv.org/abs/2307.05263v2)
- [Isaac Lab paper](https://arxiv.org/html/2511.04831v1)
- [Project AirSim (IAMAI, community)](https://iamaisim.github.io/ProjectAirSim) and [Microsoft's AirSim announcement](https://microsoft.github.io/AirSim/)
- [PX4 simulation overview](https://docs.px4.io/main/zh/simulation/index)
