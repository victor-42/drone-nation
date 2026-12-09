# DroneNation v1

Find all objects of a given type (teddy bears first) in an unknown, cluttered indoor space in the
least time, without collisions — with **PX4 as the flight controller**. See
[`docs/PLAN.md`](docs/PLAN.md) for the plan and [`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md)
for why it looks like this.

> **Status: first draft (phase 0 + CPU stand-ins for phases 1–5).** Everything below runs and is
> tested on a plain CPU machine **without Isaac Sim, Isaac Lab, ROS 2 or PX4**. Nothing has flown,
> and nothing has been run inside Isaac yet. See [`docs/STATUS.md`](docs/STATUS.md) for what is
> verified, what is a scaffold, and the current baseline numbers.

## Layout

```
dn_core/        sim-agnostic core (numpy/scipy only) – runs on the drone, too
  interfaces.py   typed, timestamped messages: StateEstimate, VelocitySetpoint, Detection, Goal, RangeMap ...
  schemas.py      versioned obs/action schemas (checkpoints refuse mismatches)
  mapping/        slab occupancy map, RGB coverage map, object belief map, WorldModel
  perception/     360° ego-motion-compensated range memory (policy input)
  planning/       distance fields / paths, candidates (frontier, NBV, verify), classical / random /
                  oracle planners, TSP, CBF velocity shield, classical local planners (VFH+)
dn_sim/         Tier 0/1 simulation
  scenes/         procedural rooms + furniture + bears (2.5D), solvability check, JSON/USD export
  sensors/        depth camera with stereo noise model, noisy-GT detector
  vehicle/        X500 airframe, PX4-like velocity→attitude→rate cascade (torch, batched), sysID
  tasks/          abstract search env (planner level), local-nav env (torch, CPU stand-in for Isaac Lab)
  isaac/          Isaac Lab task scaffold (not run yet)
dn_learning/    actor-critic + attention scorer, recurrent asymmetric PPO, BC/DAgger, checkpoints,
                run logging, collapse guard, ONNX export, eval scripts
dn_ros/         PX4 frame conversions, offboard mission executive (failsafes), ROS 2 bridge node (draft)
tools/          physics sanity suite, baseline evaluation with confidence intervals
configs/        YAML configs (train/)
tests/          pytest suite (CPU only, ~2 min on 4 cores)
docker/         pinned images (CPU CI image; Isaac/Pegasus/PX4 image draft)
```

## Quick start (CPU)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch first
uv pip install --python .venv/bin/python -e ".[learning,dev,export]"

.venv/bin/python -m pytest                                   # full suite
.venv/bin/python -m tools.physics_sanity                     # lesson #2: physics before training
.venv/bin/python -m tools.run_baselines --planners oracle classical random --episodes 20 --split val
.venv/bin/python -m dn_learning.train_local_nav --config configs/train/local_nav_dry.yaml --name dry
.venv/bin/python -m dn_learning.eval_local_nav --baseline vfh --split val --episodes 100
.venv/bin/python -m dn_learning.train_scorer train_episodes=40 val_episodes=12
```

Runs go to `runs/<task>/<date>_<name>_<cfghash>/` (config, git state, metrics, checkpoints) and are
indexed in `runs/index.jsonl`. `runs/` is git-ignored; nothing is ever deleted automatically.

## Ground rules (from the lessons)

- The flight controller flies. Learning happens at or above the velocity-setpoint level.
- Every policy input must be obtainable on the real drone; privileged data only for critics, oracles, eval.
- Validate the env before training: physics sanity, oracle solvability, random + classical baselines.
- One config object per run, saved next to the checkpoints; schema-versioned checkpoints.
- Training and evaluation share one step function.
- No machine-specific paths (`DN_RUNS_DIR`, `DN_ASSET_ROOT`, ...), no weights/venvs/logs in git.
