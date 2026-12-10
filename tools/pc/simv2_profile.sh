#!/usr/bin/env bash
# sim-v2: throughput profile at 4096 envs on the PC GPU (median of 3 runs per config).
#   bash tools/pc/simv2_profile.sh <tag> [extra overrides...]
# Writes $DN_RUNS_DIR/sim_v2/profile/<tag>_<model>_r<k>.json
set -u
cd "$(dirname "$0")/../.."
source ~/dn_stack/env.sh
unset PYTHONPATH AMENT_PREFIX_PATH ROS_DISTRO
export OMP_NUM_THREADS=4
tag=$1; shift
out=$DN_RUNS_DIR/sim_v2/profile
mkdir -p "$out"
for model in px4_like reduced; do
  for k in 1 2 3; do
    $ISAACSIM_PYTHON -m tools.profile_local_nav --device cuda --num_envs 4096 --steps 100 \
      --out "$out/${tag}_${model}_r${k}.json" vehicle_model=$model "$@" > "$out/${tag}_${model}_r${k}.log" 2>&1
    grep -h '"env_steps_per_s"' "$out/${tag}_${model}_r${k}.json" || tail -3 "$out/${tag}_${model}_r${k}.log"
  done
done
echo PROFILE_DONE "$tag"
