#!/bin/bash
# Launch a search-v2 training run on the GPU workstation (detach with screen; ADR 0012).
#   screen -dmS sv2_main bash tools/run_search_v2_train.sh v2_main 8 bc.episodes=400
# usage: run_search_v2_train.sh <name> <workers> [overrides...]   log: $DN_RUNS_DIR/search_v2/logs/<name>.log
source ~/dn_stack/env.sh >/dev/null 2>&1
unset PYTHONPATH AMENT_PREFIX_PATH ROS_DISTRO
export DN_RUNS_DIR=${DN_RUNS_DIR:-~/dn_runs} OMP_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
name=$1; w=$2; shift 2
mkdir -p "$DN_RUNS_DIR/search_v2/logs"
log="$DN_RUNS_DIR/search_v2/logs/$name.log"
"$ISAACSIM_PYTHON" -m dn_learning.train_search --name "$name" --workers "$w" --device "${DEVICE:-cuda}" "$@" > "$log" 2>&1
echo "EXIT $?" >> "$log"
