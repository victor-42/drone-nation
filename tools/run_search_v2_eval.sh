#!/bin/bash
# Run tools.run_baselines on the GPU workstation, detached (ADR 0012).
#   screen -dmS sv2_eval bash tools/run_search_v2_eval.sh test_flat_base --stage flat --split test --episodes 200 ...
# usage: run_search_v2_eval.sh <name> [run_baselines args...]
#   report: $DN_RUNS_DIR/search_v2/eval/<name>.json, log: $DN_RUNS_DIR/search_v2/logs/eval_<name>.log
source ~/dn_stack/env.sh >/dev/null 2>&1
unset PYTHONPATH AMENT_PREFIX_PATH ROS_DISTRO
export DN_RUNS_DIR=${DN_RUNS_DIR:-~/dn_runs} OMP_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
name=$1; shift
mkdir -p "$DN_RUNS_DIR/search_v2/logs" "$DN_RUNS_DIR/search_v2/eval"
log="$DN_RUNS_DIR/search_v2/logs/eval_$name.log"
"$ISAACSIM_PYTHON" -m tools.run_baselines --out "$DN_RUNS_DIR/search_v2/eval/$name.json" "$@" > "$log" 2>&1
echo "EXIT $?" >> "$log"
