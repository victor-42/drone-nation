#!/usr/bin/env bash
# sim-v2 avoidance evaluation on the PC (ADR 0014).
#   bash tools/pc/simv2_eval.sh baselines            # phase-3 policy refusal check + VFH / straight+shield on v2
#   bash tools/pc/simv2_eval.sh policy <run>:best    # a v2-trained policy (+ shield) vs the baselines, same plans
set -u
cd "$(dirname "$0")/../.."
source ~/dn_stack/env.sh
unset PYTHONPATH AMENT_PREFIX_PATH ROS_DISTRO
export OMP_NUM_THREADS=4
out=$DN_RUNS_DIR/sim_v2/eval
mkdir -p "$out"
mode=$1; shift
if [ "$mode" = baselines ]; then
  echo "== phase-3 X500/camera policy on the v2 env (expected: refused by the schema)"
  $ISAACSIM_PYTHON -m dn_learning.eval_local_nav --config configs/eval/local_nav_v2.yaml \
    --policy ~/dn_runs/local_nav/20261209-190747_p3_main_r2_307a0306af2b/ckpt/best.pt --episodes 8 \
    --conditions static_face --out "$out/p3_main_refusal.json" 2>&1 | grep -E "SchemaMismatch|schema|Error" | tail -3
  echo "== AOS 7 smoke policy (schema v2) on the v2 env (expected: refused)"
  $ISAACSIM_PYTHON -m dn_learning.eval_local_nav --config configs/eval/local_nav_v2.yaml \
    --policy 20261210-114933_hwv_aos7_smoke_dc08beeb8860:best --episodes 8 \
    --conditions static_face --out "$out/aos7_smoke_refusal.json" 2>&1 | grep -E "SchemaMismatch|schema|Error" | tail -3
  echo "== baselines on v2 (test split, 256 planned episodes per condition)"
  $ISAACSIM_PYTHON -m dn_learning.eval_local_nav --config configs/eval/local_nav_v2.yaml \
    --baselines vfh straight_shield --device cuda --out "$out/baselines_v2_test.json" "$@"
else
  pol=$1; shift
  $ISAACSIM_PYTHON -m dn_learning.eval_local_nav --config configs/eval/local_nav_v2.yaml --policy "$pol" --shielded \
    --baselines vfh straight_shield --device cuda --out "$out/policy_v2_test_$(date +%Y%m%d-%H%M%S).json" "$@"
fi
echo EVAL_DONE "$mode"
