#!/usr/bin/env bash
# Environment for the demo's ROS 2 side (sourced by tools/demo.sh; also handy in a terminal):
#   source tools/demo_env.sh   ->  ROS 2 Humble + px4_msgs (release/1.14) + the demo venv python as $DN_PY
# Paths can be overridden before sourcing.
DN_STACK_ENV="${DN_STACK_ENV:-$HOME/dn_stack/env.sh}"
DN_ROS_WS="${DN_ROS_WS:-$HOME/dn_work/ros_ws}"
DN_VENV="${DN_VENV:-$HOME/dn_work/demo_venv}"
# shellcheck disable=SC1090
[ -f "$DN_STACK_ENV" ] && source "$DN_STACK_ENV"
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
[ -f "$DN_ROS_WS/install/setup.bash" ] && source "$DN_ROS_WS/install/setup.bash"
export DN_PY="$DN_VENV/bin/python"
export DN_TORCH_PYTHON="${DN_TORCH_PYTHON:-$ISAACSIM_PYTHON}"
export PYTHONUNBUFFERED=1
