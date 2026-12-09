#!/usr/bin/env bash
# Set up the demo's ROS 2 side on the workstation (user space, idempotent):
#   * ~/dn_work/ros_ws: colcon workspace with PX4/px4_msgs release/1.14 (matches PX4 v1.14.3)
#   * ~/dn_work/demo_venv: python3.10 venv (--system-site-packages for rclpy) with numpy<2 (ROS Humble's
#     message C extensions are built against numpy 1.x), scipy, onnxruntime, pymavlink, fastapi, uvicorn
# Needs: ROS 2 Humble in /opt/ros/humble, colcon, python3-venv, git, MicroXRCEAgent on PATH.
set -euo pipefail
WS="${DN_ROS_WS:-$HOME/dn_work/ros_ws}"
VENV="${DN_VENV:-$HOME/dn_work/demo_venv}"
mkdir -p "$WS/src"
if [ ! -d "$WS/src/px4_msgs" ]; then
  git clone -q -b release/1.14 https://github.com/PX4/px4_msgs.git "$WS/src/px4_msgs"
fi
if [ ! -f "$WS/install/px4_msgs/share/px4_msgs/package.xml" ]; then
  (set +u; source /opt/ros/humble/setup.bash; cd "$WS" && colcon build --packages-select px4_msgs)
fi
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" -m pip install -q "numpy<2" "scipy>=1.10,<1.14" "onnxruntime<1.20" pymavlink fastapi \
  "uvicorn[standard]" pyyaml
command -v MicroXRCEAgent >/dev/null || echo "WARNING: MicroXRCEAgent not on PATH"
(set +u; source /opt/ros/humble/setup.bash; source "$WS/install/setup.bash";
 "$VENV/bin/python" -c "import rclpy, numpy, fastapi, pymavlink, onnxruntime; from px4_msgs.msg import VehicleStatus; print('demo env ok, numpy', numpy.__version__)")
