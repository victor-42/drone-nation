#!/usr/bin/env bash
# DroneNation demo: Isaac Sim (GUI) + Pegasus + PX4 SITL + XRCE-DDS agent + ROS 2 autonomy + desktop GCS.
#   tools/demo.sh                              # scene seed 3, desktop GCS (tools/gcs.sh), web UI on :8080
#   tools/demo.sh --random --split val         # random held-out scene
#   tools/demo.sh --host 100.80.165.27 --gcs web   # pilot from the browser over Tailscale (no local GCS window)
# Ctrl-C (or "Stop demo" in the UI) stops everything. See docs/DEMO.md.
set -eo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source tools/demo_env.sh
exec "$DN_PY" -m dn_demo.launch "$@"
