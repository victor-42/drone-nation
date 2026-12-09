#!/usr/bin/env bash
# Pinned Tier 1 / Tier 2 stack on an Ubuntu 22.04 GPU workstation, user space only (no sudo).
#
#   Isaac Sim 5.1.0 (standalone)  +  Isaac Lab v2.3.2 (installed into Isaac Sim's python)
#   PX4-Autopilot v1.14.3 (SITL, "none" sim target)  +  Pegasus Simulator v5.1.0
#
# These are the versions Pegasus is tested with (PLAN §3.7) and the Isaac Lab release for Isaac Sim 5.1.
# Idempotent: every step is skipped when its result already exists. Log each step, fail loudly.
#
#   DN_STACK=~/dn_stack bash tools/setup_workstation.sh [step ...]
#   steps: isaacsim isaaclab px4 pegasus drone_nation check   (default: all, in this order)
set -euo pipefail

DN_STACK="${DN_STACK:-$HOME/dn_stack}"
ISAACSIM_VERSION="5.1.0"
ISAACLAB_TAG="v2.3.2"
PX4_TAG="v1.14.3"
PEGASUS_TAG="v5.1.0"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ISAACSIM_PATH="$DN_STACK/isaacsim"
ISAACSIM_PYTHON="$ISAACSIM_PATH/python.sh"
export ISAACSIM_PATH ISAACSIM_PYTHON   # Pegasus setup.py reads ISAACSIM_PATH
mkdir -p "$DN_STACK"
log() { printf '\n[%(%H:%M:%S)T] === %s\n' -1 "$*"; }

# Isaac's python must not see ROS 2 (different python ABI) - same cleanup as Pegasus' isaac_run
clean_ros_env() {
  unset ROS_VERSION ROS_PYTHON_VERSION ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH CMAKE_PREFIX_PATH
  LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/ros' | paste -sd':' - || true)
  export LD_LIBRARY_PATH
}

step_isaacsim() {
  if [ -x "$ISAACSIM_PYTHON" ] && grep -q "^$ISAACSIM_VERSION" "$ISAACSIM_PATH/VERSION" 2>/dev/null; then
    log "Isaac Sim $ISAACSIM_VERSION already at $ISAACSIM_PATH"; return; fi
  log "Isaac Sim $ISAACSIM_VERSION -> $ISAACSIM_PATH"
  local zip="$DN_STACK/isaac-sim-standalone-$ISAACSIM_VERSION-linux-x86_64.zip"
  wget -q --show-progress --progress=dot:giga -c -O "$zip" \
    "https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-$ISAACSIM_VERSION-linux-x86_64.zip"
  mkdir -p "$ISAACSIM_PATH"
  unzip -q -o "$zip" -d "$ISAACSIM_PATH"
  (cd "$ISAACSIM_PATH" && ./post_install.sh)
  rm -f "$zip"
}

step_isaaclab() {
  log "Isaac Lab $ISAACLAB_TAG"
  if [ ! -d "$DN_STACK/IsaacLab/.git" ]; then
    git clone --depth 1 --branch "$ISAACLAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$DN_STACK/IsaacLab"
  fi
  ln -sfn "$ISAACSIM_PATH" "$DN_STACK/IsaacLab/_isaac_sim"
  clean_ros_env
  # flatdict 4.0.1 is an sdist that needs pkg_resources (removed in setuptools>=81): prebuild it
  "$ISAACSIM_PYTHON" -m pip install -q "setuptools<81"
  "$ISAACSIM_PYTHON" -m pip install -q --no-build-isolation flatdict==4.0.1
  # --install none: core Isaac Lab packages only (no RL-library extras we do not use; we bring our own PPO)
  (cd "$DN_STACK/IsaacLab" && ./isaaclab.sh --install none)
  "$ISAACSIM_PYTHON" -c "import isaaclab" 
}

step_px4() {
  log "PX4-Autopilot $PX4_TAG (SITL)"
  if [ ! -d "$DN_STACK/PX4-Autopilot/.git" ]; then
    git clone --branch "$PX4_TAG" https://github.com/PX4/PX4-Autopilot.git "$DN_STACK/PX4-Autopilot"
  fi
  cd "$DN_STACK/PX4-Autopilot"
  git submodule update --init --recursive --jobs 8
  # PX4's build python deps, user site (system python 3.10, not Isaac's)
  python3 -m pip install --user -q -r Tools/setup/requirements.txt
  if [ -x build/px4_sitl_default/bin/px4 ]; then
    log "PX4 SITL already built"
  else
  # DONT_RUN=1: build only ("make px4_sitl_default none" would also start PX4 and wait for a simulator)
  DONT_RUN=1 make px4_sitl_default none -j"$(nproc)" >"$DN_STACK/px4_build.log" 2>&1 \
    || { tail -40 "$DN_STACK/px4_build.log"; exit 1; }
  fi
  test -x build/px4_sitl_default/bin/px4
  # our airframes (no rebuild needed: SITL reads ROMFS/px4fmu_common at runtime)
  cp "$REPO_DIR"/configs/px4/airframes/* ROMFS/px4fmu_common/init.d-posix/airframes/
  cd "$REPO_DIR"
}

step_pegasus() {
  log "Pegasus Simulator $PEGASUS_TAG"
  if [ ! -d "$DN_STACK/PegasusSimulator/.git" ]; then
    git clone --depth 1 --branch "$PEGASUS_TAG" https://github.com/PegasusSimulator/PegasusSimulator.git "$DN_STACK/PegasusSimulator"
  fi
  clean_ros_env
  "$ISAACSIM_PYTHON" -m pip install -q -e "$DN_STACK/PegasusSimulator/extensions/pegasus.simulator"
  # point Pegasus at our PX4 checkout (no machine-specific path in the repo: it is written here, on the machine)
  local cfg="$DN_STACK/PegasusSimulator/extensions/pegasus.simulator/config/configs.yaml"
  if [ -f "$cfg" ]; then
    sed -i "s|^px4_dir:.*|px4_dir: $DN_STACK/PX4-Autopilot|" "$cfg"
  fi
}

step_drone_nation() {
  log "drone-nation into Isaac Sim's python (editable)"
  clean_ros_env
  "$ISAACSIM_PYTHON" -m pip install -q -e "$REPO_DIR" pytest
}

step_check() {
  log "versions"
  clean_ros_env
  cat "$ISAACSIM_PATH/VERSION"; echo
  (cd "$DN_STACK/IsaacLab" && git describe --tags)
  (cd "$DN_STACK/PX4-Autopilot" && git describe --tags)
  (cd "$DN_STACK/PegasusSimulator" && git describe --tags)
  "$ISAACSIM_PYTHON" -c "import importlib.util as u, torch, isaaclab, dn_core; assert u.find_spec('pegasus.simulator'), 'pegasus missing'; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  cat > "$DN_STACK/env.sh" <<EOF
# source this before working with the stack:  source $DN_STACK/env.sh
export DN_STACK="$DN_STACK"
export ISAACSIM_PATH="$ISAACSIM_PATH"
export ISAACSIM_PYTHON="$ISAACSIM_PYTHON"
export ISAACLAB_PATH="$DN_STACK/IsaacLab"
export PX4_ROOT="$DN_STACK/PX4-Autopilot"
export DN_RUNS_DIR="\${DN_RUNS_DIR:-$HOME/dn_runs}"   # shared by all clones/branches (training + demo)
EOF
  log "OK - wrote $DN_STACK/env.sh"
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(isaacsim isaaclab px4 pegasus drone_nation check)
for s in "${steps[@]}"; do "step_$s"; done
