#!/usr/bin/env bash
# Desktop GCS setup on the workstation / a laptop (user space, idempotent, no sudo):
#   1. zenoh-bridge-ros2dds release binary -> ~/dn_stack/bin (the drone/sim side of the ROS link)
#   2. cargo build --release of gcs/ (needs a Rust toolchain, see docs/GCS.md "Install")
#   tools/setup_gcs.sh [--no-bridge] [--no-build]
set -eo pipefail
cd "$(dirname "$0")/.."
ZV="${DN_ZENOH_VERSION:-1.10.2}"
BIN="${DN_STACK_BIN:-$HOME/dn_stack/bin}"
want_bridge=1; want_build=1
for a in "$@"; do
  case "$a" in
    --no-bridge) want_bridge=0 ;;
    --no-build) want_build=0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

if [ "$want_bridge" = 1 ]; then
  mkdir -p "$BIN"
  if [ -x "$BIN/zenoh-bridge-ros2dds" ] && "$BIN/zenoh-bridge-ros2dds" --version 2>/dev/null | grep -q "$ZV"; then
    echo "zenoh-bridge-ros2dds $ZV already in $BIN"
  else
    tmp="$(mktemp -d)"
    # musl build: the gnu build needs glibc >= 2.38, Ubuntu 22.04 has 2.35
    url="https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds/releases/download/$ZV/zenoh-plugin-ros2dds-$ZV-${DN_ZENOH_TARGET:-x86_64-unknown-linux-musl}-standalone.zip"
    echo "downloading $url"
    curl -fsSL -o "$tmp/bridge.zip" "$url"
    python3 -m zipfile -e "$tmp/bridge.zip" "$tmp/x"
    install -m 755 "$tmp/x/zenoh-bridge-ros2dds" "$BIN/zenoh-bridge-ros2dds"
    rm -rf "$tmp"
    echo "installed $BIN/zenoh-bridge-ros2dds ($("$BIN/zenoh-bridge-ros2dds" --version 2>&1 | head -1))"
  fi
fi

if [ "$want_build" = 1 ]; then
  # Rust from Ubuntu's rustc-1.91 packages extracted in user space (docs/GCS.md), or rustup
  # shellcheck disable=SC1091
  [ -f "$HOME/.local/rust-1.91/env.sh" ] && source "$HOME/.local/rust-1.91/env.sh"
  # shellcheck disable=SC1091
  [ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
  command -v cargo >/dev/null || { echo "no cargo found - install Rust first (docs/GCS.md)"; exit 1; }
  (cd gcs && cargo build --release)
  echo "built: $(pwd)/gcs/target/release/dn-gcs and dn-gcs-cli"
fi
