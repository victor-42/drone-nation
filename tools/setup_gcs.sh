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
    # The gnu build needs glibc >= 2.38 (Ubuntu 22.04 has 2.35). The musl build is dynamically linked
    # against /lib/ld-musl-x86_64.so.1, which Ubuntu lacks: fetch Alpine's musl + libgcc into user space
    # and install a wrapper that runs the binary through that loader (no sudo).
    url="https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds/releases/download/$ZV/zenoh-plugin-ros2dds-$ZV-x86_64-unknown-linux-musl-standalone.zip"
    echo "downloading $url"
    curl -fsSL -o "$tmp/bridge.zip" "$url"
    python3 -m zipfile -e "$tmp/bridge.zip" "$tmp/x"
    install -m 755 "$tmp/x/zenoh-bridge-ros2dds" "$BIN/zenoh-bridge-ros2dds.musl"
    MUSL="${DN_MUSL_DIR:-$HOME/dn_stack/musl}"
    if [ ! -x "$MUSL/lib/ld-musl-x86_64.so.1" ] || [ ! -f "$MUSL/usr/lib/libgcc_s.so.1" ]; then
      AL="https://dl-cdn.alpinelinux.org/alpine/v3.20/main/x86_64"
      mkdir -p "$MUSL/pkgs"
      for f in $(curl -fsSL "$AL/" | grep -oE 'href="(musl|libgcc)-[0-9][^"]*\.apk"' | cut -d'"' -f2); do
        curl -fsSL -o "$MUSL/pkgs/$f" "$AL/$f"
        tar -xzf "$MUSL/pkgs/$f" -C "$MUSL" 2>/dev/null || true
      done
    fi
    cat > "$BIN/zenoh-bridge-ros2dds" <<EOF
#!/bin/sh
exec "$MUSL/lib/ld-musl-x86_64.so.1" --library-path "$MUSL/lib:$MUSL/usr/lib" "$BIN/zenoh-bridge-ros2dds.musl" "\$@"
EOF
    chmod 755 "$BIN/zenoh-bridge-ros2dds"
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
