#!/usr/bin/env bash
# Start the DroneNation desktop GCS (Rust/egui).
#   tools/gcs.sh                      # profile "sim": PX4 SITL instance 0 + demo zenoh bridge + sim control
#   tools/gcs.sh --profile real       # the real drone (endpoints in ~/.config/dn-gcs/gcs.toml)
#   tools/gcs.sh --replay ~/dn_runs/gcs/recordings/<session>
# For the sim, start the demo WITHOUT its built-in web MAVLink link (PX4 talks to one GCS only):
#   tools/demo.sh --no-gcs
# See docs/GCS.md.
set -eo pipefail
cd "$(dirname "$0")/.."
BIN="gcs/target/release/dn-gcs"
[ -x "$BIN" ] || { echo "not built yet: tools/setup_gcs.sh"; exit 1; }
export DISPLAY="${DISPLAY:-:1}"
exec "$BIN" "$@"
