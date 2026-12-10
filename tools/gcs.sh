#!/usr/bin/env bash
# Start the DroneNation desktop GCS (Rust/egui).
# tools/demo.sh starts this automatically (--gcs desktop, the default) with the right profile/endpoints
# for the scene it just launched; run this script directly only to reconnect, use another profile, or
# replay a recording:
#   tools/gcs.sh                      # profile "sim": PX4 SITL instance 0 + demo zenoh bridge + sim control
#   tools/gcs.sh --profile sih        # GPU-free sim (tools/demo.sh --sim sih --instance 2 ..., docs/GCS.md)
#   tools/gcs.sh --profile real       # the real drone (endpoints in ~/.config/dn-gcs/gcs.toml)
#   tools/gcs.sh --replay ~/dn_runs/gcs/recordings/<session>
# PX4 talks to one GCS at a time, so running this next to the demo's own copy fails to bind the fixed
# local port - stop that one first, or start the demo with --gcs none (QGroundControl) or --gcs web.
# OpenGL: if the GPU driver cannot create a context (e.g. after a driver update without reboot:
# "Driver/library version mismatch"), the GCS is restarted once with Mesa software rendering.
# Force it with DN_GCS_GL=software, disable the fallback with DN_GCS_GL=native. See docs/GCS.md.
set -o pipefail
cd "$(dirname "$0")/.."
BIN="gcs/target/release/dn-gcs"
[ -x "$BIN" ] || { echo "not built yet: tools/setup_gcs.sh"; exit 1; }
export DISPLAY="${DISPLAY:-:1}"
software_gl() {
  export __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1
  if [ -f /usr/share/glvnd/egl_vendor.d/50_mesa.json ]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  fi
}
case "${DN_GCS_GL:-auto}" in
  software) software_gl; exec "$BIN" "$@" ;;
  native) exec "$BIN" "$@" ;;
esac
t0=$(date +%s)
"$BIN" "$@"
rc=$?
if [ "$rc" -ne 0 ] && [ $(( $(date +%s) - t0 )) -lt 10 ]; then
  echo "[gcs.sh] GCS exited with $rc right after start - retrying with Mesa software OpenGL" >&2
  software_gl
  exec "$BIN" "$@"
fi
exit "$rc"
