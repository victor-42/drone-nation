#!/usr/bin/env bash
# Stop a demo started with tools/demo.sh (any terminal / screen): asks the launcher to shut down via the
# web API, falls back to SIGINT/SIGTERM of the launcher process, and waits until all its children are gone.
#   tools/demo_stop.sh [port]
PORT="${1:-8080}"
pids() { ps -eo pid,args | awk '/[d]n_demo\.launch/ {print $1}'; }
[ -z "$(pids)" ] && { echo "demo not running"; exit 0; }
curl -s -m 5 -X POST "http://127.0.0.1:${PORT}/api/shutdown" >/dev/null || kill -INT $(pids) 2>/dev/null
for _ in $(seq 1 90); do
  [ -z "$(pids)" ] && { echo "demo stopped"; exit 0; }
  sleep 1
done
echo "launcher still running after 90 s, sending SIGTERM"; kill -TERM $(pids) 2>/dev/null; sleep 10
[ -z "$(pids)" ] && echo "demo stopped" || { echo "could not stop: $(pids)"; exit 1; }
