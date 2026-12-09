# Setup

## CPU development machine (everything except Isaac / ROS / PX4)

```bash
# uv manages the Python version (Isaac Lab uses 3.11, so we match it)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[learning,dev,export]"
.venv/bin/python -m pytest
```

Environment variables (no machine-specific paths in code):

| Variable        | Meaning                                              | Default            |
|-----------------|------------------------------------------------------|--------------------|
| `DN_RUNS_DIR`   | where runs, checkpoints and `index.jsonl` go         | `<repo>/runs`      |
| `DN_ASSET_ROOT` | furniture / teddy-bear meshes for Isaac scenes (reserved, not read yet) | unset (cuboids) |
| `PX4_ROOT`      | PX4-Autopilot checkout for SITL (reserved, not read yet) | unset |

CPU Docker image: `docker build -f docker/Dockerfile.cpu -t dn-cpu .` (context = repo root).

## GPU machine (Tier 1 / Tier 2) — not set up yet

`docker/Dockerfile.isaac` is a draft of the single pinned image (Isaac Sim 5.1 + Isaac Lab +
Pegasus + PX4 v1.14.3 + Micro XRCE-DDS agent). It has **not been built**. Before relying on it:
confirm the Isaac Lab release that matches Isaac Sim 5.1, pin the Pegasus commit, build, then run
`python -m tools.physics_sanity` and the phase-0 throughput check inside the container.

## ROS 2 side (Tier 2 / 3) — draft

`dn_ros/nodes/px4_bridge_node.py` needs `rclpy` and `px4_msgs` (PX4 v1.14 message set) and the
XRCE-DDS agent (`MicroXRCEAgent udp4 -p 8888`). The node never arms on its own: publish
`std_msgs/Bool true` on `/dn/start`. All safety logic is in `dn_ros/executive.py` and unit-tested.
