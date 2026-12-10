"""Demo session state shared between the processes (simulator, sim sensor node, web app) via small
files under $DN_RUNS_DIR/demo/session/ (no extra IPC framework):

    current.json   written by the simulator once the vehicle rests on the ground:
                   {"session": id, "seed", "split", "vehicle", "spawn": [x, y, z] (scene frame, = PX4 local
                    origin), "start_yaw", "pid", "started", "ready"}
Ground truth streams over UDP (JSON) from the simulator to GT_PORTS on localhost.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path


def gt_ports() -> tuple[int, int]:
    """(sim -> sim sensor node, sim -> web app); $DN_GT_PORTS="a,b" for a second demo instance."""
    env = os.environ.get("DN_GT_PORTS", "")
    if env:
        a, b = (int(v) for v in env.split(",")[:2])
        return a, b
    return 14660, 14661


GT_PORTS = gt_ports()               # evaluated at import: child processes inherit the launcher's env
SIM_CMD_PORT = 14662                # web app -> sim (viewport camera mode)


def demo_dir() -> Path:
    """$DN_DEMO_DIR, else $DN_RUNS_DIR/demo (session file + process logs)."""
    if os.environ.get("DN_DEMO_DIR"):
        d = Path(os.environ["DN_DEMO_DIR"]).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        return d
    from dn_learning.registry import runs_root
    d = runs_root() / "demo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def session_file() -> Path:
    p = demo_dir() / "session"
    p.mkdir(parents=True, exist_ok=True)
    return p / "current.json"


def write_session(info: dict, path: Path | None = None):
    path = path or session_file()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=1, default=float))
    os.replace(tmp, path)


def read_session(path: Path | None = None) -> dict | None:
    path = path or session_file()
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def choose_scene(seed: int | None = None, split: str | None = None, rng: random.Random | None = None) -> tuple[int, str]:
    """Resolve a scene request: explicit seed (split = its natural split unless forced), or a random seed
    from `split` (any split if None)."""
    from dn_sim.scenes.indoor import split_of_seed
    if seed is not None:
        return int(seed), split or split_of_seed(int(seed))
    rng = rng or random.Random(time.time_ns())
    while True:
        s = rng.randrange(0, 100000)
        if split in (None, "", "any") or split_of_seed(s) == split:
            return s, split_of_seed(s)


def gt_packet(t: float, position, quat_wxyz, velocity, session: str) -> bytes:
    return json.dumps({"t": round(float(t), 4), "p": [round(float(v), 4) for v in position],
                       "q": [round(float(v), 5) for v in quat_wxyz],
                       "v": [round(float(v), 4) for v in velocity], "s": session}).encode()
