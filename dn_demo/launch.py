"""One-command demo launcher: XRCE-DDS agent, Isaac Sim + Pegasus + PX4 SITL (GUI), the ROS 2 nodes
(PX4 bridge, autonomy, simulated depth sensor) and the web GCS - with scene restarts from the UI and a
clean shutdown (Ctrl-C, the UI's "Stop demo" button, or SIGTERM).

    tools/demo.sh [--seed 3 | --random [--split val]] [--port 8080] [--host 127.0.0.1]

Run with the demo python ($DN_PY from tools/demo_env.sh: ROS 2 Humble + px4_msgs sourced).
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from dn_demo.session import choose_scene, demo_dir, gt_ports, read_session, write_session
from dn_demo.supervisor import ProcSpec, Supervisor

REPO = Path(__file__).resolve().parent.parent
ROS_VARS = ("PYTHONPATH", "AMENT_PREFIX_PATH", "ROS_DISTRO", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH",
            "ROS_VERSION", "ROS_PYTHON_VERSION", "VIRTUAL_ENV")


def udp_port_free(port: int, host: str = "0.0.0.0") -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def tcp_port_free(port: int, host: str = "127.0.0.1") -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def find_zenoh_bridge() -> str | None:
    """zenoh-bridge-ros2dds for the desktop GCS link: $DN_ZENOH_BRIDGE, ~/dn_stack/bin, or PATH."""
    import shutil
    for cand in (os.environ.get("DN_ZENOH_BRIDGE"), str(Path.home() / "dn_stack" / "bin" / "zenoh-bridge-ros2dds")):
        if cand and os.access(cand, os.X_OK):
            return cand
    return shutil.which("zenoh-bridge-ros2dds")


def find_gcs_bin() -> str | None:
    """The Rust desktop GCS binary ($DN_GCS_BIN or gcs/target/release/dn-gcs), built by tools/setup_gcs.sh."""
    cand = os.environ.get("DN_GCS_BIN") or str(REPO / "gcs" / "target" / "release" / "dn-gcs")
    return cand if os.access(cand, os.X_OK) else None


def isaac_env() -> dict:
    """Environment for Isaac Sim: no ROS (Isaac's own ROS 2 bridge must not pick up the system Humble)."""
    env = {k: v for k, v in os.environ.items() if k not in ROS_VARS}
    ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and "/opt/ros" not in p and "ros_ws" not in p]
    env["LD_LIBRARY_PATH"] = ":".join(ld)
    env.setdefault("DISPLAY", ":1")
    env.setdefault("XAUTHORITY", f"/run/user/{os.getuid()}/gdm/Xauthority")
    return env


class Launcher:
    def __init__(self, args):
        self.args = args
        self.sup = Supervisor(demo_dir() / "logs")
        self.py = sys.executable
        self.isaac_py = os.environ.get("ISAACSIM_PYTHON", "")
        self.state = "starting"
        self.scene_req: tuple[int, str] | None = None
        self.message = ""
        self.lock = threading.Lock()
        self.shutdown_requested = threading.Event()
        self.server = None
        self.zenoh_bin = None if getattr(args, "no_zenoh", True) else find_zenoh_bridge()
        self.gcs_bin = find_gcs_bin()

    # ------------------------------------------------------------------ specs
    def spec(self, name: str, seed: int | None = None, split: str | None = None) -> ProcSpec:
        env = dict(os.environ)
        inst = int(getattr(self.args, "instance", 0) or 0)
        if name == "xrce":
            return ProcSpec("xrce", ["MicroXRCEAgent", "udp4", "-p", str(8888 + inst)], env=env,
                            stop_signal=signal.SIGTERM, stop_timeout=3)
        if name == "sim" and getattr(self.args, "sim", "isaac") == "sih":
            cmd = [self.py, "-m", "dn_demo.sih_app", "--seed", str(seed), "--instance", str(inst)]
            if split:
                cmd += ["--split", split]
            return ProcSpec("sim", cmd, env=env, cwd=str(REPO), stop_timeout=8)
        if name == "zenoh":
            cmd = [self.zenoh_bin, "-c", str(REPO / "configs" / "zenoh" / "bridge.json5"), "-l", self.args.zenoh_listen]
            return ProcSpec("zenoh", cmd, env=env, stop_signal=signal.SIGTERM, stop_timeout=3)
        if name == "gcs":
            profile = "sih" if getattr(self.args, "sim", "isaac") == "sih" else "sim"
            mavlink = f"{self.args.gcs_url}@{24570 + inst}"
            zenoh = self.args.zenoh_listen if (self.zenoh_bin and not self.args.no_zenoh) else "none"
            simctl = f"http://127.0.0.1:{self.args.port}"
            cmd = [str(REPO / "tools" / "gcs.sh"), "--profile", profile, "--mavlink", mavlink,
                   "--zenoh", zenoh, "--simctl", simctl]
            return ProcSpec("gcs", cmd, env=env, cwd=str(REPO), stop_signal=signal.SIGTERM, stop_timeout=5)
        if name == "sim":
            cmd = [self.isaac_py, "-m", "dn_demo.sim_app", "--seed", str(seed), "--camera", self.args.camera,
                   "--rtf", str(self.args.rtf), "--render-hz", str(self.args.render_hz),
                   "--vehicle", getattr(self.args, "vehicle", "aos7"), "--instance", str(inst)]
            if split:
                cmd += ["--split", split]
            if self.args.headless:
                cmd.append("--headless")
            return ProcSpec("sim", cmd, env=isaac_env(), cwd=str(REPO), stop_timeout=25)
        node = {"bridge": "px4_bridge_node", "autonomy": "autonomy_node", "depth": "sim_depth_node"}[name]
        cmd = [self.py, "-m", f"dn_ros.nodes.{node}"]
        ros_args = []
        if name == "autonomy" and self.args.avoidance != "vfh":
            ros_args += ["-p", f"avoidance:={self.args.avoidance}"]
        if name in ("bridge", "autonomy", "depth") and inst > 0:       # PX4 instance i: /px4_i/fmu/...
            ros_args += ["-p", f"fmu_prefix:=/px4_{inst}/fmu"]
        if name == "bridge" and inst > 0:                      # MAV_SYS_ID of instance i = i + 1
            ros_args += ["-p", f"target_system:={inst + 1}"]
        if ros_args:
            cmd += ["--ros-args", *ros_args]
        return ProcSpec(name, cmd, env=env, cwd=str(REPO), stop_timeout=5)

    # ------------------------------------------------------------------ lifecycle
    def start(self, seed: int, split: str | None):
        xport = 8888 + int(getattr(self.args, "instance", 0) or 0)
        if udp_port_free(xport):
            self.sup.start(self.spec("xrce"))
        else:
            self.message = f"udp {xport} busy: using the XRCE-DDS agent that is already running"
            print(f"[launch] {self.message}", flush=True)
        self._start_zenoh()
        if self.args.gcs == "desktop":
            self.sup.start(self.spec("gcs"))
        self._start_scene(seed, split)

    def _start_zenoh(self):
        """zenoh-bridge-ros2dds = the desktop GCS's ROS link (optional; the demo works without it)."""
        if self.args.no_zenoh:
            return
        if not self.zenoh_bin:
            print("[launch] zenoh-bridge-ros2dds not found ($DN_ZENOH_BRIDGE, ~/dn_stack/bin): desktop GCS ROS "
                  "link disabled (tools/setup_gcs.sh installs it)", flush=True)
            return
        port = int(self.args.zenoh_listen.rsplit(":", 1)[-1])
        if not tcp_port_free(port):
            print(f"[launch] tcp {port} busy: using the Zenoh bridge/router that is already running", flush=True)
            return
        self.sup.start(self.spec("zenoh"))

    def _start_scene(self, seed: int, split: str | None):
        self.state = "sim starting"
        self.scene_req = (seed, split)
        old = read_session()
        if old and old.get("ready"):          # nobody may use the previous scene's origin any more
            write_session({**old, "ready": False, "superseded": True})
        if not self.args.no_sim:
            self.sup.start(self.spec("sim", seed, split))
        for n in ("bridge", "depth", "autonomy"):
            self.sup.start(self.spec(n))
        threading.Thread(target=self._wait_ready, args=(seed,), daemon=True).start()

    def _wait_ready(self, seed: int, timeout: float = 600.0):
        t0 = time.time()
        while time.time() - t0 < timeout and not self.shutdown_requested.is_set():
            info = read_session()
            if info and info.get("seed") == seed and info.get("ready") and info.get("started", 0) >= t0 - 5:
                self.state = "running"
                print(f"[launch] simulator ready (seed {seed}) after {time.time() - t0:.0f} s", flush=True)
                return
            if not self.args.no_sim and not self.sup.running("sim"):
                self.state = "sim crashed"
                print("[launch] simulator exited during start-up, see logs/sim.log", flush=True)
                return
            time.sleep(1.0)

    def request_scene(self, seed: int | None, split: str | None) -> dict:
        with self.lock:
            if self.state in ("restarting", "stopping"):
                return {"ok": False, "error": f"busy ({self.state})"}
            seed, split = choose_scene(seed, split)
            self.state = "restarting"
        threading.Thread(target=self._restart, args=(seed, split), daemon=True).start()
        return {"ok": True, "seed": seed, "split": split}

    def _restart(self, seed: int, split: str):
        print(f"[launch] scene change -> seed {seed} ({split})", flush=True)
        for n in ("autonomy", "depth", "bridge", "sim"):
            self.sup.stop(n)
        self._start_scene(seed, split)

    def restart_node(self, name: str) -> dict:
        """Restart one ROS 2 node (e.g. after editing its code) without touching the simulator."""
        if name == "zenoh" and self.zenoh_bin and not self.args.no_zenoh:
            threading.Thread(target=self.sup.restart, args=(self.spec("zenoh"),), daemon=True).start()
            return {"ok": True}
        if name not in ("bridge", "autonomy", "depth"):
            return {"ok": False, "error": f"cannot restart {name!r} alone (use the scene restart for the sim)"}
        threading.Thread(target=self.sup.restart, args=(self.spec(name),), daemon=True).start()
        return {"ok": True}

    def request_shutdown(self):
        self.shutdown_requested.set()
        if self.server is not None:
            self.server.should_exit = True

    def stop_all(self):
        self.state = "stopping"
        for n in ("gcs", "autonomy", "depth", "bridge", "sim", "zenoh", "xrce"):
            self.sup.stop(n)
        self.state = "stopped"

    def status(self) -> dict:
        return {"state": self.state, "scene_request": self.scene_req, "message": self.message,
                "procs": self.sup.status()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="scene seed (default 3; see --random)")
    ap.add_argument("--split", default=None, help="train | val | test (with --random: draw from this split)")
    ap.add_argument("--random", action="store_true", help="random scene")
    ap.add_argument("--host", default="127.0.0.1", help="web UI bind address (Tailscale IP for the laptop)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--avoidance", default="vfh", help="initial avoidance layer (vfh | straight_shield | none | policy:<ref>)")
    ap.add_argument("--camera", choices=["follow", "top", "free"], default="follow")
    ap.add_argument("--rtf", type=float, default=1.0, help="max real-time factor of the sim (0 = unlimited)")
    ap.add_argument("--render-hz", type=float, default=30.0, help="Isaac viewport frames per simulated second")
    ap.add_argument("--headless", action="store_true", help="no Isaac GUI (web UI only)")
    ap.add_argument("--no-sim", action="store_true", help="do not start Isaac (attach to a running one)")
    ap.add_argument("--no-profile", action="store_true", help="do not write the indoor parameter profile on connect")
    ap.add_argument("--gcs-url", default="udpout:127.0.0.1:18570",
                    help="MAVLink GCS link of PX4 instance 0 (pymavlink URL)")
    ap.add_argument("--gcs", choices=["desktop", "web", "none"], default="desktop",
                    help="pilot MAVLink link: desktop = auto-start the Rust desktop GCS (tools/gcs.sh, "
                         "gcs/target/release/dn-gcs; tools/setup_gcs.sh builds it - falls back to web if "
                         "missing), web = the browser's built-in pilot panel, none = leave PX4's GCS slot "
                         "free for QGroundControl")
    ap.add_argument("--no-gcs", action="store_true", help="shorthand for --gcs none")
    ap.add_argument("--no-zenoh", action="store_true",
                    help="do not start zenoh-bridge-ros2dds (the desktop GCS's ROS link)")
    ap.add_argument("--zenoh-listen", default="tcp/127.0.0.1:7447",
                    help="Zenoh endpoint of the bridge (tcp/0.0.0.0:7447 = reachable from other machines)")
    ap.add_argument("--sim", choices=["isaac", "sih"], default="isaac",
                    help="simulator backend: isaac (Isaac Sim + Pegasus, GPU) | sih (PX4's built-in SIH physics, "
                         "no GPU, no rendering, no scene collisions - for GCS/link work)")
    ap.add_argument("--vehicle", choices=["aos7", "x500", "iris"], default="aos7",
                    help="Pegasus vehicle preset (aos7 = AOS 7 EVO on airframe 22002_dn_aos7, ADR 0009)")
    ap.add_argument("--instance", type=int, default=0,
                    help="PX4 SITL instance i (MAVLink GCS udp 18570+i, XRCE udp 8888+i, topics /px4_i/fmu); "
                         "i > 0 runs next to another demo - also set ROS_DOMAIN_ID and --demo-dir/--port")
    ap.add_argument("--demo-dir", default=None,
                    help="session file + logs directory (default $DN_RUNS_DIR/demo; $DN_DEMO_DIR)")
    args = ap.parse_args(argv)
    if args.demo_dir:
        os.environ["DN_DEMO_DIR"] = str(Path(args.demo_dir).expanduser())
    if args.instance > 0:
        os.environ.setdefault("DN_GT_PORTS", f"{14660 + 10 * args.instance},{14661 + 10 * args.instance}")
        os.environ.setdefault("PX4_UXRCE_DDS_PORT", str(8888 + args.instance))   # PX4 client -> our agent
        if args.gcs_url == "udpout:127.0.0.1:18570":
            args.gcs_url = f"udpout:127.0.0.1:{18570 + args.instance}"
    seed, split = choose_scene(None if args.random else (3 if args.seed is None else args.seed), args.split)

    import uvicorn

    from dn_demo.web.server import DemoContext, GroundTruthReceiver, create_app

    lc = Launcher(args)
    if args.no_gcs:
        args.gcs = "none"
    if args.gcs == "desktop" and lc.gcs_bin is None:
        print("[launch] gcs/target/release/dn-gcs not built (tools/setup_gcs.sh builds it): falling back "
              "to the browser's built-in pilot link (--gcs web to always use it)", flush=True)
        args.gcs = "web"
    gcs = None
    stop = threading.Event()
    if args.gcs == "web":
        from dn_demo.gcs_link import INDOOR_PROFILE, GcsLink
        gcs = GcsLink(args.gcs_url, auto_profile=None if args.no_profile else INDOOR_PROFILE)
        threading.Thread(target=gcs.run, args=(stop,), daemon=True).start()
    autonomy = None
    try:
        from dn_demo.ros_client import AutonomyClient
        autonomy = AutonomyClient()
    except ImportError as err:
        print(f"[launch] autonomy console disabled (no ROS 2 python: {err})", flush=True)
    ctx = DemoContext(gcs=gcs, autonomy=autonomy, launcher=lc, gt=GroundTruthReceiver(port=gt_ports()[1]))
    lc.start(seed, split)
    server = uvicorn.Server(uvicorn.Config(create_app(ctx), host=args.host, port=args.port, log_level="warning"))
    lc.server = server

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    pilot = {"desktop": "desktop GCS (tools/gcs.sh)", "web": "web GCS", "none": "no pilot link (QGroundControl)"}[args.gcs]
    print(f"[launch] scene seed {seed} ({split}); pilot link: {pilot}; web UI on http://{args.host}:{args.port}  "
          f"(Ctrl-C to stop)", flush=True)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        print("[launch] shutting down ...", flush=True)
        stop.set()
        lc.stop_all()
        if autonomy is not None:
            autonomy.close()
        print("[launch] all processes stopped", flush=True)


if __name__ == "__main__":
    main()
