"""Web GCS + demo control server (FastAPI). Two strictly separated sides:

  * Pilot / GCS (MAVLink, dn_demo.gcs_link): arm, modes, take-off, land, sticks - talks to PX4 directly
    over its GCS link (udp 14550), independent of ROS and of every autonomy process.
  * Autonomy console (ROS 2, dn_demo.ros_client): selects avoidance layers / behaviours / goals of the
    autonomy node and engages the bridge; optional (disabled without rclpy).
plus the simulator controls (scene manager, viewport camera, process status/logs) and the training
progress view (dn_demo.progress over the run registry).
"""
from __future__ import annotations

import asyncio
import json
import math
import socket
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from dn_demo import progress
from dn_demo.session import GT_PORTS, SIM_CMD_PORT, read_session

STATIC = Path(__file__).parent / "static"
SIMCTL_API = "dn.simctl"
SIMCTL_VERSION = 1


def clean(o):
    """JSON-safe copy: NaN/inf -> None (browsers reject NaN in JSON), numpy scalars -> float."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, str | int):
        return o
    try:
        f = float(o)
    except (TypeError, ValueError):
        return str(o)
    return f if math.isfinite(f) else None


def dumps(o) -> str:
    return json.dumps(clean(o), allow_nan=False)


class GroundTruthReceiver:
    """Latest ground-truth pose from the simulator (scene frame) - shown on the map as the true vehicle."""

    def __init__(self, port: int = GT_PORTS[1]):
        self.latest: dict | None = None
        self.t = 0.0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.5)
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.is_set():
            try:
                self.latest = json.loads(self.sock.recv(4096))
                self.t = time.time()
            except (TimeoutError, OSError, ValueError):
                continue

    def snapshot(self) -> dict | None:
        return self.latest if time.time() - self.t < 2.0 else None


class DemoContext:
    def __init__(self, gcs=None, autonomy=None, launcher=None, gt=None):
        self.gcs = gcs
        self.autonomy = autonomy
        self.launcher = launcher
        self.gt = gt
        self.log: deque[dict] = deque(maxlen=50)
        self._scene_cache: tuple[str, dict] | None = None
        self._sim_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def scene(self) -> dict | None:
        info = read_session()
        if not info:
            return None
        key = f"{info.get('session')}:{info.get('ready')}"
        if self._scene_cache and self._scene_cache[0] == key:
            return self._scene_cache[1]
        from dn_sim.scenes.export import scene_to_dict
        from dn_sim.scenes.indoor import IndoorSceneGenerator
        sc = IndoorSceneGenerator().generate(int(info["seed"]), info.get("split"))
        d = scene_to_dict(sc)
        d["session"] = info
        self._scene_cache = (key, d)
        return d

    def sim_camera(self, mode: str):
        self._sim_sock.sendto(json.dumps({"camera": mode}).encode(), ("127.0.0.1", SIM_CMD_PORT))

    def state(self) -> dict:
        info = read_session()
        return {
            "t": time.time(),
            "gcs": self.gcs.snapshot() if self.gcs else None,
            "gt": self.gt.snapshot() if self.gt else None,
            "session": info,
            "autonomy": self.autonomy.snapshot() if self.autonomy else {"available": False},
            "launcher": self.launcher.status() if self.launcher else None,
        }


def create_app(ctx: DemoContext) -> FastAPI:
    app = FastAPI(title="DroneNation demo GCS")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def need(obj, what):
        if obj is None:
            raise HTTPException(503, f"{what} not available")
        return obj

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        return JSONResponse(clean(ctx.state()))

    # ------------------------------------------------------------------ pilot (MAVLink)
    @app.post("/api/gcs/{action}")
    def gcs_action(action: str, body: dict | None = None):
        g = need(ctx.gcs, "MAVLink GCS link")
        body = body or {}
        if action == "arm":
            g.arm()
        elif action == "disarm":
            g.disarm(force=bool(body.get("force", False)))
        elif action == "takeoff":
            g.takeoff(body.get("alt"))
        elif action == "arm_takeoff":
            g.arm()
            threading.Timer(0.7, g.takeoff, args=(body.get("alt"),)).start()
        elif action == "land":
            g.land()
        elif action == "touchdown_disarm":
            if not g.touchdown_disarm():
                raise HTTPException(409, "not resting on the ground (z > 0.15 m or moving)")
        elif action == "rtl":
            g.rtl()
        elif action == "hold":
            g.hold()
        elif action == "mode":
            try:
                g.set_mode(str(body["mode"]))
            except (KeyError, ValueError) as err:
                raise HTTPException(400, str(err)) from err
        elif action == "profile":
            g.apply_profile()
        elif action == "sticks_enabled":
            g.sticks_enabled = bool(body.get("enabled", True))
        elif action == "param":
            g.set_param(str(body["name"]), float(body["value"]))
        else:
            raise HTTPException(404, f"unknown action {action}")
        return {"ok": True}

    @app.get("/api/gcs/inspector")
    def gcs_inspector():
        return JSONResponse(clean(need(ctx.gcs, "MAVLink GCS link").inspector()))

    # ------------------------------------------------------------------ autonomy console (ROS 2)
    @app.post("/api/autonomy")
    def autonomy_cmd(body: dict):
        a = need(ctx.autonomy, "autonomy console (ROS 2)")
        if "op" not in body:
            raise HTTPException(400, "missing op")
        a.send(body)
        return {"ok": True}

    @app.get("/api/autonomy/map")
    def autonomy_map():
        a = need(ctx.autonomy, "autonomy console (ROS 2)")
        return JSONResponse(clean({"version": a.map_version, "map": a.map}))

    # ------------------------------------------------------------------ simulator
    @app.get("/api/scene")
    def scene():
        return JSONResponse(clean(ctx.scene() or {}))

    @app.post("/api/scene")
    def change_scene(body: dict):
        lc = need(ctx.launcher, "launcher (scene restart)")
        seed = body.get("seed")
        seed = None if seed in (None, "", "random") else int(seed)
        return lc.request_scene(seed, body.get("split") or None)

    @app.post("/api/sim/camera")
    def sim_camera(body: dict):
        ctx.sim_camera(str(body.get("mode", "follow")))
        return {"ok": True}

    @app.get("/api/logs/{name}")
    def logs(name: str, n: int = 60):
        lc = need(ctx.launcher, "launcher")
        return {"name": name, "text": lc.sup.tail(name, n)}

    @app.post("/api/procs/{name}/restart")
    def restart_proc(name: str):
        return need(ctx.launcher, "launcher").restart_node(name)

    @app.post("/api/shutdown")
    def shutdown():
        lc = need(ctx.launcher, "launcher")
        threading.Thread(target=lc.request_shutdown, daemon=True).start()
        return {"ok": True}

    # ------------------------------------------------------------------ training progress
    @app.get("/api/runs")
    def runs():
        return progress.runs_summary()

    @app.get("/api/runs/{task}/{run_id}")
    def run(task: str, run_id: str):
        try:
            return JSONResponse(clean(progress.run_detail(task, run_id)))
        except FileNotFoundError as err:
            raise HTTPException(404, str(err)) from err

    @app.get("/api/reports")
    def reports():
        return JSONResponse(clean(progress.other_reports()))

    # ------------------------------------------------------------------ sim control API v1 (desktop GCS)
    # Versioned, sim-only control surface for the Rust GCS (docs/GCS_INTERFACE.md, "Sim control API").
    # Same functions as the web dashboard's /api routes above; the GCS shows its sim panels only while
    # /simctl/v1/info answers.
    @app.get("/simctl/v1/info")
    def simctl_info():
        return {"api": SIMCTL_API, "version": SIMCTL_VERSION,
                "features": ["state", "scene", "camera", "logs", "procs", "shutdown", "runs", "reports"],
                "procs": ["bridge", "autonomy", "depth"], "logs": ["sim", "bridge", "autonomy", "depth", "xrce",
                                                                   "zenoh"]}

    @app.get("/simctl/v1/state")
    def simctl_state():
        return JSONResponse(clean({"t": time.time(), "session": read_session(),
                                   "gt": ctx.gt.snapshot() if ctx.gt else None,
                                   "launcher": ctx.launcher.status() if ctx.launcher else None}))

    @app.get("/simctl/v1/scene")
    def simctl_scene():
        return scene()

    @app.post("/simctl/v1/scene")
    def simctl_change_scene(body: dict):
        return change_scene(body)

    @app.post("/simctl/v1/camera")
    def simctl_camera(body: dict):
        return sim_camera(body)

    @app.get("/simctl/v1/logs/{name}")
    def simctl_logs(name: str, n: int = 60):
        return logs(name, n)

    @app.post("/simctl/v1/procs/{name}/restart")
    def simctl_restart(name: str):
        return restart_proc(name)

    @app.post("/simctl/v1/shutdown")
    def simctl_shutdown():
        return shutdown()

    @app.get("/simctl/v1/runs")
    def simctl_runs():
        return runs()

    @app.get("/simctl/v1/runs/{task}/{run_id}")
    def simctl_run(task: str, run_id: str):
        return run(task, run_id)

    @app.get("/simctl/v1/reports")
    def simctl_reports():
        return reports()

    # ------------------------------------------------------------------ live push + sticks
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()

        async def reader():
            while True:
                msg = json.loads(await sock.receive_text())
                if msg.get("type") == "sticks" and ctx.gcs is not None:
                    ctx.gcs.set_sticks(msg.get("x", 0), msg.get("y", 0), msg.get("z", 0.5), msg.get("r", 0))

        task = asyncio.create_task(reader())
        try:
            while not task.done():
                await sock.send_text(dumps(ctx.state()))
                await asyncio.sleep(0.1)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()

    return app
