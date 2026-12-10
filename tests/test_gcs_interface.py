"""Drone side of the desktop GCS interface (docs/GCS_INTERFACE.md): versioned status fields, coverage and
object layers, the sim control API (/simctl/v1) and the Zenoh bridge wiring of the demo launcher."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dn_core.interfaces import StateEstimate


def test_autonomy_status_v1_fields_coverage_and_objects():
    from dn_demo.autonomy import GCS_IFACE, AutonomyCore
    core = AutonomyCore()
    core.on_state(StateEstimate(stamp=0.0, position=np.array([0.0, 0.0, 1.3]), velocity=np.zeros(3),
                                orientation=np.array([1.0, 0, 0, 0]), angular_velocity=np.zeros(3)))
    st = core.status()
    assert st["iface"] == GCS_IFACE == 1
    assert st["behaviour"] == "hold" and abs(st["behaviour_since"] - time.time()) < 5
    t_hold = st["behaviour_since"]
    time.sleep(0.01)
    assert core.command({"op": "goto", "x": 2.0, "y": 1.0})["ok"]
    st = core.status()
    assert st["behaviour"] == "goto" and st["behaviour_since"] > t_hold
    assert set(st["behaviours"]) == {"hold", "goto", "search"}
    assert "interventions" in st["shield"] and st["candidates"] == [] and st["seen_area_m2"] == 0.0
    json.dumps(st, default=float)                       # what the node publishes
    # legacy keys the web dashboard reads are still there
    for k in ("avoidance", "avoidance_path", "avoidance_error", "loading", "path", "goal", "subgoal", "events",
              "known_area_m2", "n_candidates", "v_cmd", "action", "plan_ms"):
        assert k in st
    cov = core.coverage_grid()
    assert cov["data"].shape == tuple(cov["shape"]) and cov["data"].dtype == np.int8
    assert (cov["data"] == -1).all()                     # nothing seen yet
    core.wm.coverage.surface[10, 12] = True
    core.wm.coverage.seen[10, 12] = True
    core.wm.coverage.surface[11, 12] = True
    cov = core.coverage_grid()
    assert cov["data"][10, 12] == 100 and cov["data"][11, 12] == 0
    assert core.objects() == []
    core.wm.belief._spawn("teddy_bear", np.array([1.0, 2.0, 0.3]))
    obj = core.objects()
    assert obj[0]["class"] == "teddy_bear" and obj[0]["position"] == [1.0, 2.0, 0.3] and not obj[0]["confirmed"]


def test_simctl_api_v1(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from dn_demo.session import write_session
    from dn_demo.web.server import DemoContext, create_app
    monkeypatch.setenv("DN_RUNS_DIR", str(tmp_path))
    write_session({"session": "s1", "seed": 3, "split": "train", "ready": True, "spawn": [1.0, 2.0, 0.06]})

    class _Sup:
        def tail(self, name, n):
            return f"log of {name}"

    class _Launcher:
        sup = _Sup()

        def __init__(self):
            self.requests = []

        def status(self):
            return {"state": "running", "procs": {"sim": {"running": True}}}

        def request_scene(self, seed, split):
            self.requests.append((seed, split))
            return {"ok": True, "seed": seed or 42, "split": split or "val"}

        def restart_node(self, name):
            return {"ok": name in ("bridge", "autonomy", "depth", "zenoh")}

    lc = _Launcher()
    client = TestClient(create_app(DemoContext(launcher=lc)))
    info = client.get("/simctl/v1/info").json()
    assert info["api"] == "dn.simctl" and info["version"] == 1 and "scene" in info["features"]
    st = client.get("/simctl/v1/state").json()
    assert st["launcher"]["state"] == "running" and st["session"]["spawn"] == [1.0, 2.0, 0.06] and st["gt"] is None
    sc = client.get("/simctl/v1/scene").json()
    assert sc["seed"] == 3 and sc["walls"] and sc["session"]["seed"] == 3
    # the true bears ride along (operator display in the GCS; never sent to the autonomy)
    assert [o["id"] for o in sc["objects"]] == [0, 1, 2, 3, 4]
    assert [o["room"] for o in sc["objects"]] == [0, 2, 0, 2, 1]
    assert all(o["class"] == "teddy_bear" and len(o["position"]) == 3 and o["size"] > 0 for o in sc["objects"])
    assert client.post("/simctl/v1/scene", json={"seed": "random", "split": "val"}).json()["ok"]
    assert client.post("/simctl/v1/scene", json={"seed": 7}).json()["seed"] == 7
    assert lc.requests == [(None, "val"), (7, None)]
    assert client.get("/simctl/v1/logs/sim").json()["text"] == "log of sim"
    assert client.post("/simctl/v1/procs/autonomy/restart").json()["ok"]
    assert client.get("/simctl/v1/runs").json() == []
    assert client.get("/simctl/v1/runs/local_nav/../../etc").status_code == 404
    # the web dashboard routes are unchanged
    assert client.get("/api/scene").json()["seed"] == 3


def test_launcher_zenoh_bridge_spec(tmp_path, monkeypatch):
    from dn_demo import launch
    exe = tmp_path / "zenoh-bridge-ros2dds"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("DN_ZENOH_BRIDGE", str(exe))
    monkeypatch.setenv("DN_RUNS_DIR", str(tmp_path))
    assert launch.find_zenoh_bridge() == str(exe)
    args = SimpleNamespace(no_zenoh=False, zenoh_listen="tcp/127.0.0.1:7447", camera="follow", rtf=1.0,
                           render_hz=30.0, headless=True, avoidance="vfh", no_sim=True)
    lc = launch.Launcher(args)
    spec = lc.spec("zenoh")
    assert spec.cmd[0] == str(exe) and spec.cmd[-2:] == ["-l", "tcp/127.0.0.1:7447"]
    assert spec.cmd[2].endswith("configs/zenoh/bridge.json5")
    args.no_zenoh = True
    assert launch.Launcher(args).zenoh_bin is None
