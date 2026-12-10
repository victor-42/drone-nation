"""dn_demo.launch: PX4 instance / vehicle plumbing (no processes are started)."""
from types import SimpleNamespace

from dn_demo.launch import Launcher
from dn_demo.session import gt_ports


def _args(**kw):
    base = dict(camera="follow", rtf=1.0, render_hz=30.0, headless=True, avoidance="vfh", no_sim=False,
                vehicle="aos7", instance=0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_instance0_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("DN_DEMO_DIR", str(tmp_path))
    lc = Launcher(_args())
    sim = lc.spec("sim", seed=3).cmd
    assert sim[sim.index("--vehicle") + 1] == "aos7" and sim[sim.index("--instance") + 1] == "0"
    assert lc.spec("xrce").cmd[-1] == "8888"
    assert "--ros-args" not in lc.spec("bridge").cmd


def test_instance3_namespaces(tmp_path, monkeypatch):
    monkeypatch.setenv("DN_DEMO_DIR", str(tmp_path))
    lc = Launcher(_args(instance=3))
    assert lc.spec("xrce").cmd[-1] == "8891"
    bridge = lc.spec("bridge").cmd
    assert "fmu_prefix:=/px4_3/fmu" in bridge and "target_system:=4" in bridge
    assert "fmu_prefix:=/px4_3/fmu" in lc.spec("autonomy").cmd
    assert (tmp_path / "logs").is_dir()


def test_gt_ports_env(monkeypatch):
    monkeypatch.delenv("DN_GT_PORTS", raising=False)
    assert gt_ports() == (14660, 14661)
    monkeypatch.setenv("DN_GT_PORTS", "14690,14691")
    assert gt_ports() == (14690, 14691)
