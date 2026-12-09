"""Module catalogue for the autonomy side: local avoidance layers and high-level behaviours.

Avoidance layers (all behind the `act(obs) -> action` interface of dn_core.policy.local_nav_io):
    none                       fly straight at the sub-goal, NO obstacle avoidance (to show the difference)
    straight_shield            straight at the sub-goal + CBF shield (BaselineRuntime)
    vfh                        VFH+ + CBF shield (BaselineRuntime) - the classical default
    policy:<ref>               a trained local-nav policy from the run registry. <ref> is anything
                               dn_learning.registry.find_policy understands ("latest", "<run id>",
                               "<run id>:latest", a file path). An .onnx export is used directly; a
                               .pt checkpoint is exported to ONNX first (needs torch: done in a
                               subprocess with $DN_TORCH_PYTHON, output under $DN_RUNS_DIR/demo/exports).
    "policy:latest" follows new runs: when a newer export appears, it is reloaded automatically.

Behaviours (what produces the sub-goal / yaw):
    hold    hold the position where the behaviour was selected
    goto    fly to an operator-clicked goal (global path on the world model, local layer avoids)
    search  classical search planner (frontier / next-best-view candidates + utility/TSP, dn_core.planning)
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dn_core.policy.local_nav_io import BaselineRuntime, OnnxPolicyRuntime
from dn_learning.registry import find_policy, list_runs, runs_root

BASELINES = {
    "none": "No avoidance (straight at the goal, unsafe - for comparison)",
    "straight_shield": "Straight + CBF shield",
    "vfh": "VFH+ + CBF shield (classical default)",
}
BEHAVIOURS = {
    "hold": "Hold position",
    "goto": "Go to clicked goal",
    "search": "Classical search planner (frontier/NBV + TSP)",
}


@dataclass
class ModuleInfo:
    id: str
    label: str
    kind: str                  # baseline | policy
    path: str | None = None
    run: str | None = None
    run_state: str | None = None
    created: str | None = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class NoAvoidance:
    """Straight at the sub-goal at the schema's speed limits; ignores the range map entirely."""

    def __init__(self, speed: float = 1.0):
        from dn_core.schemas import LocalNavSchema
        self.schema = LocalNavSchema()
        self.speed = speed

    def reset(self):
        pass

    def act(self, obs):
        import numpy as np
        sch = self.schema
        pro = dict(zip(sch.proprio_fields, obs[sch.range_dim:]))
        g = np.array([pro["subgoal_heading_x"] * sch.subgoal_clip, pro["subgoal_heading_y"] * sch.subgoal_clip,
                      pro["subgoal_dz"]])
        d = float(np.linalg.norm(g))
        v = g / d * self.speed * min(1.0, d) if d > 1e-6 else np.zeros(3)
        return np.clip(v / np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z]), -1, 1).astype(np.float32)


def list_avoidance(task: str = "local_nav", root: str | Path | None = None) -> list[ModuleInfo]:
    out = [ModuleInfo(k, v, "baseline") for k, v in BASELINES.items()]
    out.append(ModuleInfo("policy:latest", "Newest trained policy (follows new runs)", "policy"))
    for run in list_runs(task, root):
        ex = run.exports()
        files = list(ex)
        for ck in run.checkpoints():
            if ck.kind in ("final", "best") or ck.path == run.latest_checkpoint():
                files.append(ck.path)
        for p in files:
            out.append(ModuleInfo(f"policy:{p}", f"{run.name} · {p.parent.name}/{p.name}", "policy", str(p),
                                  run.id, run.state, run.created))
    return out


def resolve_policy(ref: str, task: str = "local_nav") -> Path:
    return find_policy(ref, task)


def export_dir() -> Path:
    d = runs_root() / "demo" / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def export_checkpoint(ckpt: Path, *, python: str | None = None, timeout: float = 300.0) -> Path:
    """Export a .pt checkpoint to ONNX (cached by run/ckpt name and mtime). Runs dn_learning.export in a
    subprocess with a torch-capable python (the demo's ROS python has no torch)."""
    ckpt = Path(ckpt)
    out = export_dir() / f"{ckpt.parent.parent.name}__{ckpt.stem}_{int(ckpt.stat().st_mtime)}.onnx"
    if out.exists():
        return out
    python = python or os.environ.get("DN_TORCH_PYTHON")
    if not python:
        raise RuntimeError("checkpoint needs an ONNX export but DN_TORCH_PYTHON is not set")
    repo = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH", "ROS_DISTRO")}
    res = subprocess.run([python, "-m", "dn_learning.export", "--checkpoint", str(ckpt), "--out", str(out)],
                         cwd=repo, env=env, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"export failed ({res.returncode}): {(res.stderr or res.stdout)[-600:]}")
    return out


def load_avoidance(module_id: str, *, task: str = "local_nav", exporter=export_checkpoint):
    """Return (runtime, resolved_path_or_None). Raises with a readable message on failure (schema
    mismatch, missing file, export error) - the caller keeps the previous layer then."""
    if module_id == "none":
        return NoAvoidance(), None
    if module_id in ("straight_shield", "vfh"):
        return BaselineRuntime(module_id), None
    if not module_id.startswith("policy:"):
        raise ValueError(f"unknown avoidance module {module_id!r}")
    ref = module_id[len("policy:"):]
    path = resolve_policy(ref, task)
    if path.suffix == ".pt":
        path = exporter(path)
    return OnnxPolicyRuntime(path), path
