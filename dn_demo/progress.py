"""Training-progress view over the run registry (read-only): runs, metric curves, stages, eval reports.

Everything comes from the directories the training agent writes (dn_learning.registry layout), so new
runs, checkpoints, exports and report files show up without code changes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from dn_learning.registry import list_runs, load_run, runs_root

KNOWN_FILES = {"meta.json", "status.json", "stages.json"}


def _num(v):
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def runs_summary(root: str | Path | None = None) -> list[dict]:
    out = []
    for r in list_runs(None, root):
        best = r.status.get("best") or {}
        out.append({
            "task": r.task, "id": r.id, "name": r.name, "created": r.created, "state": r.state,
            "iteration": r.status.get("iteration"), "stage": r.status.get("stage"),
            "updated": r.status.get("updated"), "best": best,
            "n_checkpoints": len(r.checkpoints()), "exports": [p.name for p in r.exports()],
            "git": (r.meta.get("git") or {}).get("commit", "")[:8] if isinstance(r.meta.get("git"), dict) else "",
        })
    return out


def downsample(rows: list[dict], max_points: int = 400) -> list[dict]:
    if len(rows) <= max_points:
        return rows
    step = len(rows) / max_points
    idx = sorted({int(i * step) for i in range(max_points)} | {len(rows) - 1})
    return [rows[i] for i in idx]


def run_detail(task: str, run_id: str, root: str | Path | None = None, max_points: int = 400) -> dict:
    root = Path(root) if root else runs_root()
    d = (root / task / run_id).resolve()
    if root.resolve() not in d.parents or not (d / "meta.json").exists():
        raise FileNotFoundError(f"{task}/{run_id}")
    r = load_run(d)
    rows = r.metrics()
    keys = sorted({k for row in rows for k, v in row.items() if _num(v) and k != "step"})
    series = {k: [[row.get("step", i), row[k]] for i, row in enumerate(downsample(rows, max_points))
                  if _num(row.get(k))] for k in keys}
    reports = []
    for p in sorted(d.rglob("*.json")):
        if p.name in KNOWN_FILES or p.stat().st_size > 2_000_000:
            continue
        try:
            reports.append({"file": str(p.relative_to(d)), "content": json.loads(p.read_text())})
        except (OSError, ValueError):
            continue
    return {"task": task, "id": run_id, "name": r.name, "meta": r.meta, "status": r.status, "stages": r.stages(),
            "n_rows": len(rows), "metric_keys": keys, "series": series,
            "checkpoints": [{"file": c.path.name, "kind": c.kind, "iteration": c.iteration} for c in r.checkpoints()],
            "exports": [str(p) for p in r.exports()], "reports": reports[-20:]}


def other_reports(root: str | Path | None = None, limit: int = 30) -> list[dict]:
    """Reports outside run dirs (e.g. $DN_RUNS_DIR/tier2/*.json, baselines), newest first."""
    root = Path(root) if root else runs_root()
    files = []
    for sub in ("tier2", "baselines", "eval", "evals"):
        if (root / sub).is_dir():
            files += [p for p in (root / sub).glob("*.json")]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for p in files[:limit]:
        try:
            content = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(content, dict):
            content = {k: v for k, v in content.items() if k not in ("traj",)}
        out.append({"file": str(p.relative_to(root)), "mtime": p.stat().st_mtime, "content": content})
    return out
