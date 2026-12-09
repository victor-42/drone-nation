"""Read-only view of training runs, checkpoints and exported policies (the contract between training,
evaluation and the demo stack).

Layout written by dn_learning.infra.RunLogger (one directory per run, never deleted):

    $DN_RUNS_DIR/<task>/<YYYYmmdd-HHMMSS>_<name>_<cfghash>/
        config.yaml      full run config (resumable)
        meta.json        task, name, created, config_hash, git commit/dirty, host, torch
        status.json      state (running|finished|failed|stopped), iteration, stage, best={...}, updated
        eval/*.json      held-out evaluations (val_it<NNNNNN>.json during training, test_*.json, tier2_*.json)
        metrics.jsonl    one JSON row per iteration ("step" + metrics; "stage" when curricula are used)
        stages.json      optional: the curriculum as actually run [{name, start_iter, end_iter, overrides}]
        ckpt/*.pt        checkpoints (schema fingerprint inside); it<NNNNNN>.pt, final.pt, best.pt
        exports/*.onnx   deployable policies (schema fingerprint in the ONNX metadata)
    $DN_RUNS_DIR/index.jsonl   one line per run (dir relative to DN_RUNS_DIR)

    from dn_learning.registry import list_runs
    for run in list_runs("local_nav"):
        print(run.name, run.state, run.latest_checkpoint(), run.exports())
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dn_core.config import REPO_ROOT


def runs_root() -> Path:
    return Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs"))


@dataclass
class Checkpoint:
    path: Path
    iteration: int | None          # None for final/best
    kind: str                       # "iter" | "final" | "best"


@dataclass
class RunInfo:
    dir: Path
    task: str
    name: str
    created: str
    meta: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.dir.name

    @property
    def state(self) -> str:
        return self.status.get("state", "unknown")

    def checkpoints(self) -> list[Checkpoint]:
        out = []
        for p in sorted((self.dir / "ckpt").glob("*.pt")):
            m = re.fullmatch(r"it(\d+)\.pt", p.name)
            if m:
                out.append(Checkpoint(p, int(m.group(1)), "iter"))
            elif p.stem in ("final", "best"):
                out.append(Checkpoint(p, None, p.stem))
        return sorted(out, key=lambda c: (c.kind != "iter", c.iteration or 0))

    def latest_checkpoint(self) -> Path | None:
        cks = self.checkpoints()
        for kind in ("final",):
            for c in cks:
                if c.kind == kind:
                    return c.path
        iters = [c for c in cks if c.kind == "iter"]
        return iters[-1].path if iters else None

    def best_checkpoint(self) -> Path | None:
        best = self.status.get("best") or {}
        if best.get("checkpoint") and (self.dir / best["checkpoint"]).exists():
            return self.dir / best["checkpoint"]
        p = self.dir / "ckpt" / "best.pt"
        return p if p.exists() else self.latest_checkpoint()

    def exports(self) -> list[Path]:
        return sorted((self.dir / "exports").glob("*.onnx")) if (self.dir / "exports").exists() else []

    def metrics(self, last: int | None = None) -> list[dict]:
        path = self.dir / "metrics.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return rows[-last:] if last else rows

    def evals(self, prefix: str = "") -> list[Path]:
        d = self.dir / "eval"
        return sorted(d.glob(f"{prefix}*.json")) if d.exists() else []

    def stages(self) -> list[dict]:
        p = self.dir / "stages.json"
        return json.loads(p.read_text()) if p.exists() else []


def load_run(run_dir: str | Path) -> RunInfo:
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    return RunInfo(d, meta.get("task", d.parent.name), meta.get("name", d.name), meta.get("created", ""),
                   meta, status)


def list_runs(task: str | None = None, root: str | Path | None = None) -> list[RunInfo]:
    """All runs (newest first), optionally of one task. Scans the directory tree (index.jsonl is a log,
    the directories are the truth)."""
    root = Path(root) if root else runs_root()
    tasks = [root / task] if task else [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    runs = []
    for t in tasks:
        if not t.exists():
            continue
        for d in t.iterdir():
            if (d / "meta.json").exists():
                runs.append(load_run(d))
    return sorted(runs, key=lambda r: r.created, reverse=True)


def find_policy(spec: str, task: str = "local_nav") -> Path:
    """Resolve a policy reference: a file path (.onnx/.pt), a run id/name ("latest" = newest run with an
    export), optionally suffixed ':best' or ':latest'. Returns an .onnx export if present, else a .pt."""
    p = Path(spec).expanduser()
    if p.suffix in (".onnx", ".pt") and p.exists():
        return p
    name, _, which = spec.partition(":")
    runs = list_runs(task)
    if name != "latest":
        runs = [r for r in runs if r.id == name or r.name == name]
    for r in runs:
        ex = r.exports()
        if ex and which != "pt":
            # prefer the export matching the request (best.onnx for ''/'best', final.onnx for 'latest')
            want = "final.onnx" if which == "latest" else "best.onnx"
            named = [e for e in ex if e.name == want]
            return named[0] if named else ex[-1]
        ck = r.best_checkpoint() if which in ("", "best") else r.latest_checkpoint()
        if ck:
            return ck
    raise FileNotFoundError(f"no policy for {spec!r} under {runs_root() / task}")
