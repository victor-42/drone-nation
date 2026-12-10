"""Training infrastructure: run directories, metric logging, run index, checkpoints with
schema checks, collapse guard (lessons §5, §8, §10)."""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

from dn_core.config import REPO_ROOT, config_hash, save_config, to_dict


# ----------------------------------------------------------------------------- runs
def git_state() -> dict:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


class RunLogger:
    """runs/<task>/<date>_<name>_<cfghash>/{config.yaml, meta.json, metrics.jsonl, ckpt/}.
    Never deletes anything; appends one line per run to runs/index.jsonl."""

    def __init__(self, task: str, name: str, cfg, root: str | Path | None = None, tensorboard: bool = True):
        root = Path(root or os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs"))
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = root / task / f"{stamp}_{name}_{config_hash(cfg)}"
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "ckpt").mkdir()
        save_config(cfg, self.dir / "config.yaml")
        meta = {"task": task, "name": name, "created": stamp, "config_hash": config_hash(cfg),
                "git": git_state(), "host": platform.node(), "torch": torch.__version__}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        (self.dir / "exports").mkdir()
        with open(root / "index.jsonl", "a") as f:
            f.write(json.dumps({**meta, "dir": str(self.dir.relative_to(root))}) + "\n")
        self.set_status("running")
        self._f = open(self.dir / "metrics.jsonl", "a")
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.dir / "tb"))
            except Exception:
                self.tb = None

    @classmethod
    def reopen(cls, run_dir: str | Path, tensorboard: bool = True) -> RunLogger:
        """Continue logging into an existing run directory (resume). Appends to metrics.jsonl; config,
        meta and index entry are kept as written by the original run."""
        self = cls.__new__(cls)
        self.dir = Path(run_dir)
        if not (self.dir / "meta.json").exists():
            raise FileNotFoundError(f"{self.dir} is not a run directory (no meta.json)")
        (self.dir / "ckpt").mkdir(exist_ok=True)
        (self.dir / "exports").mkdir(exist_ok=True)
        self._f = open(self.dir / "metrics.jsonl", "a")
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.dir / "tb"))
            except Exception:
                self.tb = None
        return self

    def write_json(self, rel_path: str, data) -> Path:
        """Atomically write a JSON file inside the run dir (e.g. 'stages.json', 'eval/val_it000100.json')."""
        path = self.dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, default=float))
        tmp.replace(path)
        return path

    def set_status(self, state: str, **fields):
        """status.json: state in {running, finished, failed, stopped} plus free fields (iteration, stage,
        best={"checkpoint", "metric", "value"}, ...). Read by dn_learning.registry (demo, eval tools)."""
        path = self.dir / "status.json"
        cur = json.loads(path.read_text()) if path.exists() else {}
        cur.update(fields)
        cur["state"] = state
        cur["updated"] = _dt.datetime.now().isoformat(timespec="seconds")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=1, default=float))
        tmp.replace(path)

    def log(self, metrics: dict, step: int):
        row = {"step": step, **{k: v for k, v in metrics.items()}}
        self._f.write(json.dumps(row, default=float) + "\n")
        self._f.flush()
        if self.tb is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    self.tb.add_scalar(k, v, step)

    def close(self):
        self._f.close()
        if self.tb is not None:
            self.tb.close()


# ----------------------------------------------------------------------------- checkpoints
class SchemaMismatch(RuntimeError):
    pass


def save_checkpoint(path: str | Path, model: torch.nn.Module, schema, cfg=None, optimizer=None,
                    extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "schema": schema.as_dict(),
        "schema_fingerprint": schema.fingerprint(),
        "config": to_dict(cfg) if cfg is not None else None,
        "extra": extra or {},
    }, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, schema, optimizer=None, map_location="cpu") -> dict:
    """Refuses to load a checkpoint trained with a different obs/action schema (lesson §5)."""
    blob = torch.load(path, map_location=map_location, weights_only=False)
    if blob.get("schema_fingerprint") != schema.fingerprint():
        raise SchemaMismatch(f"checkpoint schema {blob.get('schema')} != current {schema.as_dict()}")
    model.load_state_dict(blob["model"])
    if optimizer is not None and blob.get("optimizer") is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return blob


def load_weights_across_versions(path: str | Path, model: torch.nn.Module, schema, map_location="cpu") -> dict:
    """Warm start (fine-tuning only): load policy weights from a checkpoint whose schema differs from `schema`
    ONLY in `version` (same fields, dims, scales), e.g. a v2 policy into the v3 sim-v2 env. The caller trains
    on and saves under the current schema, so deployment checks stay strict."""
    blob = torch.load(path, map_location=map_location, weights_only=False)
    old = dict(blob.get("schema") or {})
    new = schema.as_dict()
    old.pop("version", None)
    new = {k: v for k, v in new.items() if k != "version"}
    if json.loads(json.dumps(old, default=str)) != json.loads(json.dumps(new, default=str)):
        raise SchemaMismatch(f"schema transfer needs an identical layout: {blob.get('schema')} vs {schema.as_dict()}")
    model.load_state_dict(blob["model"])
    return blob


# ----------------------------------------------------------------------------- collapse guard
@dataclass
class GuardConfig:
    min_log_std: float = -3.5         # exploration collapsed
    max_value_loss: float = 1e4       # v0: value loss 20k-44k starved the policy
    patience: int = 5                 # consecutive bad iterations before aborting
    min_explained_variance: float = -1.0


class CollapseGuard:
    """Aborts a run early instead of burning hours (v0: 9 of 10 compute hours before diagnosis)."""

    def __init__(self, cfg: GuardConfig | None = None):
        self.cfg = cfg or GuardConfig()
        self.bad = 0

    def check(self, stats: dict) -> str | None:
        c = self.cfg
        reasons = []
        if stats.get("log_std_mean", 0.0) < c.min_log_std:
            reasons.append(f"log_std {stats['log_std_mean']:.2f} < {c.min_log_std}")
        if stats.get("loss/value", 0.0) > c.max_value_loss:
            reasons.append(f"value loss {stats['loss/value']:.1f} > {c.max_value_loss}")
        if stats.get("explained_variance", 0.0) < c.min_explained_variance:
            reasons.append(f"explained variance {stats['explained_variance']:.2f}")
        for k, v in stats.items():
            if isinstance(v, float) and not math.isfinite(v):
                reasons.append(f"{k} is not finite")
        self.bad = self.bad + 1 if reasons else 0
        if self.bad >= c.patience:
            return "; ".join(reasons)
        return None
