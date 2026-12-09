"""Process supervisor for the demo: start/stop/restart named child processes, each in its own process
group (so e.g. Isaac Sim takes its PX4 SITL child down with it), with logs under one directory."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ProcSpec:
    name: str
    cmd: list[str]
    env: dict[str, str] | None = None
    cwd: str | None = None
    stop_signal: int = signal.SIGINT
    stop_timeout: float = 20.0


@dataclass
class _Proc:
    spec: ProcSpec
    popen: subprocess.Popen
    log: Path
    started: float = field(default_factory=time.time)


class Supervisor:
    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.procs: dict[str, _Proc] = {}
        self.lock = threading.RLock()

    def start(self, spec: ProcSpec) -> _Proc:
        with self.lock:
            if spec.name in self.procs and self.procs[spec.name].popen.poll() is None:
                return self.procs[spec.name]
            log = self.log_dir / f"{spec.name}.log"
            fh = open(log, "ab")  # noqa: SIM115 - handed to the child
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(spec.cmd)}\n".encode())
            fh.flush()
            p = subprocess.Popen(spec.cmd, env=spec.env, cwd=spec.cwd, stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            fh.close()
            self.procs[spec.name] = _Proc(spec, p, log)
            return self.procs[spec.name]

    def running(self, name: str) -> bool:
        with self.lock:
            pr = self.procs.get(name)
            return pr is not None and pr.popen.poll() is None

    def stop(self, name: str, timeout: float | None = None) -> int | None:
        with self.lock:
            pr = self.procs.get(name)
        if pr is None:
            return None
        p = pr.popen
        timeout = pr.spec.stop_timeout if timeout is None else timeout
        if p.poll() is None:
            for sig, wait in ((pr.spec.stop_signal, timeout), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    p.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        # the group may still hold children (e.g. PX4 started by Isaac) after the leader exited
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return p.poll()

    def restart(self, spec: ProcSpec) -> _Proc:
        self.stop(spec.name)
        return self.start(spec)

    def stop_all(self, order: list[str] | None = None):
        names = order or list(reversed(list(self.procs)))
        for n in names:
            self.stop(n)

    def status(self) -> dict:
        with self.lock:
            return {n: {"pid": pr.popen.pid, "running": pr.popen.poll() is None, "returncode": pr.popen.poll(),
                        "uptime": round(time.time() - pr.started, 1), "log": str(pr.log)}
                    for n, pr in self.procs.items()}

    def tail(self, name: str, n: int = 40) -> str:
        with self.lock:
            pr = self.procs.get(name)
        if pr is None or not pr.log.exists():
            return ""
        with open(pr.log, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 20000))
            return "\n".join(fh.read().decode(errors="replace").splitlines()[-n:])
