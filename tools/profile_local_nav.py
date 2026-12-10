"""Profile the torch local-nav env (where does the step time go?).

    python -m tools.profile_local_nav --device cuda --num_envs 4096 --steps 50 [overrides...]

Wraps the main env methods with synchronised timers and prints / writes a JSON breakdown
(init time, env-steps/s, per-method share of the step time).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from dn_core.config import load_config
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv

TIMED = ("_reset", "_sense", "_raycast", "_clear_memory", "_bin_memory", "_sense_aux", "_privileged_ranges", "_obs",
         "_collision", "_ctg_now")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num_envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(LocalNavConfig, None, args.overrides)
    cfg.device, cfg.num_envs = args.device, args.num_envs
    dev = torch.device(args.device)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    t0 = time.time()
    env = LocalNavEnv(cfg)
    sync()
    init_s = time.time() - t0
    acc: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)
    for name in TIMED:
        if not hasattr(env, name):
            continue
        fn = getattr(env, name)

        def wrapped(*a, _fn=fn, _name=name, **k):
            sync()
            ts = time.time()
            out = _fn(*a, **k)
            sync()
            acc[_name] += time.time() - ts
            calls[_name] += 1
            return out
        setattr(env, name, wrapped)
    vstep = env.vehicle.step

    def vwrapped(*a, **k):
        sync()
        ts = time.time()
        out = vstep(*a, **k)
        sync()
        acc["vehicle.step"] += time.time() - ts
        calls["vehicle.step"] += 1
        return out
    env.vehicle.step = vwrapped
    g = torch.Generator(device=dev).manual_seed(0)
    for _ in range(3):
        env.step(torch.rand(env.n, 3, generator=g, device=dev) * 2 - 1)
    acc.clear()
    calls.clear()
    sync()
    t0 = time.time()
    resets = 0
    for _ in range(args.steps):
        _, _, done, _ = env.step(torch.rand(env.n, 3, generator=g, device=dev) * 2 - 1)
        resets += int(done.sum())
    sync()
    total = time.time() - t0
    rep = {"device": args.device, "num_envs": env.n, "vehicle_model": cfg.vehicle_model, "init_s": init_s,
           "steps": args.steps, "step_s": total / args.steps, "env_steps_per_s": env.n * args.steps / total,
           "resets_per_step": resets / args.steps,
           "rig": [s.name for s in getattr(env, "sensors", [])], "rays": int(getattr(env, "ray_dirs", torch.zeros(0)).shape[0]),
           "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None,
           "breakdown_s_per_step": {k: v / args.steps for k, v in sorted(acc.items(), key=lambda kv: -kv[1])},
           "calls_per_step": {k: v / args.steps for k, v in calls.items()}}
    print(json.dumps(rep, indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
