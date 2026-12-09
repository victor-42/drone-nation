"""Evaluate local-nav policies and classical baselines on held-out scenes.

    python -m dn_learning.eval_local_nav --checkpoint runs/local_nav/.../ckpt/final.pt --split val
    python -m dn_learning.eval_local_nav --baseline vfh --split val

Learned policies are evaluated through the same `Collector.step` used in
training (deterministic mode). Reports success / collision / timeout rates
with bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from dn_core.config import load_config
from dn_core.interfaces import RangeMap
from dn_core.planning.local_baselines import straight_with_shield, vfh_plus
from dn_core.stats import bootstrap_ci
from dn_learning.infra import load_checkpoint
from dn_learning.models import LocalNavActorCritic
from dn_learning.ppo import Collector
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv


def _summ(eps: list[dict]) -> dict:
    cat = {k: torch.cat([e[k] for e in eps]).float().numpy() for k in eps[0]}
    return {k: bootstrap_ci(v) for k, v in cat.items()} | {"episodes": int(len(cat["success"]))}


def evaluate_policy(env: LocalNavEnv, policy: LocalNavActorCritic, episodes: int, max_steps: int = 100000) -> dict:
    col = Collector(env, policy)
    eps, n = [], 0
    for _ in range(max_steps):
        _, _, _, _, _, extras = col.step(deterministic=True)
        if "episode" in extras:
            eps.append({k: v.cpu() for k, v in extras["episode"].items()})
            n += len(extras["episode"]["success"])
            if n >= episodes:
                break
    return _summ(eps)


def baseline_action(env: LocalNavEnv, obs: torch.Tensor, kind: str) -> torch.Tensor:
    dec = env.decode_policy_obs(obs)
    sch, rmspec = env.schema, env.schema.range_map
    ranges = dec["ranges"].cpu().numpy()
    p = {k: v.cpu().numpy() for k, v in dec["proprio"].items()}
    az = np.array(rmspec.az_edges())
    el = np.array(rmspec.el_edges())
    out = np.zeros((env.n, 3), dtype=np.float32)
    for i in range(env.n):
        rm = RangeMap(0.0, ranges[i], ranges[i] < rmspec.max_range - 1e-4, az, el, rmspec.max_range)
        goal = np.array([p["subgoal_heading_x"][i] * sch.subgoal_clip, p["subgoal_heading_y"][i] * sch.subgoal_clip,
                         p["subgoal_dz"][i]])
        v = straight_with_shield(rm, goal) if kind == "straight_shield" else vfh_plus(rm, goal)
        out[i] = v / np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z])
    return torch.tensor(out).clamp(-1, 1)


def evaluate_baseline(env: LocalNavEnv, kind: str, episodes: int, max_steps: int = 100000) -> dict:
    obs = env.reset_all()
    eps, n = [], 0
    for _ in range(max_steps):
        obs, _, _, extras = env.step(baseline_action(env, obs["policy"], kind))
        if "episode" in extras:
            eps.append({k: v.cpu() for k, v in extras["episode"].items()})
            n += len(extras["episode"]["success"])
            if n >= episodes:
                break
    return _summ(eps)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--baseline", choices=["straight_shield", "vfh"], default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(LocalNavConfig, args.config, args.overrides)
    cfg.split = args.split
    cfg.collision_mode = "hard"
    env = LocalNavEnv(cfg)
    if args.baseline:
        res = evaluate_baseline(env, args.baseline, args.episodes)
    else:
        policy = LocalNavActorCritic(env.schema, env.schema.obs_dim + env.privileged_dim)
        load_checkpoint(args.checkpoint, policy, env.schema)
        policy.eval()
        res = evaluate_policy(env, policy, args.episodes)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
