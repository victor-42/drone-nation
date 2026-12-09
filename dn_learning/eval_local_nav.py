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
import math

import numpy as np
import torch

from dn_core.config import apply_overrides, from_dict, load_config
from dn_core.interfaces import RangeMap
from dn_core.planning.local_baselines import straight_with_shield, vfh_plus
from dn_core.schemas import local_nav_schema_from_dict
from dn_core.stats import bootstrap_ci
from dn_learning.infra import SchemaMismatch, load_checkpoint
from dn_learning.models import LocalNavActorCritic
from dn_learning.ppo import Collector
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv


def _summ(eps: list[dict]) -> dict:
    cat = {k: torch.cat([e[k] for e in eps]).float().numpy() for k in eps[0]}
    return {k: bootstrap_ci(v) for k, v in cat.items()} | {"episodes": int(len(cat["success"]))}


class _Quota:
    """Fixed number of episodes *per env* (otherwise short episodes - early crashes, quick successes -
    are over-represented and time-outs under-represented)."""

    def __init__(self, n_envs: int, per_env: int):
        self.left = torch.full((n_envs,), per_env, dtype=torch.long)
        self.eps: list[dict] = []

    def add(self, extras: dict, done: torch.Tensor):
        if "episode" not in extras:
            return
        ids = torch.nonzero(done).squeeze(1).cpu()
        keep = self.left[ids] > 0
        self.left[ids[keep]] -= 1
        self.eps.append({k: v.cpu()[keep] for k, v in extras["episode"].items()})

    @property
    def finished(self) -> bool:
        return bool((self.left <= 0).all())


def evaluate_policy(env: LocalNavEnv, policy: LocalNavActorCritic, episodes: int, max_steps: int = 100000) -> dict:
    col = Collector(env, policy)
    q = _Quota(env.n, max(1, math.ceil(episodes / env.n)))
    for _ in range(max_steps):
        _, _, _, _, done, extras = col.step(deterministic=True)
        q.add(extras, done)
        if q.finished:
            break
    return _summ(q.eps)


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
    q = _Quota(env.n, max(1, math.ceil(episodes / env.n)))
    for _ in range(max_steps):
        obs, _, done, extras = env.step(baseline_action(env, obs["policy"], kind))
        q.add(extras, done)
        if q.finished:
            break
    return _summ(q.eps)


def load_policy(path: str, env: LocalNavEnv) -> LocalNavActorCritic:
    """Rebuild the policy with the hidden size / schema stored in the checkpoint."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    schema = local_nav_schema_from_dict(blob["schema"])
    if schema.fingerprint() != env.schema.fingerprint():
        raise SchemaMismatch("checkpoint schema differs from the env schema")
    hidden = (blob.get("config") or {}).get("hidden", 128)
    policy = LocalNavActorCritic(schema, schema.obs_dim + env.privileged_dim, hidden=hidden)
    load_checkpoint(path, policy, schema)
    return policy.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--baseline", choices=["straight_shield", "vfh"], default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    if args.checkpoint and args.config is None:
        # evaluate in the env the policy was trained for (saved run config), then apply CLI overrides
        blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        env_dict = dict(((blob.get("config") or {}).get("env")) or {})
        cfg = from_dict(LocalNavConfig, apply_overrides(env_dict, args.overrides))
    else:
        cfg = load_config(LocalNavConfig, args.config, args.overrides)
    cfg.split = args.split
    cfg.collision_mode = "hard"
    env = LocalNavEnv(cfg)
    if args.baseline:
        res = evaluate_baseline(env, args.baseline, args.episodes)
    else:
        res = evaluate_policy(env, load_policy(args.checkpoint, env), args.episodes)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
