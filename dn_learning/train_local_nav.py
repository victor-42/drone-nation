"""Train the local-nav policy with recurrent asymmetric PPO on the torch stand-in env.

    python -m dn_learning.train_local_nav --name smoke iterations=5 env.num_envs=16
    python -m dn_learning.train_local_nav --config configs/train/local_nav_dry.yaml

The curriculum is declarative (lesson §5): a list of stages, each with a number
of iterations and dotted overrides applied to the *env* config; every
checkpoint records the stage it came from.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import torch

from dn_core.config import load_config
from dn_learning.infra import CollapseGuard, GuardConfig, RunLogger, save_checkpoint
from dn_learning.models import LocalNavActorCritic
from dn_learning.ppo import PPO, PPOConfig, train_loop
from dn_sim.tasks.local_nav import RUNTIME_MUTABLE, LocalNavConfig, LocalNavEnv


@dataclass
class Stage:
    name: str = "hard"
    iterations: int = 100
    env_overrides: dict = field(default_factory=dict)


@dataclass
class TrainLocalNavConfig:
    env: LocalNavConfig = field(default_factory=LocalNavConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    stages: list[Stage] = field(default_factory=lambda: [
        Stage("soft_static", 50, {"collision_mode": "soft"}),
        Stage("hard", 150, {"collision_mode": "hard"}),
    ])
    iterations: int = 0               # >0 overrides the stage lengths (smoke tests): one stage of this length
    hidden: int = 128
    checkpoint_every: int = 50
    seed: int = 0


def _apply(env_cfg: LocalNavConfig, overrides: dict):
    """Apply a stage's overrides to the *running* env config. Only fields the env reads at run time are
    allowed (RUNTIME_MUTABLE); values are type-coerced like YAML config values."""
    import dataclasses
    import typing

    from dn_core.config import _coerce
    for key, value in overrides.items():
        parts = key.split(".")
        if parts[0] not in RUNTIME_MUTABLE:
            raise KeyError(f"stage override {key!r} is not runtime-mutable (allowed: {RUNTIME_MUTABLE}); "
                           "changing it requires a new env")
        target = env_cfg
        for p in parts[:-1]:
            target = getattr(target, p)
        if not dataclasses.is_dataclass(target) or parts[-1] not in {f.name for f in dataclasses.fields(target)}:
            raise KeyError(f"unknown env config key {key}")
        hint = typing.get_type_hints(type(target))[parts[-1]]
        setattr(target, parts[-1], _coerce(hint, value))


def train(cfg: TrainLocalNavConfig, name: str = "local_nav", runs_root=None) -> tuple[RunLogger, list[dict]]:
    if not cfg.stages:
        raise ValueError("at least one curriculum stage is required")
    torch.manual_seed(cfg.seed)
    cfg.env.seed = cfg.seed
    env = LocalNavEnv(cfg.env)            # env keeps a private copy of cfg.env
    policy = LocalNavActorCritic(env.schema, env.schema.obs_dim + env.privileged_dim, hidden=cfg.hidden)
    ppo = PPO(policy, cfg.ppo, device=env.device)
    logger = RunLogger("local_nav", name, cfg, root=runs_root)
    guard = CollapseGuard(cfg.guard)
    stages = cfg.stages if cfg.iterations <= 0 else [Stage(cfg.stages[-1].name, cfg.iterations,
                                                           cfg.stages[-1].env_overrides)]
    history = []
    done_iters = 0

    def extra(stage, it):
        return {"stage": stage.name, "stage_overrides": stage.env_overrides, "iteration": it,
                "ppo": ppo.state_dict(), "torch_rng": torch.get_rng_state()}

    for stage in stages:
        _apply(env.cfg, stage.env_overrides)

        def ckpt(it, stage=stage, offset=done_iters):
            save_checkpoint(logger.dir / "ckpt" / f"it{offset + it:06d}.pt", policy, env.schema, cfg,
                            ppo.opt, extra(stage, offset + it))

        h = train_loop(env, policy, ppo, stage.iterations, logger=logger, guard=guard,
                       checkpoint_fn=ckpt, checkpoint_every=cfg.checkpoint_every)
        for row in h:
            row["stage"] = stage.name
        history += h
        done_iters += stage.iterations
    save_checkpoint(logger.dir / "ckpt" / "final.pt", policy, env.schema, cfg, ppo.opt,
                    extra(stages[-1], done_iters))
    logger.close()
    return logger, history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="local_nav")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(TrainLocalNavConfig, args.config, args.overrides)
    logger, history = train(cfg, args.name)
    last = history[-1]
    print(f"run dir: {logger.dir}")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in last.items()})


if __name__ == "__main__":
    main()
