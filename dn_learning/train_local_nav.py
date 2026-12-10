"""Train the local-nav policy with recurrent asymmetric PPO on the torch env (CPU or CUDA).

    python -m dn_learning.train_local_nav --name smoke iterations=5 env.num_envs=16
    python -m dn_learning.train_local_nav --config configs/train/local_nav_gpu.yaml --name main
    python -m dn_learning.train_local_nav --resume <run dir | run id>          # continue a stopped run

Curriculum (lesson §5): a declarative list of stages; each stage's env overrides are *cumulative* (a stage
inherits all earlier overrides). Runtime-mutable keys (collision mode, rewards, sub-goal distances, ...)
are applied to the running env; any other key (scene furniture / dynamic actors, vehicle model,
randomisation, number of scenes) rebuilds the env for that stage. The policy and optimiser carry over.

Run directory (dn_learning.registry layout), always kept up to date:
    config.yaml       effective config (the stage list as actually run, see `iterations` below)
    stages.json       [{name, index, start_iter, end_iter, overrides, rebuild, env_seed, started, finished}]
    status.json       state, iteration, stage, stage_index, best={checkpoint, metric, value, iteration}
    metrics.jsonl     one row per iteration (global iteration as `step`, with `stage`) + validation rows
    eval/val_it<N>.json   periodic held-out validation (fixed episode plan, all conditions, 95% CIs)
    ckpt/it<N>.pt, best.pt, final.pt      (resumable: optimiser, LR, RNGs incl. env RNGs, stage, iteration)
    exports/best.onnx, exports/final.onnx (deployable, schema fingerprint in the metadata)
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from dn_core.config import _coerce, apply_overrides, from_dict, load_config, load_yaml, to_dict
from dn_learning.eval_local_nav import EvalCondition, PolicyActor, default_conditions, run_plan, summarize
from dn_learning.infra import CollapseGuard, GuardConfig, RunLogger, save_checkpoint
from dn_learning.models import LocalNavActorCritic
from dn_learning.ppo import PPO, CollapseError, Collector, PPOConfig
from dn_sim.tasks.local_nav import RUNTIME_MUTABLE, LocalNavConfig, LocalNavEnv


@dataclass
class Stage:
    name: str = "hard"
    iterations: int = 100
    env_overrides: dict = field(default_factory=dict)


@dataclass
class ValidationConfig:
    every: int = 25                    # iterations between validations (0 = off)
    episodes: int = 128                # planned episodes per condition (same plan every time)
    num_envs: int = 128
    split: str = "val"
    n_scenes: int = 16
    plan_seed: int = 1
    metric: str = "success"            # best.pt = highest mean of this over all conditions
    # env overrides applied on top of the *final-stage* env config (the target task) for validation
    env_overrides: dict = field(default_factory=dict)
    conditions: list[EvalCondition] = field(default_factory=default_conditions)


@dataclass
class TrainLocalNavConfig:
    env: LocalNavConfig = field(default_factory=LocalNavConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    stages: list[Stage] = field(default_factory=lambda: [
        Stage("soft_static", 50, {"collision_mode": "soft"}),
        Stage("hard", 150, {"collision_mode": "hard"}),
    ])
    iterations: int = 0               # >0: smoke run, one stage = final task (cumulative overrides), recorded as such
    hidden: int = 128
    checkpoint_every: int = 50
    seed: int = 0
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    export_onnx: bool = True
    init_from: str = ""               # fine-tuning: policy weights from a checkpoint path or run id[:best|:latest]
    # warm start across a schema *version* bump with identical observation/action layout (e.g. a v2 2.5D/rig
    # policy -> the v3 sim-v2 env): weights only, the new run is trained and saved under the current schema
    init_from_schema_transfer: bool = False


# ----------------------------------------------------------------------------- curriculum helpers
def _apply(env_cfg: LocalNavConfig, overrides: dict):
    """Apply a stage's overrides to the *running* env config. Only fields the env reads at run time are
    allowed (RUNTIME_MUTABLE); values are type-coerced like YAML config values."""
    import dataclasses
    import typing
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


def _with_overrides(env_cfg: LocalNavConfig, overrides: dict) -> LocalNavConfig:
    ovs = [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
    return from_dict(LocalNavConfig, apply_overrides(to_dict(env_cfg), ovs))


def effective_stages(cfg: TrainLocalNavConfig) -> list[Stage]:
    if not cfg.stages:
        raise ValueError("at least one curriculum stage is required")
    if cfg.iterations > 0:      # smoke run: one stage = the final task (all stage overrides, cumulative)
        acc: dict = {}
        for s in cfg.stages:
            acc.update(s.env_overrides)
        return [Stage(cfg.stages[-1].name, cfg.iterations, acc)]
    return [copy.deepcopy(s) for s in cfg.stages]


def stage_env_configs(cfg: TrainLocalNavConfig, stages: list[Stage]) -> list[dict]:
    """Per stage: cumulative env config, whether the env must be rebuilt, and the env seed (one new seed per
    rebuild, so later stages also see new scenes). Deterministic -> resume rebuilds identical envs."""
    out, acc, prev_key, builds = [], {}, None, 0
    for st in stages:
        acc = {**acc, **st.env_overrides}
        env_cfg = _with_overrides(cfg.env, acc)
        key = json.dumps({k: v for k, v in to_dict(env_cfg).items() if k not in RUNTIME_MUTABLE and k != "seed"},
                         sort_keys=True, default=str)
        rebuild = key != prev_key
        if rebuild:
            builds += 1
        prev_key = key
        env_cfg.seed = cfg.seed + 101 * (builds - 1)
        out.append({"env_cfg": env_cfg, "rebuild": rebuild, "env_seed": env_cfg.seed, "overrides": acc})
    return out


def _rng_state(env: LocalNavEnv) -> dict:
    st = {"env_np": env.rng.bit_generator.state, "env_torch": env.tgen.get_state()}
    gen = getattr(env.vehicle, "gen", None)
    if gen is not None:
        st["vehicle"] = gen.get_state()
    return st


def _set_rng_state(env: LocalNavEnv, st: dict):
    env.rng.bit_generator.state = st["env_np"]
    env.tgen.set_state(st["env_torch"])
    if "vehicle" in st and getattr(env.vehicle, "gen", None) is not None:
        env.vehicle.gen.set_state(st["vehicle"])


# ----------------------------------------------------------------------------- validation
class Validator:
    """Fixed held-out episode plans (val split, final-stage task), evaluated deterministically."""

    def __init__(self, cfg: TrainLocalNavConfig, target_env: LocalNavConfig):
        v = cfg.validation
        self.cfg = v
        self.envs, self.plans = {}, {}
        base = _with_overrides(target_env, v.env_overrides)
        base.split, base.num_envs, base.n_scenes, base.collision_mode = v.split, v.num_envs, v.n_scenes, "hard"
        base.seed = v.plan_seed
        # small batches: eager sensing is cheap, and fewer torch.compile'd env instances per process
        # (phase3-aos7 GPU faults, ADR 0016)
        base.compile_sensing = False
        for cond in v.conditions:
            from dn_learning.eval_local_nav import translate_overrides
            ecfg = _with_overrides(base, translate_overrides(base, cond.env_overrides))
            env = LocalNavEnv(ecfg)
            self.envs[cond.name] = env
            self.plans[cond.name] = env.make_episode_plan(v.episodes, v.plan_seed)

    def run(self, policy: LocalNavActorCritic) -> dict:
        was_training = policy.training
        res = {}
        for name, env in self.envs.items():
            res[name] = summarize(run_plan(env, self.plans[name], PolicyActor(policy)))
        policy.train(was_training)
        res["score"] = float(np.mean([res[c][self.cfg.metric][0] for c in self.envs]))
        return res


# ----------------------------------------------------------------------------- trainer
def _resolve_run_dir(spec: str) -> Path:
    p = Path(spec).expanduser()
    if (p / "meta.json").exists():
        return p
    from dn_learning.registry import list_runs
    for r in list_runs("local_nav"):
        if spec in (r.id, r.name):
            return r.dir
    raise FileNotFoundError(f"no run {spec!r}")


def _latest_resumable(run_dir: Path) -> Path | None:
    cks = sorted((run_dir / "ckpt").glob("it*.pt"))
    return cks[-1] if cks else None


# settings that may be changed when resuming (prefixes). Run-time only (graph / compile / bookkeeping), plus the
# vehicle randomisation ranges - the latter changes the task from the resume point on and is logged in
# resume_overrides.txt so it can be reported.
RESUME_SAFE_OVERRIDES = ("env.cuda_graph", "env.compile_sensing", "checkpoint_every", "validation.every",
                         "env.vehicle.randomization.")


def train(cfg: TrainLocalNavConfig | None = None, name: str = "local_nav", runs_root=None,
          resume: str | Path | None = None, log=print,
          resume_overrides: list[str] | None = None) -> tuple[RunLogger, list[dict]]:
    blob = None
    if resume is not None:
        run_dir = _resolve_run_dir(str(resume))
        cfg = from_dict(TrainLocalNavConfig, load_yaml(run_dir / "config.yaml"))
        if resume_overrides:
            # e.g. env.cuda_graph=false after a GPU fault: only settings that do not change the task / curriculum
            bad = [o for o in resume_overrides
                   if not o.split("=", 1)[0].startswith(RESUME_SAFE_OVERRIDES)]
            if bad:
                raise ValueError(f"resume override(s) {bad} not allowed (allowed: {RESUME_SAFE_OVERRIDES})")
            cfg = from_dict(TrainLocalNavConfig, apply_overrides(to_dict(cfg), list(resume_overrides)))
            with open(run_dir / "resume_overrides.txt", "a") as fh:
                fh.write(f"{_dt.datetime.now().isoformat(timespec='seconds')} {' '.join(resume_overrides)}\n")
        ck = _latest_resumable(run_dir)
        if ck is None:
            raise FileNotFoundError(f"{run_dir}: no ckpt/it*.pt to resume from")
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        logger = RunLogger.reopen(run_dir)
        log(f"[train] resuming {run_dir.name} from {ck.name} (iteration {blob['extra']['iteration']})")
    assert cfg is not None
    stages = effective_stages(cfg)
    cfg = copy.deepcopy(cfg)
    cfg.stages, cfg.iterations = stages, 0          # the saved config is the curriculum as actually run
    plan = stage_env_configs(cfg, stages)
    bounds = np.cumsum([0] + [s.iterations for s in stages])
    total = int(bounds[-1])
    if blob is None:
        logger = RunLogger("local_nav", name, cfg, root=runs_root)
    start_it = int(blob["extra"]["iteration"]) if blob else 0
    stages_info = json.loads((logger.dir / "stages.json").read_text()) if (logger.dir / "stages.json").exists() \
        else [{"name": s.name, "index": i, "start_iter": int(bounds[i]), "end_iter": int(bounds[i + 1]),
               "iterations": s.iterations, "overrides": s.env_overrides, "cumulative_overrides": p["overrides"],
               "rebuild": p["rebuild"], "env_seed": p["env_seed"], "started": None, "finished": None}
              for i, (s, p) in enumerate(zip(stages, plan))]
    logger.write_json("stages.json", stages_info)

    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.env.device)
    probe = plan[0]["env_cfg"]
    schema = probe.schema
    from dn_sim.tasks.local_nav import PRIVILEGED_DIM
    policy = LocalNavActorCritic(schema, schema.obs_dim + PRIVILEGED_DIM, hidden=cfg.hidden).to(dev)
    ppo = PPO(policy, cfg.ppo, device=dev)
    guard = CollapseGuard(cfg.guard)
    best = {"metric": f"val/{cfg.validation.metric}", "value": -math.inf}
    if blob is not None:
        policy.load_state_dict(blob["model"])
        ppo.load_state_dict(blob["extra"]["ppo"])
        torch.set_rng_state(blob["extra"]["torch_rng"])
        if dev.type == "cuda" and blob["extra"].get("cuda_rng") is not None:
            torch.cuda.set_rng_state(blob["extra"]["cuda_rng"], dev)
        guard.bad = blob["extra"].get("guard_bad", 0)
        best = blob["extra"].get("best") or best
        logger.log({"event": "resume", "from_iteration": start_it}, step=start_it)
    if blob is None and cfg.init_from:
        from dn_learning.eval_local_nav import resolve_checkpoint
        from dn_learning.infra import load_checkpoint, load_weights_across_versions
        ck, _ = resolve_checkpoint(cfg.init_from)
        if cfg.init_from_schema_transfer:
            load_weights_across_versions(ck, policy, schema, map_location=dev)
        else:
            load_checkpoint(ck, policy, schema, map_location=dev)
        logger.log({"event": "init_from", "checkpoint": str(ck)}, step=0)
        logger.set_status("running", init_from=str(ck))
        log(f"[train] initialised policy from {ck}")
    validator = Validator(cfg, plan[-1]["env_cfg"]) if cfg.validation.every > 0 else None

    history: list[dict] = []
    env: LocalNavEnv | None = None
    collector: Collector | None = None
    it = start_it
    stage_idx = 0

    def extra(si):
        return {"stage": stages[si].name, "stage_index": si, "stage_overrides": stages[si].env_overrides,
                "iteration": it, "ppo": ppo.state_dict(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                "env_rng": _rng_state(env) if env is not None else None, "guard_bad": guard.bad, "best": best}

    def save(rel, si):
        save_checkpoint(logger.dir / rel, policy, schema, cfg, ppo.opt, extra(si))

    def export(tag):
        if not cfg.export_onnx:
            return None
        try:
            from dn_learning.export import export_onnx
            cpu_pol = copy.deepcopy(policy).cpu()
            return str(export_onnx(cpu_pol, logger.dir / "exports" / f"{tag}.onnx").relative_to(logger.dir))
        except Exception as e:  # export must never kill a training run
            log(f"[train] ONNX export failed: {e!r}")
            return None

    def validate(si):
        nonlocal best
        t0 = time.time()
        res = validator.run(policy)
        res.update({"iteration": it, "stage": stages[si].name, "wall_s": time.time() - t0})
        logger.write_json(f"eval/val_it{it:06d}.json", res)
        row = {"stage": stages[si].name, "val/score": res["score"], "val/wall_s": res["wall_s"]}
        for c in validator.envs:
            for k in ("success", "collision", "timeout", "avg_speed_success"):
                row[f"val/{c}/{k}"] = res[c][k][0]
        logger.log(row, step=it)
        msg = " ".join(f"{c}: succ {res[c]['success'][0]:.3f} coll {res[c]['collision'][0]:.3f}" for c in validator.envs)
        log(f"[val] it {it} {msg} ({res['wall_s']:.0f}s)")
        if res["score"] > best["value"]:
            save("ckpt/best.pt", si)
            best = {"checkpoint": "ckpt/best.pt", "metric": f"val/{cfg.validation.metric}", "value": res["score"],
                    "iteration": it, "stage": stages[si].name, "eval": f"eval/val_it{it:06d}.json"}
            onnx = export("best")
            if onnx:
                best["onnx"] = onnx
            save("ckpt/best.pt", si)      # again, so the stored 'best' record is complete
        logger.set_status("running", best=best)

    try:
        for si, st in enumerate(stages):
            stage_idx = si
            s1 = int(bounds[si + 1])
            if it >= s1:
                continue
            p = plan[si]
            if env is None or p["rebuild"]:
                t0 = time.time()
                env = None
                collector = None
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                env = LocalNavEnv(p["env_cfg"])
                log(f"[train] stage {si} '{st.name}': env built in {time.time() - t0:.0f}s "
                    f"({env.n} envs, {len(env.scenes)} scenes, {p['env_cfg'].vehicle_model})")
            else:
                _apply(env.cfg, {k: v for k, v in p["overrides"].items() if k.split(".")[0] in RUNTIME_MUTABLE})
            if blob is not None and blob["extra"].get("env_rng") and blob["extra"]["stage_index"] == si:
                _set_rng_state(env, blob["extra"]["env_rng"])
            if collector is None:
                collector = Collector(env, policy)
            if stages_info[si]["started"] is None:
                stages_info[si]["started"] = _dt.datetime.now().isoformat(timespec="seconds")
                logger.write_json("stages.json", stages_info)
            logger.set_status("running", stage=st.name, stage_index=si, iteration=it, total_iterations=total)
            while it < s1:
                it += 1
                t0 = time.time()
                buf = ppo.collect(collector)
                t1 = time.time()
                stats = ppo.update(buf)
                stats.update(collector.pop_episode_stats())
                stats.update({"iteration": it, "stage": st.name, "stage_index": si,
                              "fps": buf.T * buf.N / max(1e-9, t1 - t0), "time/collect_s": t1 - t0,
                              "time/update_s": time.time() - t1, "env_steps": it * buf.T * buf.N})
                history.append(stats)
                logger.log(stats, step=it)
                verdict = guard.check(stats)
                if verdict:
                    logger.log({"guard": verdict, "stage": st.name}, step=it)
                    raise CollapseError(verdict)
                if not math.isfinite(stats["loss/value"]):
                    raise CollapseError("non-finite value loss")
                if cfg.checkpoint_every and it % cfg.checkpoint_every == 0:
                    save(f"ckpt/it{it:06d}.pt", si)
                if validator is not None and (it % cfg.validation.every == 0 or it == total):
                    validate(si)
                if it % 5 == 0 or it == s1:
                    logger.set_status("running", stage=st.name, stage_index=si, iteration=it,
                                      last={k: stats.get(k) for k in ("ep/success", "ep/collision", "fps")})
                    log(f"[train] it {it}/{total} {st.name} succ {stats.get('ep/success', float('nan')):.3f} "
                        f"coll {stats.get('ep/collision', float('nan')):.3f} fps {stats['fps']:.0f} "
                        f"lr {stats['lr']:.2e} ev {stats['explained_variance']:.2f}")
            stages_info[si]["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
            logger.write_json("stages.json", stages_info)
        save("ckpt/final.pt", len(stages) - 1)
        fin = export("final")
        logger.set_status("finished", iteration=it, stage=stages[-1].name, best=best,
                          final={"checkpoint": "ckpt/final.pt", "onnx": fin})
    except CollapseError as e:
        logger.set_status("failed", iteration=it, reason=f"collapse guard: {e}")
        raise
    except KeyboardInterrupt:
        save(f"ckpt/it{it:06d}.pt", stage_idx)
        logger.set_status("stopped", iteration=it, reason="interrupted (checkpoint saved, resumable)")
        raise
    except Exception as e:
        logger.set_status("failed", iteration=it, reason=repr(e)[:500])
        raise
    finally:
        logger.close()
    return logger, history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="local_nav")
    ap.add_argument("--resume", default=None, help="run dir or id: continue from its latest ckpt/it*.pt")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    import signal

    def _term(signum, frame):          # screen -X quit / kill: stop cleanly with a resumable checkpoint
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    if args.resume:
        logger, history = train(resume=args.resume, log=lambda m: print(m, flush=True),
                                resume_overrides=args.overrides)
    else:
        cfg = load_config(TrainLocalNavConfig, args.config, args.overrides)
        logger, history = train(cfg, args.name, log=lambda m: print(m, flush=True))
    print(f"run dir: {logger.dir}", flush=True)
    if history:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}, flush=True)


if __name__ == "__main__":
    main()
