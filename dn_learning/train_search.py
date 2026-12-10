"""Search v2 training (ADR 0012 §4): privileged teacher -> BC + DAgger student -> PPO fine-tune with an
asymmetric (privileged) critic, over a curriculum room -> flat -> large flats. CPU env workers, the
abstract env is the bottleneck (~0.3-0.5 s per decision), the model is small.

    python -m dn_learning.train_search --name v2_main --workers 14 bc.episodes=400 ppo.iterations=40
    python -m dn_learning.train_search --name v2_abl_cov --workers 14 env.belief.mode=coverage ppo.iterations=0

Run registry (dn_learning.infra.RunLogger, task 'search_v2'): config.yaml, meta.json, status.json
(state/stage/iteration/best), stages.json, metrics.jsonl, eval/val_*.json, ckpt/{bc_final,it*,best,final}.pt,
exports/{best,final}.onnx. SIGTERM saves a resumable checkpoint; --resume <run dir> continues PPO.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dn_core.config import load_config, to_dict
from dn_core.search.observation import SearchV2Schema, schema_from_dict
from dn_core.stats import bootstrap_ci
from dn_learning.infra import RunLogger, SchemaMismatch, save_checkpoint
from dn_learning.models import SearchV2Scorer

PRIVILEGED_DIM = 8          # AbstractSearchEnv.critic_features()
RNG = np.random.default_rng(0)   # minibatch shuffling; seeded from the config in main(), saved in checkpoints


# ----------------------------------------------------------------------------- config
@dataclass
class BCConfig:
    episodes: int = 300                 # teacher-driven episodes (split over the stage mix)
    dagger_rounds: int = 2
    dagger_episodes: int = 150          # per round
    dagger_beta: tuple[float, ...] = (0.5, 0.8)   # P(student acts) per round
    epochs: int = 12
    lr: float = 1e-3
    batch: int = 128
    temperature: float = 1.0            # soft labels softmax(-teacher_cost / T), metres
    stage_mix: dict = field(default_factory=lambda: {"room": 0.25, "flat": 0.5, "large": 0.25})


@dataclass
class PPOConfig:
    iterations: int = 30
    episodes_per_iter: int = 28
    stages: tuple[str, ...] = ("room", "flat", "large")
    stage_iterations: tuple[int, ...] = (6, 14, 10)
    lr: float = 1e-4
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    gamma_per_s: float = 0.995          # discount per second of mission time (semi-MDP)
    gae_lambda: float = 0.95
    entropy: float = 0.005
    value_coef: float = 0.5
    bc_coef: float = 0.05               # keep a little imitation loss towards the teacher (stability)
    target_kl: float = 0.03
    # reward (training only)
    r_found: float = 10.0
    r_all_found: float = 5.0
    r_false: float = -10.0
    r_time_per_s: float = -0.05
    r_expert: float = 0.02              # HEADER-style: -(teacher cost of choice - best teacher cost) per metre
    val_every: int = 5
    val_episodes: int = 16


@dataclass
class TrainSearchConfig:
    env_overrides: list = field(default_factory=list)  # dotted overrides of SearchEnvConfig (all stages)
    bc: BCConfig = field(default_factory=BCConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    d_model: int = 64
    seed: int = 0
    val_stage: str = "flat"


# ----------------------------------------------------------------------------- workers
_MODEL_CACHE: dict = {}


def _env_for(stage: str, env_overrides: list):
    from dn_sim.tasks.search_abstract import AbstractSearchEnv, SearchEnvConfig, stage_overrides
    cfg = load_config(SearchEnvConfig, None, stage_overrides(stage) + list(env_overrides))
    return AbstractSearchEnv(cfg)


def _model_from_bytes(blob: bytes, schema_d: dict, d_model: int):
    key = hash(blob)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        schema = schema_from_dict(schema_d)
        m = SearchV2Scorer(schema, d_model=d_model, privileged_dim=PRIVILEGED_DIM)
        m.load_state_dict(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True))
        m.eval()
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


def _obs_tensors(obs: dict):
    return (torch.from_numpy(obs["map"])[None], torch.from_numpy(obs["tokens"])[None],
            torch.from_numpy(obs["mask"])[None], torch.from_numpy(obs["global"])[None])


def episode_worker(job: dict) -> dict:
    """One episode. job: stage, env_overrides, seed, policy (bytes|None), schema, d_model, beta (P student acts),
    sample (stochastic student), labels (teacher costs), ppo (store logp/value/critic feats)."""
    torch.set_num_threads(1)
    from dn_core.planning.planners import PlannerContext
    env = _env_for(job["stage"], job["env_overrides"])
    rng = np.random.default_rng(job["seed"] + 99991)
    model = _model_from_bytes(job["policy"], job["schema"], job["d_model"]) if job.get("policy") else None
    obs = env.reset(job["seed"])
    K = env.schema.max_candidates
    rows: dict[str, list] = {k: [] for k in ("map", "tokens", "mask", "global", "tcost", "action", "logp", "value",
                                              "priv", "dt", "new_found", "new_false", "all_found", "done")}
    done, info = False, {}
    t0 = time.time()
    while not done:
        n = len(env.candidates)
        tcost = np.full(K, np.inf, dtype=np.float32)
        if job.get("labels", True):
            tcost[:n] = env.teacher_costs()[:K]
        act, logp, value = None, 0.0, 0.0
        use_student = model is not None and rng.random() < job.get("beta", 1.0)
        if model is not None:
            with torch.no_grad():
                priv = torch.from_numpy(env.critic_features())[None]
                logits, v = model.forward_with_value(*_obs_tensors(obs), privileged=priv)
            logits = logits[0, :n]
            dist = torch.distributions.Categorical(logits=logits)
            if use_student:
                a = int(dist.sample()) if job.get("sample", False) else int(torch.argmax(logits))
                act, logp, value = a, float(dist.log_prob(torch.tensor(a))), float(v[0])
        if act is None:
            ctx = PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm, None, search=env.bgrid,
                                 obs=obs, env=env)
            from dn_core.planning.planners import TeacherPlanner
            act = TeacherPlanner().select(ctx)
        for k in ("map", "tokens", "mask", "global"):
            rows[k].append(obs[k].astype(np.float16) if k == "map" else obs[k])
        rows["tcost"].append(tcost)
        rows["action"].append(act)
        rows["logp"].append(logp)
        rows["value"].append(value)
        rows["priv"].append(env.critic_features())
        obs, _, done, info = env.step(act)
        rows["dt"].append(info["dt"])
        rows["new_found"].append(info["new_found"])
        rows["new_false"].append(info["new_false"])
        rows["all_found"].append(info["done_reason"] == "all_found")
        rows["done"].append(done)
    out = {k: np.stack(v) if k in ("map", "tokens", "mask", "global", "tcost", "priv") else np.asarray(v)
           for k, v in rows.items()}
    m = info["metrics"]
    m.update({"stage": job["stage"], "wall_s": time.time() - t0})
    out["metrics"] = m
    return out


def run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [episode_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(episode_worker, jobs, chunksize=1))


def model_bytes(model) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------- BC
def stack_episodes(eps: list[dict]) -> dict:
    keys = ("map", "tokens", "mask", "global", "tcost", "action", "priv")
    return {k: np.concatenate([e[k] for e in eps]) for k in keys}


def soft_targets(tcost: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    c = torch.where(mask, tcost, torch.full_like(tcost, 1e6))
    c = c - c.min(dim=1, keepdim=True).values
    return torch.softmax(-c / temperature, dim=1)


def bc_loss(model, batch: dict, temperature: float):
    logits = model(batch["map"].float(), batch["tokens"], batch["mask"], batch["global"])
    tgt = soft_targets(batch["tcost"], batch["mask"], temperature)
    logp = torch.log_softmax(logits, dim=1)
    loss = -(tgt * logp.masked_fill(~batch["mask"], 0.0)).sum(1).mean()
    tbest = torch.where(batch["mask"], batch["tcost"], torch.full_like(batch["tcost"], 1e6)).argmin(1)
    acc = (logits.argmax(1) == tbest).float().mean()
    # regret: teacher cost of the student's choice minus the best (metres)
    chosen = batch["tcost"].gather(1, logits.argmax(1, keepdim=True))[:, 0]
    regret = (chosen - batch["tcost"].gather(1, tbest[:, None])[:, 0]).clamp(max=50.0).mean()
    return loss, acc, regret


def to_torch(data: dict, idx=None, device="cpu") -> dict:
    out = {}
    for k, v in data.items():
        a = v if idx is None else v[idx]
        t = torch.from_numpy(np.ascontiguousarray(a))
        if k == "tcost":
            t = torch.nan_to_num(t.float(), posinf=1e6)
        out[k] = t.to(device)
    return out


def train_bc(model, data: dict, cfg: BCConfig, logger: RunLogger, step0: int, device="cpu",
             val: dict | None = None) -> int:
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n = len(data["action"])
    step = step0
    for ep in range(cfg.epochs):
        model.train()
        perm = RNG.permutation(n)
        tot = acc = reg = 0.0
        for i in range(0, n, cfg.batch):
            b = to_torch(data, perm[i:i + cfg.batch], device)
            loss, a, r = bc_loss(model, b, cfg.temperature)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            k = len(b["action"])
            tot += loss.item() * k
            acc += a.item() * k
            reg += r.item() * k
        row = {"phase": "bc", "epoch": ep, "bc_loss": tot / n, "bc_acc": acc / n, "bc_regret_m": reg / n, "n": n}
        if val is not None:
            model.eval()
            with torch.no_grad():
                vl, va, vr = bc_loss(model, to_torch(val, device=device), cfg.temperature)
            row.update(val_bc_loss=float(vl), val_bc_acc=float(va), val_bc_regret_m=float(vr))
        logger.log(row, step=step)
        print(json.dumps(row), flush=True)
        step += 1
    model.eval()
    return step


def stage_jobs(mix: dict, n: int, seed0: int, split: str = "train") -> list[tuple[str, int]]:
    from dn_sim.scenes.indoor import seeds_for_split
    out = []
    names = list(mix)
    counts = [int(round(n * mix[s])) for s in names]
    counts[-1] = n - sum(counts[:-1])
    for s, c in zip(names, counts):
        out += [(s, sd) for sd in seeds_for_split(split, c, start=seed0 + 100000 * (1 + names.index(s)))]
    return out


# ----------------------------------------------------------------------------- PPO
def ppo_targets(ep: dict, cfg: PPOConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rewards, advantages and returns for one episode (semi-MDP: discount gamma^dt)."""
    T = len(ep["action"])
    tc = ep["tcost"]
    a = ep["action"]
    best = np.min(np.where(np.isfinite(tc), tc, 1e6), axis=1)
    chosen = tc[np.arange(T), a]
    regret = np.clip(np.where(np.isfinite(chosen), chosen, best) - best, 0, 30)
    r = (cfg.r_found * ep["new_found"] + cfg.r_false * ep["new_false"] + cfg.r_all_found * ep["all_found"]
         + cfg.r_time_per_s * ep["dt"] - cfg.r_expert * regret)
    v = ep["value"]
    adv = np.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        g = cfg.gamma_per_s ** ep["dt"][t]
        v_next = 0.0 if t == T - 1 else v[t + 1]      # episode ends: time budget / all found (terminal)
        delta = r[t] + g * v_next - v[t]
        last = delta + g * cfg.gae_lambda * last
        adv[t] = last
    return adv, adv + v, r


def ppo_update(model, opt, eps: list[dict], cfg: PPOConfig, device="cpu") -> dict:
    advs, rets = [], []
    for e in eps:
        a, r, _ = ppo_targets(e, cfg)
        advs.append(a)
        rets.append(r)
    data = stack_episodes(eps)
    data["adv"] = np.concatenate(advs).astype(np.float32)
    data["ret"] = np.concatenate(rets).astype(np.float32)
    data["logp"] = np.concatenate([e["logp"] for e in eps]).astype(np.float32)
    data["action"] = data["action"].astype(np.int64)
    data["adv"] = (data["adv"] - data["adv"].mean()) / (data["adv"].std() + 1e-8)
    n = len(data["action"])
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "n": n}
    cnt = 0
    model.train()
    for _ in range(cfg.epochs):
        perm = RNG.permutation(n)
        kl_epoch = []
        for i in range(0, n, cfg.minibatch):
            b = to_torch(data, perm[i:i + cfg.minibatch], device)
            logits, v = model.forward_with_value(b["map"].float(), b["tokens"], b["mask"], b["global"],
                                                 privileged=b["priv"])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(b["action"])
            ratio = torch.exp(logp - b["logp"])
            pg = -torch.min(ratio * b["adv"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b["adv"]).mean()
            vf = F.smooth_l1_loss(v, b["ret"])
            ent = dist.entropy().mean()
            tgt = soft_targets(b["tcost"], b["mask"], 1.0)
            bc = -(tgt * torch.log_softmax(logits, 1).masked_fill(~b["mask"], 0.0)).sum(1).mean()
            loss = pg + cfg.value_coef * vf - cfg.entropy * ent + cfg.bc_coef * bc
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kl = float((b["logp"] - logp).mean())
                kl_epoch.append(kl)
                stats["clipfrac"] += float(((ratio - 1).abs() > cfg.clip).float().mean())
            stats["pg"] += float(pg)
            stats["vf"] += float(vf)
            stats["ent"] += float(ent)
            stats["kl"] += kl
            cnt += 1
        if np.mean(kl_epoch) > cfg.target_kl:
            break
    model.eval()
    out = {k: (v / max(1, cnt) if k != "n" else v) for k, v in stats.items()}
    ret = data["ret"]
    vals = np.concatenate([e["value"] for e in eps])
    out["explained_variance"] = float(1 - np.var(ret - vals) / (np.var(ret) + 1e-8))
    return out


def summarize_metrics(ms: list[dict], budget_by_stage: dict) -> dict:
    tta = [m["time_to_all"] if m["time_to_all"] is not None else budget_by_stage[m["stage"]] for m in ms]
    return {"episodes": len(ms), "found_fraction": bootstrap_ci([m["found_fraction"] for m in ms]),
            "time_to_all_censored": bootstrap_ci(tta), "median_time_to_all": float(np.median(tta)),
            "false_confirms": bootstrap_ci([m["false_confirms"] for m in ms])}


# ----------------------------------------------------------------------------- main
class _Stop(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="search_v2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="device for BC / PPO updates (env workers are CPU)")
    ap.add_argument("--resume", default=None, help="run dir: continue PPO from its last checkpoint")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(TrainSearchConfig, args.config, args.overrides)
    torch.manual_seed(cfg.seed)
    RNG.bit_generator.state = np.random.default_rng(cfg.seed).bit_generator.state
    from dn_sim.tasks.search_abstract import SearchEnvConfig, stage_overrides
    budgets = {s: load_config(SearchEnvConfig, None, stage_overrides(s) + list(cfg.env_overrides)).time_budget
               for s in ("room", "flat", "large")}
    env0 = _env_for("flat", cfg.env_overrides)
    schema: SearchV2Schema = env0.schema
    model = SearchV2Scorer(schema, d_model=cfg.d_model, privileged_dim=PRIVILEGED_DIM).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ppo.lr)
    it0, step = 0, 0
    best = {"value": math.inf, "iteration": None}
    if args.resume:
        logger = RunLogger.reopen(args.resume)
        ck = sorted((logger.dir / "ckpt").glob("it*.pt"))
        blob = torch.load(ck[-1] if ck else logger.dir / "ckpt" / "bc_final.pt", map_location="cpu", weights_only=False)
        if blob["schema_fingerprint"] != schema.fingerprint():
            raise SchemaMismatch("resume: schema changed")
        model.load_state_dict(blob["model"])
        if blob.get("optimizer"):
            opt.load_state_dict(blob["optimizer"])
        ex = blob.get("extra", {})
        it0, step, best = ex.get("iteration", 0), ex.get("step", 0), ex.get("best", best)
        if "rng" in ex:
            torch.set_rng_state(ex["rng"]["torch"])
            RNG.bit_generator.state = ex["rng"]["numpy"]
        print(f"resumed {logger.dir} at iteration {it0}", flush=True)
    else:
        logger = RunLogger("search_v2", args.name, cfg)
    logger.write_json("schema.json", schema.as_dict())

    def save(name: str, iteration: int):
        save_checkpoint(logger.dir / "ckpt" / f"{name}.pt", model, schema, cfg, optimizer=opt,
                        extra={"iteration": iteration, "step": step, "best": best, "d_model": cfg.d_model,
                               "privileged_dim": PRIVILEGED_DIM,
                               "rng": {"torch": torch.get_rng_state(), "numpy": RNG.bit_generator.state}})

    def on_term(signum, frame):
        raise _Stop()
    signal.signal(signal.SIGTERM, on_term)

    stages_log = []
    val_jobs_seeds = stage_jobs({cfg.val_stage: 1.0}, cfg.ppo.val_episodes, 0, split="val")

    def val_eval(tag: str) -> dict:
        jobs = [{"stage": s, "env_overrides": cfg.env_overrides, "seed": sd, "policy": model_bytes(model),
                 "schema": schema.as_dict(), "d_model": cfg.d_model, "beta": 1.0, "sample": False, "labels": False}
                for s, sd in val_jobs_seeds]
        eps = run_jobs(jobs, args.workers)
        summ = summarize_metrics([e["metrics"] for e in eps], budgets)
        logger.write_json(f"eval/val_{tag}.json", {"summary": summ, "rows": [e["metrics"] for e in eps]})
        return summ

    try:
        if not args.resume:
            # ---------------- BC from the privileged teacher, then DAgger
            logger.set_status("running", stage="bc", iteration=0)
            stages_log.append({"stage": "bc", "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
            logger.write_json("stages.json", stages_log)
            t0 = time.time()
            jobs = [{"stage": s, "env_overrides": cfg.env_overrides, "seed": sd, "policy": None, "labels": True}
                    for s, sd in stage_jobs(cfg.bc.stage_mix, cfg.bc.episodes, cfg.seed * 10_000_000)]
            eps = run_jobs(jobs, args.workers)
            vjobs = [{"stage": s, "env_overrides": cfg.env_overrides, "seed": sd, "policy": None, "labels": True}
                     for s, sd in stage_jobs(cfg.bc.stage_mix, max(8, cfg.bc.episodes // 10), 0, split="val")]
            val_eps = run_jobs(vjobs, args.workers)
            data, val = stack_episodes(eps), stack_episodes(val_eps)
            teacher_summ = summarize_metrics([e["metrics"] for e in eps], budgets)
            logger.write_json("eval/teacher_train.json", {"summary": teacher_summ})
            print(f"teacher data: {len(data['action'])} decisions from {len(eps)} episodes in "
                  f"{time.time() - t0:.0f}s; teacher {json.dumps(teacher_summ)}", flush=True)
            step = train_bc(model, data, cfg.bc, logger, step, device=args.device, val=val)
            for r in range(cfg.bc.dagger_rounds):
                beta = cfg.bc.dagger_beta[min(r, len(cfg.bc.dagger_beta) - 1)]
                jobs = [{"stage": s, "env_overrides": cfg.env_overrides, "seed": sd, "policy": model_bytes(model),
                         "schema": schema.as_dict(), "d_model": cfg.d_model, "beta": beta, "sample": False,
                         "labels": True}
                        for s, sd in stage_jobs(cfg.bc.stage_mix, cfg.bc.dagger_episodes,
                                                cfg.seed * 10_000_000 + 5_000_000 + r * 1_000_000)]
                new = run_jobs(jobs, args.workers)
                summ = summarize_metrics([e["metrics"] for e in new], budgets)
                logger.log({"phase": "dagger", "round": r, "beta": beta,
                            "median_time_to_all": summ["median_time_to_all"],
                            "found_fraction": summ["found_fraction"][0]}, step=step)
                print(f"dagger round {r} beta {beta}: {json.dumps(summ)}", flush=True)
                newd = stack_episodes(new)
                data = {k: np.concatenate([data[k], newd[k]]) for k in data}
                step = train_bc(model, data, cfg.bc, logger, step, device=args.device, val=val)
            del data
            save("bc_final", 0)
            from dn_learning.export_search import export_scorer_onnx
            export_scorer_onnx(model, logger.dir / "exports" / "bc_final.onnx")
            summ = val_eval("bc_final")
            best = {"value": summ["median_time_to_all"], "iteration": 0, "checkpoint": "bc_final",
                    "metric": "val median time_to_all (censored)"}
            save("best", 0)
            export_scorer_onnx(model, logger.dir / "exports" / "best.onnx")
            logger.set_status("running", stage="bc_done", iteration=0, best=best)
            print(f"BC val: {json.dumps(summ)}", flush=True)

        # ---------------- PPO fine-tune with the privileged critic, curriculum over stages
        p = cfg.ppo
        bounds = np.cumsum(p.stage_iterations)
        for it in range(it0, p.iterations):
            it0 = it                      # for the SIGTERM checkpoint
            stage = p.stages[int(min(np.searchsorted(bounds, it, side="right"), len(p.stages) - 1))]
            if not stages_log or stages_log[-1]["stage"] != stage:
                stages_log.append({"stage": stage, "iteration": it, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
                logger.write_json("stages.json", stages_log)
            t0 = time.time()
            jobs = [{"stage": stage, "env_overrides": cfg.env_overrides, "seed": sd, "policy": model_bytes(model),
                     "schema": schema.as_dict(), "d_model": cfg.d_model, "beta": 1.0, "sample": True, "labels": True}
                    for _, sd in stage_jobs({stage: 1.0}, p.episodes_per_iter,
                                            cfg.seed * 10_000_000 + 20_000_000 + it * 10_000)]
            eps = run_jobs(jobs, args.workers)
            # value targets need the critic's values at collection time (stored per decision)
            stats = ppo_update(model, opt, eps, p, device=args.device)
            summ = summarize_metrics([e["metrics"] for e in eps], budgets)
            row = {"phase": "ppo", "iteration": it, "stage": stage, "wall_s": time.time() - t0,
                   "train_median_time_to_all": summ["median_time_to_all"],
                   "train_found_fraction": summ["found_fraction"][0],
                   "train_false_confirms": summ["false_confirms"][0], **stats}
            logger.log(row, step=step)
            step += 1
            print(json.dumps(row), flush=True)
            logger.set_status("running", stage=stage, iteration=it + 1, best=best)
            if (it + 1) % p.val_every == 0 or it + 1 == p.iterations:
                save(f"it{it + 1:04d}", it + 1)
                vs = val_eval(f"it{it + 1:04d}")
                logger.log({"phase": "val", "iteration": it + 1, "val_median_time_to_all": vs["median_time_to_all"],
                            "val_found_fraction": vs["found_fraction"][0]}, step=step)
                if vs["median_time_to_all"] < best["value"]:
                    best = {"value": vs["median_time_to_all"], "iteration": it + 1, "checkpoint": f"it{it + 1:04d}",
                            "metric": "val median time_to_all (censored)"}
                    save("best", it + 1)
                    from dn_learning.export_search import export_scorer_onnx
                    export_scorer_onnx(model, logger.dir / "exports" / "best.onnx")
                logger.set_status("running", stage=stage, iteration=it + 1, best=best)
        save("final", p.iterations)
        from dn_learning.export_search import export_scorer_onnx
        export_scorer_onnx(model, logger.dir / "exports" / "final.onnx")
        logger.set_status("finished", best=best)
    except (_Stop, KeyboardInterrupt):
        save("it_stopped", it0)
        logger.set_status("stopped")
        print("stopped; resumable checkpoint written", flush=True)
    except Exception:
        logger.set_status("failed")
        raise
    finally:
        logger.close()
    print(f"run dir: {logger.dir}", flush=True)
    return logger.dir


def load_scorer(path: str | Path) -> tuple[SearchV2Scorer, SearchV2Schema, dict]:
    """Load a search-v2 checkpoint (schema from the checkpoint; refuses unknown schema versions)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = blob["schema"]
    if sd.get("name") != "search_v2":
        raise SchemaMismatch(f"not a search_v2 checkpoint: {sd}")
    schema = schema_from_dict(sd)
    if schema.fingerprint() != blob["schema_fingerprint"] or schema.version != SearchV2Schema().version:
        raise SchemaMismatch(f"schema mismatch: {sd}")
    ex = blob.get("extra", {})
    model = SearchV2Scorer(schema, d_model=ex.get("d_model", 64), privileged_dim=ex.get("privileged_dim", PRIVILEGED_DIM))
    model.load_state_dict(blob["model"])
    model.eval()
    return model, schema, blob.get("config") or {}


def torch_score_fn(model: SearchV2Scorer):
    @torch.no_grad()
    def fn(obs: dict) -> np.ndarray:
        return model(*_obs_tensors(obs))[0].numpy()
    return fn


if __name__ == "__main__":
    main()


__all__ = ["main", "load_scorer", "torch_score_fn", "episode_worker", "bc_loss", "ppo_targets", "to_dict"]
