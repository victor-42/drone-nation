"""Learned search scorer: imitation of a teacher planner (PLAN §3.5, Skydio-style teacher/student).

Pipeline (CPU, abstract env):
  1. collect   - run episodes, the *acting* planner is the teacher (or, with DAgger, the
                 student with probability beta), the label is always the teacher's choice;
  2. train     - masked cross-entropy over candidates (+ optional value regression later);
  3. evaluate  - wrap the model as a `Planner` and run the same baseline harness.

    python -m dn_learning.train_scorer train_episodes=40 epochs=30 teacher=classical

PPO with expert-guided dense reward (HEADER) comes after this gate, once the
student matches the teacher on held-out layouts.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dn_core.config import load_config
from dn_core.planning.candidates import build_observation
from dn_core.planning.planners import ClassicalPlanner, OraclePlanner, Planner, PlannerContext
from dn_core.schemas import SearchScorerSchema
from dn_core.stats import bootstrap_ci
from dn_learning.infra import RunLogger, load_checkpoint, save_checkpoint
from dn_learning.models import CandidateScorer
from dn_sim.scenes.indoor import seeds_for_split
from dn_sim.tasks.search_abstract import AbstractSearchEnv, SearchEnvConfig, run_episode


class LearnedPlanner(Planner):
    """Wraps a CandidateScorer as a deployable planner (greedy argmax over valid candidates)."""
    name = "learned"

    def __init__(self, model: CandidateScorer, time_budget: float, max_candidates: int, sample: bool = False):
        self.model, self.time_budget, self.K, self.sample = model, time_budget, max_candidates, sample

    @torch.no_grad()
    def select(self, ctx: PlannerContext) -> int:
        obs = build_observation(ctx.candidates, ctx.world_model, ctx.position, ctx.yaw, ctx.time,
                                self.time_budget, self.K)
        logits, _ = self.model(torch.tensor(obs["tokens"])[None], torch.tensor(obs["mask"])[None],
                               torch.tensor(obs["global"])[None])
        logits = logits[0, :len(ctx.candidates)]
        if self.sample:
            return int(torch.distributions.Categorical(logits=logits).sample())
        return int(torch.argmax(logits))


def _teacher_label(teacher: Planner, ctx: PlannerContext, env: AbstractSearchEnv) -> int:
    if isinstance(teacher, OraclePlanner):
        goal = teacher.goal(PlannerContext(ctx.time, ctx.position, ctx.yaw, ctx.candidates, ctx.world_model,
                                           env.privileged()))
        if goal is None:
            return ClassicalPlanner().select(ctx)
        d = [float(np.linalg.norm(c.position[:2] - goal.position[:2])) for c in ctx.candidates]
        return int(np.argmin(d))           # closest available candidate to the oracle's goal
    return teacher.select(ctx)


def collect(env: AbstractSearchEnv, teacher: Planner, seeds: list[int], student: Planner | None = None,
            beta: float = 0.0, rng: np.random.Generator | None = None) -> dict:
    """Returns stacked arrays tokens (M,K,F), mask (M,K), global (M,G), label (M,)."""
    rng = rng or np.random.default_rng(0)
    data = {"tokens": [], "mask": [], "global": [], "label": []}
    for seed in seeds:
        obs = env.reset(seed)
        teacher.reset(np.random.default_rng(seed))
        done = False
        while not done:
            ctx = PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm, None)
            label = _teacher_label(teacher, ctx, env)
            for k in data:
                if k != "label":
                    data[k].append(obs[k])
            data["label"].append(label)
            act = label
            if student is not None and rng.random() < beta:
                act = student.select(ctx)
            obs, _, done, _ = env.step(act)
    return {k: np.stack(v) for k, v in data.items()}


def train_bc(model: CandidateScorer, data: dict, epochs: int = 30, lr: float = 1e-3, batch: int = 64,
             val: dict | None = None, logger: RunLogger | None = None) -> list[dict]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    T = {k: torch.tensor(v) for k, v in data.items()}
    n = len(T["label"])
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot, correct = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logits, _ = model(T["tokens"][idx], T["mask"][idx], T["global"][idx])
            loss = F.cross_entropy(logits, T["label"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
            correct += int((logits.argmax(1) == T["label"][idx]).sum())
        row = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n}
        if val is not None:
            row["val_acc"] = accuracy(model, val)
        hist.append(row)
        if logger:
            logger.log(row, step=ep)
    return hist


@torch.no_grad()
def accuracy(model: CandidateScorer, data: dict) -> float:
    model.eval()
    logits, _ = model(torch.tensor(data["tokens"]), torch.tensor(data["mask"]), torch.tensor(data["global"]))
    return float((logits.argmax(1) == torch.tensor(data["label"])).float().mean())


@dataclass
class TrainScorerConfig:
    env: SearchEnvConfig = field(default_factory=lambda: SearchEnvConfig(obs_version=1))   # v1 tokens
    teacher: str = "classical"
    train_episodes: int = 40
    val_episodes: int = 12
    epochs: int = 30
    dagger_rounds: int = 0
    dagger_beta: float = 0.5
    lr: float = 1e-3
    seed: int = 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default="scorer_bc")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(TrainScorerConfig, args.config, args.overrides)
    torch.manual_seed(cfg.seed)
    env = AbstractSearchEnv(cfg.env)
    teacher = ClassicalPlanner() if cfg.teacher == "classical" else OraclePlanner()
    schema = SearchScorerSchema(max_candidates=cfg.env.candidates.max_candidates)
    model = CandidateScorer(schema)
    logger = RunLogger("search_scorer", args.name, cfg)
    t0 = time.time()
    train_seeds = seeds_for_split("train", cfg.train_episodes, start=cfg.seed * 10000)
    val_seeds = seeds_for_split("val", cfg.val_episodes)
    data = collect(env, teacher, train_seeds)
    val = collect(env, teacher, val_seeds)
    print(f"collected {len(data['label'])} train / {len(val['label'])} val decisions in {time.time() - t0:.0f}s")
    hist = train_bc(model, data, cfg.epochs, cfg.lr, val=val, logger=logger)
    for r in range(cfg.dagger_rounds):
        student = LearnedPlanner(model, cfg.env.time_budget, schema.max_candidates)
        extra = collect(env, teacher, train_seeds, student=student, beta=cfg.dagger_beta,
                        rng=np.random.default_rng(r + 1))
        data = {k: np.concatenate([data[k], extra[k]]) for k in data}
        hist += train_bc(model, data, cfg.epochs, cfg.lr, val=val, logger=logger)
    save_checkpoint(logger.dir / "ckpt" / "final.pt", model, schema, cfg)
    # closed-loop evaluation on the val seeds, paired with the teacher
    model.eval()
    learned = LearnedPlanner(model, cfg.env.time_budget, schema.max_candidates)
    rows = {"learned": [run_episode(env, learned, s) for s in val_seeds],
            "teacher": [run_episode(env, teacher if cfg.teacher == "classical" else ClassicalPlanner(), s)
                        for s in val_seeds]}
    summary = {k: {"found_fraction": bootstrap_ci([m["found_fraction"] for m in v]),
                   "time_to_all_censored": bootstrap_ci([m["time_to_all"] if m["time_to_all"] is not None
                                                         else cfg.env.time_budget for m in v])}
               for k, v in rows.items()}
    (logger.dir / "eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))
    logger.log({"final_val_acc": hist[-1].get("val_acc", float("nan"))}, step=len(hist))
    logger.close()
    print(json.dumps({"val_acc": hist[-1].get("val_acc"), "summary": summary}, indent=1))
    print(f"run dir: {logger.dir}")


def load_learned_planner(path: str | Path, time_budget: float, max_candidates: int = 32) -> LearnedPlanner:
    schema = SearchScorerSchema(max_candidates=max_candidates)
    model = CandidateScorer(schema)
    load_checkpoint(path, model, schema)
    model.eval()
    return LearnedPlanner(model, time_budget, max_candidates)


if __name__ == "__main__":
    main()
