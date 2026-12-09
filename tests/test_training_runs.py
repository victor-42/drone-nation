"""Training-run infrastructure: curriculum bookkeeping, validation, best/final export, resume, episode plans."""
import json

import numpy as np
import pytest
import torch

from dn_learning.eval_local_nav import BaselineActor, PolicyActor, run_plan, summarize
from dn_learning.models import LocalNavActorCritic
from dn_learning.registry import find_policy, load_run
from dn_learning.train_local_nav import (
    Stage,
    TrainLocalNavConfig,
    ValidationConfig,
    effective_stages,
    stage_env_configs,
    train,
)
from dn_sim.tasks.local_nav import PRIVILEGED_DIM, LocalNavConfig, LocalNavEnv
from tests.conftest import small_scene_config


def _tiny_cfg(**kw) -> TrainLocalNavConfig:
    env = LocalNavConfig(num_envs=4, n_scenes=1, goals_per_scene=4, start_candidates=32,
                         scene=small_scene_config(num_dynamic_actors=(0, 0), furniture_per_room=(0, 1)))
    cfg = TrainLocalNavConfig(
        env=env, hidden=16, checkpoint_every=2,
        stages=[Stage("soft", 2, {"collision_mode": "soft"}),
                Stage("hard_furniture", 2, {"collision_mode": "hard", "scene.furniture_per_room": [1, 2]})],
        validation=ValidationConfig(every=2, episodes=4, num_envs=4, n_scenes=1,
                                    conditions=[ValidationConfig().conditions[0]]))
    cfg.ppo.rollout_steps = 4
    cfg.ppo.epochs = 1
    cfg.ppo.minibatches = 1
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_episode_plan_is_deterministic_and_counted_once():
    env = LocalNavEnv(LocalNavConfig(num_envs=3, n_scenes=2, goals_per_scene=4, start_candidates=32,
                                     scene=small_scene_config(), episode_s=3.0))
    plan = env.make_episode_plan(7, seed=3)
    plan2 = env.make_episode_plan(7, seed=3)
    for k in ("start", "goal", "yaw_mode", "scene"):
        assert np.array_equal(plan[k], plan2[k])
    d = np.array([env.ctg_pool[p][tuple(((s[:2] / env.res) - 0.5).round().astype(int))].item()
                  for p, s in zip(plan["pool"], plan["start"])])
    assert (d > 0.5).all()          # start and goal are apart (cost-to-go from the pool field)
    eps = run_plan(env, plan, BaselineActor("straight_shield"))
    assert all(len(v) == 7 and np.isfinite(v).all() for v in eps.values())
    s = summarize(eps)
    assert s["episodes"] == 7 and 0.0 <= s["success"][0] <= 1.0
    # same plan, a different actor: identical start conditions (paired evaluation)
    s_ = env.schema
    pol = LocalNavActorCritic(s_, s_.obs_dim + PRIVILEGED_DIM, hidden=16)
    eps2 = run_plan(env, plan, PolicyActor(pol))
    assert np.allclose(eps["ctg0"], eps2["ctg0"], atol=1e-4)


def test_stage_configs_cumulative_and_rebuild_flags():
    cfg = _tiny_cfg()
    st = effective_stages(cfg)
    p = stage_env_configs(cfg, st)
    assert p[0]["rebuild"] and p[1]["rebuild"]                       # furniture change needs a new env
    assert p[1]["env_cfg"].collision_mode == "hard" and p[1]["env_cfg"].scene.furniture_per_room == (1, 2)
    assert p[0]["env_seed"] != p[1]["env_seed"]
    cfg.stages[1].env_overrides = {"collision_mode": "hard"}
    p = stage_env_configs(cfg, effective_stages(cfg))
    assert not p[1]["rebuild"]
    cfg.iterations = 3                                                 # smoke override: last stage only
    st = effective_stages(cfg)
    assert len(st) == 1 and st[0].iterations == 3


def test_train_writes_registry_layout_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("DN_RUNS_DIR", str(tmp_path))
    cfg = _tiny_cfg()
    logger, hist = train(cfg, "unit", runs_root=tmp_path, log=lambda m: None)
    run = load_run(logger.dir)
    assert run.state == "finished" and run.status["iteration"] == 4
    stages = run.stages()
    assert [s["name"] for s in stages] == ["soft", "hard_furniture"]
    assert stages[1]["start_iter"] == 2 and stages[1]["end_iter"] == 4 and stages[1]["finished"]
    rows = [r for r in run.metrics() if "loss/value" in r]
    assert [r["step"] for r in rows] == [1, 2, 3, 4] and rows[-1]["stage"] == "hard_furniture"
    assert any("val/score" in r for r in run.metrics())
    assert len(run.evals("val_")) == 2
    names = {p.name for p in (logger.dir / "ckpt").glob("*.pt")}
    assert {"it000002.pt", "it000004.pt", "best.pt", "final.pt"} <= names
    best = run.status["best"]
    assert best["checkpoint"] == "ckpt/best.pt" and best["iteration"] in (2, 4)
    if pytest.importorskip("onnx", reason="onnx needed for export") is not None:
        assert {p.name for p in run.exports()} == {"best.onnx", "final.onnx"}
        assert find_policy("unit").name == "best.onnx"
        assert find_policy("unit:latest").name == "final.onnx"
    saved = json.loads(json.dumps(run.status))
    assert saved["final"]["checkpoint"] == "ckpt/final.pt"

    # resume: drop the last checkpoint, mark stopped, resume -> finishes with identical bookkeeping
    (logger.dir / "ckpt" / "it000004.pt").unlink()
    logger2, hist2 = train(resume=str(logger.dir), log=lambda m: None)
    assert logger2.dir == logger.dir and len(hist2) == 2
    run = load_run(logger.dir)
    assert run.state == "finished" and run.status["iteration"] == 4
    blob = torch.load(logger.dir / "ckpt" / "it000004.pt", weights_only=False)
    assert blob["extra"]["stage"] == "hard_furniture" and blob["extra"]["env_rng"] is not None
    assert any(r.get("event") == "resume" for r in run.metrics())


def test_init_from_checkpoint(tmp_path):
    cfg = _tiny_cfg()
    cfg.validation.every = 0
    cfg.stages = [Stage("a", 1, {"collision_mode": "hard"})]
    lg, _ = train(cfg, "parent", runs_root=tmp_path, log=lambda m: None)
    cfg.init_from = str(lg.dir / "ckpt" / "final.pt")
    lg2, _ = train(cfg, "child", runs_root=tmp_path, log=lambda m: None)
    st = load_run(lg2.dir).status
    assert st["state"] == "finished" and st["init_from"].endswith("final.pt")
