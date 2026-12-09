import math

import numpy as np
import pytest
import torch

from dn_core.perception.range_map import bin_points
from dn_core.schemas import LocalNavSchema
from dn_learning.infra import CollapseGuard, RunLogger, SchemaMismatch, load_checkpoint, save_checkpoint
from dn_learning.models import CandidateScorer, LocalNavActorCritic, TanhGaussian
from dn_learning.ppo import PPO, Collector, PPOConfig, train_loop
from dn_sim.tasks.local_nav import PRIVILEGED_DIM, LocalNavConfig, LocalNavEnv
from tests.conftest import small_scene_config


@pytest.fixture(scope="module")
def env():
    cfg = LocalNavConfig(num_envs=6, n_scenes=2, scene=small_scene_config(num_dynamic_actors=(0, 1)))
    return LocalNavEnv(cfg)


def test_env_shapes_follow_schema(env):
    obs = env.reset_all()
    s = env.schema
    assert obs["policy"].shape == (env.n, s.obs_dim)
    assert obs["critic"].shape == (env.n, s.obs_dim + PRIVILEGED_DIM)
    o, r, d, ex = env.step(torch.zeros(env.n, s.action_dim))
    assert r.shape == (env.n,) and d.shape == (env.n,) and ex["risk_labels"].shape == (env.n, 16)
    assert torch.isfinite(o["policy"]).all() and torch.isfinite(o["critic"]).all()
    rng = o["policy"][:, :s.range_dim]
    assert (rng >= 0).all() and (rng <= 1.0 + 1e-6).all()


def test_env_hover_is_safe_and_wall_ram_collides(env):
    env.reset_all()
    for _ in range(20):
        _, _, d, ex = env.step(torch.zeros(env.n, 3))
        assert not d.any(), "hovering in free space must not end episodes"
    # fly at full speed in +x heading direction until something happens
    hit = torch.zeros(env.n, dtype=torch.bool)
    for _ in range(400):
        a = torch.zeros(env.n, 3)
        a[:, 0] = 1.0
        _, _, d, ex = env.step(a)
        if "episode" in ex:
            hit |= torch.zeros_like(hit)
            if (ex["episode"]["collision"] > 0).any():
                break
    else:
        pytest.fail("ramming at 2 m/s for 20 s never produced a collision")


def test_torch_binning_matches_numpy(env):
    env.reset_all()
    pts = torch.tensor([[[2.0, 0.5, 1.3], [0.0, -3.0, 1.0], [-1.0, -1.0, 1.6]]]).repeat(env.n, 1, 1)
    pos = env.vehicle.pos.clone()
    yaw = env.vehicle.yaw.clone()
    env.mem_pts.zero_()
    env.mem_valid.zero_()
    env.mem_pts[:, 0, :3] = pts + pos[:, None, :] - torch.tensor([0.0, 0.0, 0.0])
    env.mem_valid[:, 0, :3] = True
    rm_t = env._bin_memory(torch.arange(env.n), pos, yaw)[0].numpy() * env.schema.range_map.max_range
    rel = (pts[0] + pos[0] - pos[0]).numpy()
    c, s = math.cos(float(yaw[0])), math.sin(float(yaw[0]))
    rel_h = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], 1)
    rm_np, _ = bin_points(rel_h, env.schema.range_map)
    assert np.allclose(rm_t, rm_np, atol=1e-4)


def test_gru_step_and_sequence_agree(env):
    torch.manual_seed(0)
    s = env.schema
    pol = LocalNavActorCritic(s, s.obs_dim + PRIVILEGED_DIM)
    T, B = 5, 3
    obs = torch.rand(T, B, s.obs_dim)
    dones = torch.zeros(T, B)
    dones[1, 0] = 1
    dones[3, 2] = 1
    h = pol.initial_state(B)
    means = []
    for t in range(T):
        dist, h, _ = pol.act_step(obs[t], h)
        means.append(dist.mean)
        h = h * (1 - dones[t])[None, :, None]
    dist_seq, _ = pol.act_sequence(obs, pol.initial_state(B), dones)
    assert torch.allclose(torch.stack(means), dist_seq.mean, atol=1e-5)


def test_tanh_gaussian_logprob_matches_change_of_variables():
    d = TanhGaussian(torch.tensor([[0.3]]), torch.tensor([[-0.7]]))
    u = torch.tensor([[0.5]])
    base = torch.distributions.Normal(0.3, math.exp(-0.7)).log_prob(torch.tensor(0.5))
    expected = base - torch.log(1 - torch.tanh(torch.tensor(0.5)) ** 2)
    assert torch.allclose(d.log_prob_raw(u), expected.reshape(1), atol=1e-5)


def test_ppo_iteration_and_checkpoint_roundtrip(env, tmp_path):
    s = env.schema
    pol = LocalNavActorCritic(s, s.obs_dim + PRIVILEGED_DIM)
    ppo = PPO(pol, PPOConfig(rollout_steps=8, epochs=1, minibatches=2))
    hist = train_loop(env, pol, ppo, 2)
    assert len(hist) == 2 and math.isfinite(hist[-1]["loss/value"])
    path = tmp_path / "c.pt"
    save_checkpoint(path, pol, s)
    pol2 = LocalNavActorCritic(s, s.obs_dim + PRIVILEGED_DIM)
    load_checkpoint(path, pol2, s)
    for a, b in zip(pol.state_dict().values(), pol2.state_dict().values()):
        assert torch.equal(a, b)
    other = LocalNavSchema(history=2)
    with pytest.raises(SchemaMismatch):
        load_checkpoint(path, pol2, other)


def test_collector_deterministic_mode(env):
    s = env.schema
    pol = LocalNavActorCritic(s, s.obs_dim + PRIVILEGED_DIM)
    col = Collector(env, pol)
    _, raw, logp, _, _, _ = col.step(deterministic=True)
    assert raw.shape == (env.n, 3) and torch.isfinite(logp).all()


def test_collapse_guard():
    g = CollapseGuard()
    for _ in range(4):
        assert g.check({"log_std_mean": -5.0}) is None
    assert "log_std" in g.check({"log_std_mean": -5.0})
    assert g.check({"log_std_mean": -0.5}) is None


def test_run_logger_writes_index(tmp_path):
    lg = RunLogger("t", "n", LocalNavConfig(), root=tmp_path, tensorboard=False)
    lg.log({"a": 1.0}, step=1)
    lg.close()
    assert (tmp_path / "index.jsonl").read_text().count("\n") == 1
    assert (lg.dir / "config.yaml").exists() and (lg.dir / "metrics.jsonl").read_text().strip()


def test_candidate_scorer_masking_and_bc():
    from dn_core.schemas import SearchScorerSchema
    from dn_learning.train_scorer import accuracy, train_bc
    torch.manual_seed(0)
    sch = SearchScorerSchema(max_candidates=8)
    m = CandidateScorer(sch)
    rng = np.random.default_rng(0)
    M = 256
    tokens = rng.normal(size=(M, 8, sch.token_dim)).astype(np.float32)
    mask = np.ones((M, 8), dtype=bool)
    mask[:, 6:] = False
    label = tokens[:, :6, 5].argmax(1)                  # teacher: max of the "gain" feature
    glob = rng.normal(size=(M, sch.global_dim)).astype(np.float32)
    data = {"tokens": tokens, "mask": mask, "global": glob, "label": label}
    logits, v = m(torch.tensor(tokens[:2]), torch.tensor(mask[:2]), torch.tensor(glob[:2]))
    assert (logits[:, 6:] < -1e8).all() and v.shape == (2,)
    train_bc(m, data, epochs=40, lr=3e-3)
    assert accuracy(m, data) > 0.8


def test_onnx_export_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    from dn_learning.export import export_onnx
    s = LocalNavSchema()
    p = LocalNavActorCritic(s, s.obs_dim + PRIVILEGED_DIM)
    path = export_onnx(p, tmp_path / "a.onnx")
    sess = ort.InferenceSession(str(path))
    obs = np.random.default_rng(0).random((1, s.obs_dim)).astype(np.float32)
    h = np.zeros((1, 1, p.hidden), np.float32)
    a, _ = sess.run(None, {"obs": obs, "h": h})
    at, _ = p.act_deterministic(torch.tensor(obs), torch.tensor(h))
    assert np.abs(a - at.numpy()).max() < 1e-5


def test_terminal_obs_and_stage_override_rules(env):
    from dn_learning.train_local_nav import _apply
    env.reset_all()
    saw_terminal = False
    for _ in range(200):
        a = torch.zeros(env.n, 3)
        a[:, 0] = 1.0
        _, _, d, ex = env.step(a)
        if d.any():
            assert ex["terminal_critic_obs"].shape == (env.n, env.schema.obs_dim + PRIVILEGED_DIM)
            saw_terminal = True
            break
    assert saw_terminal
    _apply(env.cfg, {"collision_mode": "soft", "reward.collision": "-5"})
    assert env.cfg.collision_mode == "soft" and env.cfg.reward.collision == -5.0
    with pytest.raises(KeyError):
        _apply(env.cfg, {"num_envs": 3})
    env.cfg.collision_mode = "hard"


def test_env_cfg_is_private_copy():
    cfg = LocalNavConfig(num_envs=2, n_scenes=1, scene=small_scene_config())
    e = LocalNavEnv(cfg)
    e.cfg.collision_mode = "soft"
    assert cfg.collision_mode == "hard"


def test_reset_all_observation_is_not_blind(env):
    obs = env.reset_all()
    rng = obs["policy"][:, :env.schema.range_dim]
    assert (rng < 0.999).any(), "first observation after reset_all must contain depth returns"
