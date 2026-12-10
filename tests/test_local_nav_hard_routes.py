"""Hard-route curriculum weight (LocalNavConfig.hard_route_prob, ADR 0016): door / narrow-passage episodes."""
import numpy as np

from dn_learning.eval_local_nav import episode_tags
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from tests.conftest import small_scene_config


def _env(**kw):
    return LocalNavEnv(LocalNavConfig(num_envs=2, n_scenes=2, scene=small_scene_config(), **kw))


def test_hard_route_prob_zero_keeps_plans_identical():
    a, b = _env(), _env(hard_route_prob=0.0)
    pa, pb = a.make_episode_plan(32, 3), b.make_episode_plan(32, 3)
    for k in ("scene", "pool", "start", "goal", "yaw0", "vel0"):
        assert np.array_equal(pa[k], pb[k]), k


def test_hard_route_prob_one_samples_door_or_narrow_routes():
    env = _env()
    assert env.pool_start_hard.shape == env.pool_start_dist.shape
    base = env.make_episode_plan(64, 0)
    env.cfg.hard_route_prob = 1.0
    hard = env.make_episode_plan(64, 0)
    tb, th = episode_tags(env, base), episode_tags(env, hard)
    frac_b = float(np.mean(tb["door"] | tb["narrow"]))
    frac_h = float(np.mean(th["door"] | th["narrow"]))
    # pool mask and eval tags use the same definitions (room ids, clearance >= 0.5 m connectivity); the eval
    # width is grid-quantised, so allow a few disagreements
    assert frac_h >= 0.9, (frac_b, frac_h)
    assert frac_h > frac_b
