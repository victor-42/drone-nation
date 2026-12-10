"""A diverged vehicle (NaN / runaway state) ends its episode as a crash and never reaches the sensing kernels."""
import torch

from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from tests.conftest import small_scene_config


def test_diverged_vehicle_is_a_crash_and_state_stays_finite():
    env = LocalNavEnv(LocalNavConfig(num_envs=3, n_scenes=1, scene=small_scene_config(), vehicle_model="px4_like"))
    env.reset_all()
    env.vehicle.omega[1] = float("nan")
    env.vehicle.vel[2, 2] = 50.0
    obs, _, done, extras = env.step(torch.zeros(3, 3))
    assert done[1] and done[2]
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
    assert torch.isfinite(env.vehicle.pos).all() and torch.isfinite(env.vehicle.omega).all()
    ep = extras["episode"]
    assert float(ep["collision"].sum()) >= 2 and float(ep["success"].sum()) == 0
