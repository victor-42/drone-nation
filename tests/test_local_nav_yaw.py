"""Yaw mode 3 (face the commanded velocity)."""
import math

import torch

from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from tests.conftest import small_scene_config


def test_face_velocity_yaw_turns_towards_the_command():
    cfg = LocalNavConfig(num_envs=4, n_scenes=1, goals_per_scene=4, start_candidates=32, reset_noise_vel=0.0,
                         scene=small_scene_config(num_dynamic_actors=(0, 0)), yaw_face_velocity_prob=1.0,
                         collision_mode="soft", episode_s=50.0)
    env = LocalNavEnv(cfg)
    assert (env.yaw_mode == 3).all()
    # command a fixed *world* direction (+x at 0.5 m/s): the yaw must converge to it
    for _ in range(60):
        yaw = env.vehicle.yaw
        a = torch.zeros(env.n, 3)
        a[:, 0] = 0.25 * torch.cos(-yaw)
        a[:, 1] = 0.25 * torch.sin(-yaw)
        env.step(a)
    err = torch.remainder(env.vehicle.yaw + math.pi, 2 * math.pi) - math.pi
    assert (err.abs() < 0.2).all(), err

def test_default_plans_unchanged_by_the_new_mode():
    cfg = LocalNavConfig(num_envs=2, n_scenes=1, goals_per_scene=4, start_candidates=32,
                         scene=small_scene_config(num_dynamic_actors=(0, 0)))
    env = LocalNavEnv(cfg)
    p = env.make_episode_plan(5, 0)
    assert (p["yaw_mode"] < 3).all()
