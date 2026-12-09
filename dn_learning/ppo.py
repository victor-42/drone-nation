"""Recurrent, asymmetric PPO for vectorised torch envs (CPU stand-in or Isaac Lab).

Design choices tied to v0 lessons (§5, §8):
  * actions normalised around the physically neutral point (zero velocity) in [-1, 1],
    exploration std initialised well inside the action range;
  * reward terms are bounded in the env; value loss is clipped and *reported*
    together with explained variance, entropy and log_std (collapse guard reads them);
  * timeouts are bootstrapped (no fake terminal), true terminals are not;
  * one rollout/eval step function: `Collector.step` is used by training and evaluation.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dn_learning.models import LocalNavActorCritic


@dataclass
class PPOConfig:
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.002
    risk_coef: float = 0.1
    lr: float = 3e-4
    max_grad_norm: float = 1.0
    desired_kl: float = 0.01          # adaptive LR (RSL-RL style); <= 0 disables
    lr_min: float = 1e-5
    lr_max: float = 1e-3


class RolloutBuffer:
    def __init__(self, T: int, N: int, obs_dim: int, critic_dim: int, act_dim: int, n_risk: int, device):
        kw = {"device": device}
        self.obs = torch.zeros(T, N, obs_dim, **kw)
        self.critic = torch.zeros(T, N, critic_dim, **kw)
        self.raw_actions = torch.zeros(T, N, act_dim, **kw)
        self.old_mean = torch.zeros(T, N, act_dim, **kw)
        self.old_log_std = torch.zeros(T, N, act_dim, **kw)
        self.logp = torch.zeros(T, N, **kw)
        self.values = torch.zeros(T, N, **kw)
        self.rewards = torch.zeros(T, N, **kw)
        self.dones = torch.zeros(T, N, **kw)
        self.risk = torch.zeros(T, N, n_risk, **kw)
        self.T, self.N = T, N
        self.h0: torch.Tensor = torch.zeros(0)
        self.advantages: torch.Tensor = torch.zeros(0)
        self.returns: torch.Tensor = torch.zeros(0)


class Collector:
    """Steps policy + env; shared by training and evaluation (lesson: eval is a mode, not a copy)."""

    def __init__(self, env, policy: LocalNavActorCritic):
        self.env, self.policy = env, policy
        self.obs = env.reset_all()
        self.h = policy.initial_state(env.n, device=env.device)
        self.episodes: list[dict] = []

    @torch.no_grad()
    def step(self, deterministic: bool = False):
        dist, h2, _ = self.policy.act_step(self.obs["policy"], self.h)
        raw = dist.mean if deterministic else dist.sample_raw()
        logp = dist.log_prob_raw(raw)
        action = torch.tanh(raw)
        prev_obs = self.obs
        self.obs, reward, done, extras = self.env.step(action)
        self.h = h2 * (1.0 - done.float())[None, :, None]
        if "episode" in extras:
            self.episodes.append({k: v.cpu() for k, v in extras["episode"].items()})
        extras["dist_mean"], extras["dist_log_std"] = dist.mean, dist.log_std
        return prev_obs, raw, logp, reward, done, extras

    def pop_episode_stats(self) -> dict:
        if not self.episodes:
            return {}
        keys = [k for k in self.episodes[0].keys() if k != "episode_id"]
        cat = {k: torch.cat([e[k] for e in self.episodes]) for k in keys}
        self.episodes = []
        out = {f"ep/{k}": float(v.float().mean()) for k, v in cat.items()}
        out["ep/count"] = int(len(next(iter(cat.values()))))
        return out


class PPO:
    def __init__(self, policy: LocalNavActorCritic, cfg: PPOConfig, device="cpu"):
        self.policy, self.cfg = policy, cfg
        self.opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
        self.lr = cfg.lr
        self.device = device

    def collect(self, collector: Collector) -> RolloutBuffer:
        c = self.cfg
        env = collector.env
        n_risk = int(self.policy.n_risk)
        buf = RolloutBuffer(c.rollout_steps, env.n, env.schema.obs_dim, collector.obs["critic"].shape[1],
                            env.schema.action_dim, n_risk, env.device)
        buf.h0 = collector.h.clone()
        for t in range(c.rollout_steps):
            prev_obs, raw, logp, reward, done, extras = collector.step()
            with torch.no_grad():
                value = self.policy.value(prev_obs["critic"])
                # time-outs are truncations, not terminals: bootstrap from the value of the *terminal*
                # observation the env returned before its auto-reset
                if extras["time_outs"].any():
                    v_term = self.policy.value(extras["terminal_critic_obs"])
                    reward = reward + c.gamma * v_term * extras["time_outs"].float()
            buf.obs[t] = prev_obs["policy"]
            buf.critic[t] = prev_obs["critic"]
            buf.raw_actions[t] = raw
            buf.old_mean[t] = extras["dist_mean"]
            buf.old_log_std[t] = extras["dist_log_std"]
            buf.logp[t] = logp
            buf.values[t] = value
            buf.rewards[t] = reward
            buf.dones[t] = done.float()
            buf.risk[t] = extras["risk_labels"]
        with torch.no_grad():
            last_value = self.policy.value(collector.obs["critic"])
        self._gae(buf, last_value)
        return buf

    def _gae(self, buf: RolloutBuffer, last_value: torch.Tensor):
        c = self.cfg
        adv = torch.zeros_like(buf.rewards)
        gae = torch.zeros(buf.N, device=buf.rewards.device)
        for t in reversed(range(buf.T)):
            next_v = last_value if t == buf.T - 1 else buf.values[t + 1]
            nonterm = 1.0 - buf.dones[t]
            delta = buf.rewards[t] + c.gamma * next_v * nonterm - buf.values[t]
            gae = delta + c.gamma * c.lam * nonterm * gae
            adv[t] = gae
        buf.advantages = adv
        buf.returns = adv + buf.values

    def update(self, buf: RolloutBuffer) -> dict:
        c = self.cfg
        N = buf.N
        adv = (buf.advantages - buf.advantages.mean()) / (buf.advantages.std() + 1e-8)
        stats = {"loss/policy": 0.0, "loss/value": 0.0, "loss/risk": 0.0, "entropy": 0.0, "kl": 0.0,
                 "clip_frac": 0.0}
        n_upd = 0
        for _ in range(c.epochs):
            perm = torch.randperm(N, device=buf.obs.device)
            epoch_kl = []
            for idx in torch.chunk(perm, min(c.minibatches, N)):
                # whole sequences per env: the hidden state starts from the rollout's h0 and is reset
                # after every done exactly like during collection
                dist, risk_logits = self.policy.act_sequence(buf.obs[:, idx], buf.h0[:, idx], buf.dones[:, idx])
                logp = dist.log_prob_raw(buf.raw_actions[:, idx])
                ratio = torch.exp(logp - buf.logp[:, idx])
                a = adv[:, idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v = self.policy.value(buf.critic[:, idx])
                v_old = buf.values[:, idx]
                v_clipped = v_old + (v - v_old).clamp(-c.value_clip, c.value_clip)
                ret = buf.returns[:, idx]
                v_loss = torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean()
                ent = dist.entropy_proxy().mean()
                risk_loss = F.binary_cross_entropy_with_logits(risk_logits, buf.risk[:, idx])
                loss = pg + c.value_coef * v_loss - c.entropy_coef * ent + c.risk_coef * risk_loss
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    # analytic KL(old || new) between the pre-tanh Gaussians (tanh is a bijection)
                    om, ols = buf.old_mean[:, idx], buf.old_log_std[:, idx]
                    nm, nls = dist.mean, dist.log_std
                    kl = (nls - ols + (torch.exp(2 * ols) + (om - nm) ** 2) / (2 * torch.exp(2 * nls)) - 0.5)
                    kl = kl.sum(-1).mean().item()
                    clip_frac = ((ratio - 1).abs() > c.clip).float().mean().item()
                epoch_kl.append(kl)
                stats["loss/policy"] += pg.item()
                stats["loss/value"] += v_loss.item()
                stats["loss/risk"] += risk_loss.item()
                stats["entropy"] += ent.item()
                stats["kl"] += kl
                stats["clip_frac"] += clip_frac
                n_upd += 1
            if c.desired_kl > 0:      # adapt once per epoch on the mean KL (not per minibatch)
                kl_epoch = sum(epoch_kl) / max(1, len(epoch_kl))
                if kl_epoch > 2 * c.desired_kl:
                    self.lr = max(c.lr_min, self.lr / 1.5)
                elif kl_epoch < c.desired_kl / 2:
                    self.lr = min(c.lr_max, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr
        stats = {k: v / max(1, n_upd) for k, v in stats.items()}
        with torch.no_grad():
            var_ret = buf.returns.var()
            stats["explained_variance"] = float(1 - (buf.returns - buf.values).var() / (var_ret + 1e-8))
            stats["log_std_mean"] = float(self.policy.current_log_std().mean())
            stats["lr"] = self.lr
            stats["reward_mean"] = float(buf.rewards.mean())
        return stats

    def state_dict(self) -> dict:
        return {"lr": self.lr, "opt": self.opt.state_dict()}

    def load_state_dict(self, d: dict):
        self.lr = d["lr"]
        self.opt.load_state_dict(d["opt"])
        for g in self.opt.param_groups:
            g["lr"] = self.lr


def train_loop(env, policy, ppo: PPO, iterations: int, logger=None, guard=None, log_every: int = 1,
               checkpoint_fn=None, checkpoint_every: int = 0) -> list[dict]:
    collector = Collector(env, policy)
    history = []
    for it in range(1, iterations + 1):
        t0 = time.time()
        buf = ppo.collect(collector)
        t1 = time.time()
        stats = ppo.update(buf)
        stats.update(collector.pop_episode_stats())
        stats["iteration"] = it
        stats["fps"] = buf.T * buf.N / max(1e-9, t1 - t0)
        stats["time/update_s"] = time.time() - t1
        history.append(stats)
        if logger is not None and it % log_every == 0:
            logger.log(stats, step=it)
        if guard is not None:
            verdict = guard.check(stats)
            if verdict:
                if logger is not None:
                    logger.log({"guard": verdict}, step=it)
                raise CollapseError(verdict)
        if checkpoint_fn is not None and checkpoint_every and it % checkpoint_every == 0:
            checkpoint_fn(it)
        if not math.isfinite(stats["loss/value"]):
            raise CollapseError("non-finite value loss")
    return history


class CollapseError(RuntimeError):
    pass
