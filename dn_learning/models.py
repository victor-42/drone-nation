"""Policy / value networks.

LocalNavActorCritic  - asymmetric actor-critic for the local layer: a circular
                       conv encoder over the stacked 360 deg range maps, GRU
                       memory, tanh-squashed Gaussian velocity head, auxiliary
                       collision-risk head (HUST), privileged MLP critic.
CandidateScorer      - attention over candidate tokens + a global token
                       (PLAN §3.5), masked categorical over candidates.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dn_core.schemas import LocalNavSchema, SearchScorerSchema

LOG_STD_MIN, LOG_STD_MAX = -4.0, 0.5


def mlp(sizes, act=nn.ELU, out_act=None) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
        elif out_act is not None:
            layers.append(out_act())
    return nn.Sequential(*layers)


class CircularRangeEncoder(nn.Module):
    """(B, H, n_el, n_az) -> (B, out). Circular padding along azimuth, zero padding in elevation."""

    def __init__(self, history: int, n_el: int, n_az: int, out_dim: int = 128):
        super().__init__()
        self.c1 = nn.Conv2d(history, 16, kernel_size=(3, 5))
        self.c2 = nn.Conv2d(16, 32, kernel_size=(3, 5), stride=(1, 2))
        with torch.no_grad():
            n = self._conv(torch.zeros(1, history, n_el, n_az)).numel()
        self.fc = nn.Linear(n, out_dim)

    @staticmethod
    def _pad(x, kh, kw):
        x = F.pad(x, (kw // 2, kw // 2, 0, 0), mode="circular")
        return F.pad(x, (0, 0, kh // 2, kh // 2))

    def _conv(self, x):
        x = F.elu(self.c1(self._pad(x, 3, 5)))
        return F.elu(self.c2(self._pad(x, 3, 5)))

    def forward(self, x):
        return F.elu(self.fc(self._conv(x).flatten(1)))


class TanhGaussian:
    """Gaussian in pre-tanh space; actions are tanh(u). log_prob includes the tanh Jacobian."""

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor):
        self.mean, self.log_std = mean, log_std
        self.std = log_std.exp()

    def sample_raw(self) -> torch.Tensor:
        return self.mean + self.std * torch.randn_like(self.mean)

    def log_prob_raw(self, u: torch.Tensor) -> torch.Tensor:
        lp = -0.5 * ((u - self.mean) / self.std) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)
        corr = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))      # log(1 - tanh(u)^2), stable
        return (lp - corr).sum(-1)

    def entropy_proxy(self) -> torch.Tensor:
        """Entropy of the pre-tanh Gaussian (used for the entropy bonus and collapse monitoring)."""
        return (self.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1)


class LocalNavActorCritic(nn.Module):
    def __init__(self, schema: LocalNavSchema, critic_obs_dim: int, hidden: int = 128, n_risk: int = 16,
                 init_log_std: float = -0.5):
        super().__init__()
        self.schema = schema
        rm = schema.range_map
        self.enc = CircularRangeEncoder(schema.history, rm.n_el, rm.n_az, 128)
        self.pro = mlp([schema.proprio_dim, 64, 64], out_act=nn.ELU)
        self.gru = nn.GRU(128 + 64, hidden, batch_first=False)
        self.mu = mlp([hidden, 128, schema.action_dim])
        # soft-bounded log std: LOG_STD_MIN + (MAX - MIN) * sigmoid(p). A hard clamp in forward would
        # leave the parameter stuck outside the range with zero gradient (and mislead the collapse guard).
        frac = (init_log_std - LOG_STD_MIN) / (LOG_STD_MAX - LOG_STD_MIN)
        self.log_std_param = nn.Parameter(torch.full((schema.action_dim,), math.log(frac / (1 - frac))))
        self.risk = mlp([hidden, 64, n_risk])
        self.critic = mlp([critic_obs_dim, 256, 256, 128, 1])
        self.hidden = hidden
        self.n_risk = n_risk
        last = self.mu[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.bias)
        last.weight.data.mul_(0.01)

    def current_log_std(self) -> torch.Tensor:
        return LOG_STD_MIN + (LOG_STD_MAX - LOG_STD_MIN) * torch.sigmoid(self.log_std_param)

    def initial_state(self, n: int, device=None) -> torch.Tensor:
        return torch.zeros(1, n, self.hidden, device=device)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        s, rm = self.schema, self.schema.range_map
        rng = obs[..., :s.range_dim].reshape(-1, s.history, rm.n_el, rm.n_az)
        pro = obs[..., s.range_dim:].reshape(-1, s.proprio_dim)
        f = torch.cat([self.enc(rng), self.pro(pro)], dim=-1)
        return f.reshape(*obs.shape[:-1], -1)

    def act_step(self, obs: torch.Tensor, h: torch.Tensor):
        """One step for N envs: obs (N, D), h (1, N, H) -> dist, new h, risk logits."""
        f = self._features(obs)[None]
        out, h2 = self.gru(f, h)
        z = out[0]
        mean = self.mu(z)
        log_std = self.current_log_std().expand_as(mean)
        return TanhGaussian(mean, log_std), h2, self.risk(z)

    def act_sequence(self, obs: torch.Tensor, h0: torch.Tensor, dones: torch.Tensor):
        """Unroll over T steps (T, B, D) resetting the hidden state after dones (T, B)."""
        f = self._features(obs)
        T = obs.shape[0]
        h = h0
        outs = []
        for t in range(T):
            out, h = self.gru(f[t:t + 1], h)
            outs.append(out[0])
            h = h * (1.0 - dones[t].float())[None, :, None]
        z = torch.stack(outs)
        mean = self.mu(z)
        log_std = self.current_log_std().expand_as(mean)
        return TanhGaussian(mean, log_std), self.risk(z)

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor, h: torch.Tensor):
        dist, h2, _ = self.act_step(obs, h)
        return torch.tanh(dist.mean), h2


class CandidateScorer(nn.Module):
    def __init__(self, schema: SearchScorerSchema, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 privileged_dim: int = 0):
        super().__init__()
        self.schema = schema
        self.tok = mlp([schema.token_dim, d_model, d_model])
        self.glob = mlp([schema.global_dim, d_model, d_model])
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.logit = mlp([d_model, d_model, 1])
        self.value_head = mlp([d_model + privileged_dim, d_model, 1])
        self.privileged_dim = privileged_dim

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, glob: torch.Tensor,
                privileged: torch.Tensor | None = None):
        """tokens (B,K,F), mask (B,K) bool (True = valid), glob (B,G). Returns (logits (B,K), value (B,))."""
        x = torch.cat([self.glob(glob)[:, None], self.tok(tokens)], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        z = self.encoder(x, src_key_padding_mask=pad)
        logits = self.logit(z[:, 1:]).squeeze(-1).masked_fill(~mask, -1e9)
        g = z[:, 0]
        if self.privileged_dim:
            g = torch.cat([g, privileged if privileged is not None else torch.zeros(len(g), self.privileged_dim,
                                                                                     device=g.device)], -1)
        return logits, self.value_head(g).squeeze(-1)
