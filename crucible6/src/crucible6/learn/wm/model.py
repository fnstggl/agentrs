"""Networks of the Dreamer-style learner (Track A: random initialisation, no pretrained parts).

RSSM-lite after DreamerV3 (Hafner, Pasukonis, Ba, Lillicrap, "Mastering diverse domains through world models",
2023), reduced for CPU:

* observation encoder: the egocentric grid through two 3x3 convolutions (`nets.PatchConv3x3`, the im2col form used by
  PPO-RNN) and a dense layer, the internal vector (symlog) through a dense layer, merged into an embedding e_t;
* recurrent dynamics: deterministic state h_t = GRU(h_{t-1}, MLP([z_{t-1}, a_{t-1}])); stochastic state z_t =
  `groups` one-hot categoricals of `classes` classes each (1% uniform mix), with a prior p(z_t | h_t) and a posterior
  q(z_t | h_t, e_t); model state s_t = [h_t, z_t];
* heads on s_t: grid reconstruction (MSE), vector reconstruction (symlog MSE); heads on (s_t, a_t): reward r_t
  (two-hot over symlog bins) and continuation 1 - done_t (Bernoulli) of the transition the action a_t starts
  (action-conditioned, so the auto-reset boundary of the vectorised environment loses no reward);
* actor pi(a | s) and critic v(s) (two-hot) on s_t.
Hidden layers: Dense -> LayerNorm -> SiLU. The actor head is initialised with gain 0.01 (near-uniform initial policy,
as PPO-RNN), the reward and critic heads with zeros (initial predictions 0, as DreamerV3).
"""
from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal, zeros

from ..nets import PatchConv3x3
from .common import symlog

F32 = jnp.float32


class Block(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.features, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        return nn.silu(nn.LayerNorm()(x))


class MLPHead(nn.Module):
    hidden: int
    out: int
    layers: int = 1
    out_gain: float | None = 1.0          # None: zero-initialised output layer

    @nn.compact
    def __call__(self, x):
        for _ in range(self.layers):
            x = Block(self.hidden)(x)
        init = zeros if self.out_gain is None else orthogonal(self.out_gain)
        return nn.Dense(self.out, kernel_init=init, bias_init=constant(0.0))(x)


class ObsEncoder(nn.Module):
    embed: int
    conv_channels: int
    vec_hidden: int

    @nn.compact
    def __call__(self, grid, vec):
        """grid [B, V, V, C], vec [B, D] -> e [B, embed]."""
        B = grid.shape[0]
        g = nn.silu(PatchConv3x3(self.conv_channels)(grid.astype(F32)))
        g = nn.silu(PatchConv3x3(self.conv_channels)(g))
        g = Block(self.embed)(g.reshape((B, -1)))
        v = Block(self.vec_hidden)(symlog(vec.astype(F32)))
        return Block(self.embed)(jnp.concatenate([g, v], -1))


class WorldModel(nn.Module):
    n_actions: int
    grid_shape: tuple
    vec_dim: int
    deter: int = 128
    groups: int = 8
    classes: int = 8
    hidden: int = 128
    embed: int = 128
    conv_channels: int = 16
    vec_hidden: int = 64
    dec_hidden: int = 256
    n_bins: int = 41
    head_in: int = 1                    # reward / continuation head input: 1 x or 2 x the model-state width

    def setup(self):
        self.encoder = ObsEncoder(self.embed, self.conv_channels, self.vec_hidden)
        self.img_in = Block(self.hidden)
        self.gru = nn.GRUCell(features=self.deter)
        self.prior_net = MLPHead(self.hidden, self.groups * self.classes)
        self.post_net = MLPHead(self.hidden, self.groups * self.classes)
        V1, V2, C = self.grid_shape
        self.dec_grid = MLPHead(self.dec_hidden, V1 * V2 * C)
        self.dec_vec = MLPHead(self.hidden, self.vec_dim)
        self.rew_head = MLPHead(self.hidden, self.n_bins, out_gain=None)
        self.cont_head = MLPHead(self.hidden, 1)

    # ---------------------------------------------------------------- pieces (all single-step, loop-free)
    def encode(self, grid, vec):
        return self.encoder(grid, vec)

    def img_step(self, h, z, a_onehot):
        """h [B, deter], z [B, G*C], a_onehot [B, A] -> h' [B, deter], prior logits [B, G, C]."""
        x = self.img_in(jnp.concatenate([z, a_onehot], -1))
        h, _ = self.gru(h, x)
        return h, self.prior_net(h).reshape(h.shape[:-1] + (self.groups, self.classes))

    def post_logits(self, h, e):
        return self.post_net(jnp.concatenate([h, e], -1)).reshape(h.shape[:-1] + (self.groups, self.classes))

    def prior_logits(self, h):
        return self.prior_net(h).reshape(h.shape[:-1] + (self.groups, self.classes))

    def decode(self, feat):
        """feat [B, deter + G*C] -> grid prediction [B, V, V, C], vector prediction in symlog space [B, D]."""
        V1, V2, C = self.grid_shape
        return self.dec_grid(feat).reshape(feat.shape[:-1] + (V1, V2, C)), self.dec_vec(feat)

    def heads(self, feat, a_onehot):
        """-> reward logits [B, n_bins], continuation logit [B]."""
        x = jnp.concatenate([feat, a_onehot], -1)
        return self.rew_head(x), self.cont_head(x)[..., 0]

    def init_all(self, grid, vec, h, z, a_onehot):
        e = self.encode(grid, vec)
        h2, _ = self.img_step(h, z, a_onehot)
        self.post_logits(h2, e)
        feat = jnp.concatenate([h2, z], -1)
        self.decode(feat)
        self.heads(jnp.concatenate([feat] * self.head_in, -1), a_onehot)
        return h2


class Actor(nn.Module):
    n_actions: int
    hidden: int = 128
    head_gain: float = 0.01

    @nn.compact
    def __call__(self, feat):
        return MLPHead(self.hidden, self.n_actions, layers=2, out_gain=self.head_gain)(feat)


class Critic(nn.Module):
    hidden: int = 128
    n_bins: int = 41

    @nn.compact
    def __call__(self, feat):
        return MLPHead(self.hidden, self.n_bins, layers=2, out_gain=None)(feat)
