"""Actor-critic network with a GRU core (Track A: random initialisation, no pretrained parts).

Follows purejaxrl `ppo_rnn.py` (C. Lu et al., 2022, https://github.com/luchris429/purejaxrl) and Craftax_Baselines
`ppo_rnn.py`: a ScannedRNN (flax `nn.scan` over time of a GRUCell whose carry is reset to zeros where `first` is
set), orthogonal initialisation (gain sqrt(2) for hidden layers, 0.01 for the policy head, 1.0 for the value head),
zero biases. Added here: a small conv encoder over the egocentric grid and an MLP over the internal vector
(contract 6: "conv encoder over the grid + MLP over vec + GRU core").
"""
from __future__ import annotations

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class ScannedGRU(nn.Module):
    features: int

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, x):
        ins, first = x
        carry = jnp.where(first[:, None], jnp.zeros_like(carry), carry)
        carry, y = nn.GRUCell(features=self.features)(carry, ins)
        return carry, y


class PatchConv3x3(nn.Module):
    """3x3 SAME convolution written as im2col + Dense: the 9 zero-padded shifted views are concatenated on the
    channel axis and mixed by one Dense layer. Mathematically a standard 3x3 conv with zero padding (tested against
    nn.Conv); used because XLA's CPU convolution kernels (especially their gradients) are far slower than matmuls."""
    features: int
    kernel_init: object = orthogonal(np.sqrt(2))

    @nn.compact
    def __call__(self, x):                         # x [N, V, V, C]
        V1, V2 = x.shape[1], x.shape[2]
        xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        patches = jnp.concatenate([xp[:, dy:dy + V1, dx:dx + V2, :] for dy in range(3) for dx in range(3)], axis=-1)
        return nn.Dense(self.features, kernel_init=self.kernel_init, bias_init=constant(0.0))(patches)


class ActorCriticGRU(nn.Module):
    n_actions: int
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01      # policy-head init gain (purejaxrl default 0.01 -> near-uniform initial policy)
    n_values: int = 1            # 2 for extrinsic + intrinsic value heads (RND, Burda et al. 2018)

    @nn.compact
    def __call__(self, h, grid, vec, first):
        """h f32[N, H]; grid f32[T, N, V, V, C]; vec f32[T, N, D]; first bool[T, N] -> h', logits [T,N,A], value [T,N]."""
        T, N = first.shape
        g = grid.reshape((T * N,) + grid.shape[2:]).astype(jnp.float32)
        g = nn.relu(PatchConv3x3(self.conv_channels)(g))
        g = nn.relu(PatchConv3x3(self.conv_channels)(g))
        g = g.reshape((T * N, -1))
        g = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(g))
        v = vec.reshape((T * N,) + vec.shape[2:]).astype(jnp.float32)
        v = nn.relu(nn.Dense(self.vec_hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(v))
        z = jnp.concatenate([g, v], axis=-1)
        z = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        z = z.reshape((T, N, self.hidden))
        h, z = ScannedGRU(self.hidden)(h, (z, first))
        a = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        logits = nn.Dense(self.n_actions, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0))(a)
        c = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        value = nn.Dense(self.n_values, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(c)
        return h, logits, (value[..., 0] if self.n_values == 1 else value)


def log_softmax(logits):
    return jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)


def categorical_logp(logits, actions):
    lp = log_softmax(logits)
    return jnp.take_along_axis(lp, actions[..., None].astype(jnp.int32), axis=-1)[..., 0]


def categorical_entropy(logits):
    lp = log_softmax(logits)
    return -jnp.sum(jnp.exp(lp) * lp, axis=-1)


def categorical_sample(key, logits):
    return jax.random.categorical(key, logits.astype(jnp.float32), axis=-1).astype(jnp.int32)


class FactorisedActorCriticGRU(nn.Module):
    """ActorCriticGRU with a factorised policy for v3 worlds (contract v3 6): one action head over n_actions and
    `n_sym_heads` symbol heads over 0..S (0 = silence), all on the shared GRU core; value head as ActorCriticGRU."""
    n_actions: int
    n_sym_heads: int
    n_sym: int
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01
    sym_silence_bias: float = 0.0      # declared architectural prior: initial bias of symbol 0 (silence) per head

    @nn.compact
    def __call__(self, h, grid, vec, first, return_core: bool = False):
        """-> h', action logits [T, N, A], symbol logits [T, N, n_sym_heads, n_sym], value [T, N] (and, with
        return_core, the GRU core outputs z [T, N, hidden]: the recurrent state after each step)."""
        T, N = first.shape
        g = grid.reshape((T * N,) + grid.shape[2:]).astype(jnp.float32)
        g = nn.relu(PatchConv3x3(self.conv_channels)(g))
        g = nn.relu(PatchConv3x3(self.conv_channels)(g))
        g = g.reshape((T * N, -1))
        g = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(g))
        v = vec.reshape((T * N,) + vec.shape[2:]).astype(jnp.float32)
        v = nn.relu(nn.Dense(self.vec_hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(v))
        z = jnp.concatenate([g, v], axis=-1)
        z = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        z = z.reshape((T, N, self.hidden))
        h, z = ScannedGRU(self.hidden)(h, (z, first))
        a = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        logits = nn.Dense(self.n_actions, kernel_init=orthogonal(self.head_gain), bias_init=constant(0.0))(a)
        if self.n_sym_heads > 0:
            b0 = float(self.sym_silence_bias)

            def sym_bias(key, shape, dtype=jnp.float32):
                return jnp.zeros(shape, dtype).reshape(self.n_sym_heads, self.n_sym).at[:, 0].set(b0).reshape(shape)
            sl = nn.Dense(self.n_sym_heads * self.n_sym, kernel_init=orthogonal(self.head_gain),
                          bias_init=sym_bias)(a)
            sym_logits = sl.reshape((T, N, self.n_sym_heads, self.n_sym))
        else:
            sym_logits = jnp.zeros((T, N, 0, self.n_sym), jnp.float32)
        c = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(z))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(c)
        if return_core:
            return h, logits, sym_logits, value[..., 0], z
        return h, logits, sym_logits, value[..., 0]


def obs_bins(grid, n_bins: int):
    """The learner's own coarse observation bins (contract v4 7.2 prediction targets): each grid value v (in [0, 1])
    -> 0 if v <= 0, else min(n_bins - 1, ceil(v * (n_bins - 1))). int32, same shape as grid."""
    v = jnp.clip(grid.astype(jnp.float32), 0.0, 1.0)
    return jnp.where(v <= 0.0, 0, jnp.minimum(n_bins - 1, jnp.ceil(v * (n_bins - 1)))).astype(jnp.int32)


class PredictiveFactorisedActorCriticGRU(nn.Module):
    """FactorisedActorCriticGRU plus a declared PREDICTION HEAD (contract v4 7.2, PL.predict): from the recurrent
    state after the last observation, an action-conditioned latent rollout (GRUCell over embedded planned actions)
    and a decoder give, for every window cell and grid channel, a distribution over the learner's own coarse
    observation bins `obs_bins` after h ticks. The policy outputs and their parameters are those of the base net
    (params["policy"]); the head is trained by an auxiliary loss on the agent's own experience (PopLearner)."""
    n_actions: int
    n_sym_heads: int
    n_sym: int
    grid_shape: tuple = (3, 3, 1)
    hidden: int = 128
    conv_channels: int = 32
    vec_hidden: int = 64
    head_gain: float = 0.01
    sym_silence_bias: float = 0.0
    n_bins: int = 4
    act_embed: int = 32
    dec_hidden: int = 128

    def setup(self):
        self.policy = FactorisedActorCriticGRU(self.n_actions, self.n_sym_heads, self.n_sym, self.hidden,
                                               self.conv_channels, self.vec_hidden, self.head_gain,
                                               self.sym_silence_bias)
        self.embed = nn.Embed(self.n_actions, self.act_embed)
        self.dyn = nn.GRUCell(features=self.hidden)
        self.dec1 = nn.Dense(self.dec_hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        V1, V2, C = self.grid_shape
        self.dec2 = nn.Dense(V1 * V2 * C * self.n_bins, kernel_init=orthogonal(0.01), bias_init=constant(0.0))

    def __call__(self, h, grid, vec, first):
        return self.policy(h, grid, vec, first)

    def core(self, h, grid, vec, first):
        return self.policy(h, grid, vec, first, return_core=True)

    def predict_logits(self, z, actions):
        """z [N, hidden] (recurrent state after the last observation), actions int [N, k] (planned own actions)
        -> bin logits [N, V, V, C, n_bins] for the observation after the k actions."""
        c = z
        for i in range(actions.shape[1]):
            c, _ = self.dyn(c, self.embed(actions[:, i]))
        y = nn.relu(self.dec1(c))
        V1, V2, C = self.grid_shape
        return self.dec2(y).reshape((z.shape[0], V1, V2, C, self.n_bins))

    def init_all(self, h, grid, vec, first):
        out = self.policy(h, grid, vec, first)
        self.predict_logits(h, jnp.zeros((h.shape[0], 1), jnp.int32))
        return out
