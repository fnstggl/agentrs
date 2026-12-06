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
    def __call__(self, h, grid, vec, first):
        """-> h', action logits [T, N, A], symbol logits [T, N, n_sym_heads, n_sym], value [T, N]."""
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
        return h, logits, sym_logits, value[..., 0]
