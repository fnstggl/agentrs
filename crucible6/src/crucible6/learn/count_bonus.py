"""Episodic SimHash count bonus for population learners (declared add-on, D6-51 / D6-53 Step 1; frozen definition).

Computed by the LEARNER from its OWN observation only (env.observe output; no hidden state, no evaluator score):
* x = the agent's observation with the message fields removed - grid channels msg_*, signal_* and vec fields heard_*,
  own_utter_* (so the bonus is identical whether or not a channel delivers anything);
* code = SimHash(x) = the n_bits = 12 sign bits of P x, P a fixed Gaussian matrix drawn from the learner seed;
* n = how many times the code has occurred in this agent's CURRENT episode (per-agent counts reset at episode start);
* bonus = beta / sqrt(n), beta = 0.05, added to the PPO reward only (never to the declared signal, Y, evaluation
  outputs or evaluator metrics).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

EXCLUDED_PREFIXES = ("msg_", "signal_", "heard_", "own_utter_")
BETA = 0.05
N_BITS = 12


def kept_indices(names, exclude=EXCLUDED_PREFIXES) -> np.ndarray:
    return np.asarray([i for i, n in enumerate(names) if not any(n.startswith(p) for p in exclude)], np.int32)


class SimHashCounter:
    """grid_names / vec_names: the observation layout (schema.obs_grid_channels / obs_vec_fields); None = keep all
    (toy tasks without named fields)."""

    def __init__(self, obs_shapes: dict, grid_names=None, vec_names=None, seed: int = 0, beta: float = BETA,
                 n_bits: int = N_BITS, exclude=EXCLUDED_PREFIXES):
        V1, V2, C = (int(x) for x in obs_shapes["grid"])
        D = int(obs_shapes["vec"][0])
        self.gk = kept_indices(grid_names, exclude) if grid_names is not None else np.arange(C, dtype=np.int32)
        self.vk = kept_indices(vec_names, exclude) if vec_names is not None else np.arange(D, dtype=np.int32)
        if grid_names is not None and len(grid_names) != C or vec_names is not None and len(vec_names) != D:
            raise ValueError("observation names do not match the observation shapes")
        self.d_in = V1 * V2 * len(self.gk) + len(self.vk)
        self.beta, self.n_bits = float(beta), int(n_bits)
        self.P = np.asarray(jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(seed)), 0xC0B7),
                                              (self.n_bits, self.d_in)), np.float32)

    def features(self, grid, vec):
        """[..., V, V, C], [..., D] -> [..., d_in]: the hash input (message fields removed)."""
        g = jnp.take(jnp.asarray(grid, jnp.float32), jnp.asarray(self.gk), axis=-1)
        g = g.reshape(g.shape[:-3] + (-1,))
        v = jnp.take(jnp.asarray(vec, jnp.float32), jnp.asarray(self.vk), axis=-1)
        return jnp.concatenate([g, v], axis=-1)

    def codes(self, grid, vec):
        bits = (self.features(grid, vec) @ jnp.asarray(self.P).T) > 0                  # [..., n_bits]
        return jnp.sum(bits.astype(jnp.int32) * (2 ** jnp.arange(self.n_bits, dtype=jnp.int32)), axis=-1)

    def init_counts(self, lead_shape) -> jnp.ndarray:
        return jnp.zeros(tuple(lead_shape) + (2 ** self.n_bits,), jnp.int32)

    def step(self, counts, grid, vec, first):
        """counts [..., 2^n_bits], obs [..., V, V, C] / [..., D], first bool [...] (episode starts with this obs):
        -> (counts', bonus [...]): counts reset where first, the observation's code counted, bonus = beta/sqrt(n)."""
        counts = jnp.where(jnp.asarray(first)[..., None], 0, counts)
        c = self.codes(grid, vec)
        oh = jax.nn.one_hot(c, 2 ** self.n_bits, dtype=jnp.int32)
        counts = counts + oh
        n = jnp.sum(counts * oh, axis=-1)
        return counts, self.beta / jnp.sqrt(n.astype(jnp.float32))

    def declaration(self) -> dict:
        return {"kind": "episodic SimHash count bonus", "beta": self.beta, "n_bits": self.n_bits,
                "input": "the agent's own observation without message fields " + str(EXCLUDED_PREFIXES),
                "reset": "per agent, at each episode start", "added_to": "the PPO reward only",
                "projection": "fixed Gaussian, drawn from the learner seed", "d_in": int(self.d_in)}
