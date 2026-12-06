"""`learn.random_policy`: uniform random actions (control). No parameters, no learning, no recurrent state."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .base import TRACK_A_COMMON, LearnerBase


class RandomPolicy(LearnerBase):
    name = "random"
    trains = False
    STATE_KEYS = ("hidden",)

    def init(self) -> dict:
        return {"hidden": self.initial_hidden(self.n_actors)}

    def initial_hidden(self, n: int):
        return jnp.zeros((n, 1), jnp.float32)          # placeholder so every learner has the same rollout carry

    def policy_params(self, ls):
        return {}

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        action = jax.random.randint(key, (n,), 0, self.n_actions, dtype=jnp.int32)
        logp = jnp.full((n,), -jnp.log(float(self.n_actions)), jnp.float32)
        return hidden, action, logp, jnp.zeros((n,), jnp.float32)

    def policy_value(self, params, hidden, obs, first):
        return jnp.zeros((obs["grid"].shape[0],), jnp.float32)

    def declared_priors(self) -> dict:
        return dict(TRACK_A_COMMON, learner=self.name, updates_weights=False,
                    algorithm="uniform random over the n_actions elementary actions (control)", architecture=None,
                    hyperparameters={})


def random_policy(cfg, seed: int = 0, **kw) -> RandomPolicy:
    return RandomPolicy(cfg, seed, **kw)
