"""Scripted policies used by L1-A2 (Track D: never evidence that a learner discovered anything).

* `WaitOnly`: every agent always WAITs, the inaction baseline (survives exactly E0 / basal ticks, acquires nothing).
  Same definition as `WaitOnly` in scripts/l1_run.py (L1-A's diagnostic), here a GATING control.
* `Reflex(kind)`: the reviewer's unprivileged observation-only reflexes, copied verbatim in behaviour from
  crucible6/docs/reviews/m1_evidence/l1_reflex.py (M1_REVIEW R-L1-1): "react_spam" = if carrying: REACT; elif the
  front cell holds matter: GRASP it; else 50% random MOVE/TURN, 50% WAIT; "react_alternate" = REACT / WAIT
  alternating while carrying and RELEASE what does not react. They inflate L1-A's gross ep_energy_in by cycling
  reversible pairs; L1-A2's rule must reject them.
* `Schedule`: replays a fixed action table [T, N] (tests: identical action sequences on the jax and ref harnesses).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import schema
from ..learn.base import LearnerBase


class _Scripted(LearnerBase):
    trains = False

    def init(self):
        return {"hidden": self.initial_hidden(self.n_actors)}

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), jnp.float32)

    def policy_params(self, ls):
        return {}

    def policy_value(self, params, hidden, obs, first):
        return jnp.zeros((obs["grid"].shape[0],), jnp.float32)

    def declared_priors(self):
        return {"track": "D", "learner": self.name, "note": "scripted; never evidence of learning"}


class WaitOnly(_Scripted):
    name = "wait_only"

    def policy_step(self, params, hidden, obs, first, key):
        n = obs["grid"].shape[0]
        z = jnp.zeros((n,), jnp.float32)
        return hidden, jnp.zeros((n,), jnp.int32), z, z


class Reflex(_Scripted):
    """The reviewer's reflexes (m1_evidence/l1_reflex.py `Scripted`), reading only the observation."""

    def __init__(self, cfg, seed: int, kind: str = "react_spam"):
        super().__init__(cfg, seed)
        if kind not in ("react_spam", "react_alternate"):
            raise ValueError(kind)
        self.kind = kind
        self.name = kind
        self.K, self.V = cfg.chemistry.n_species, cfg.view
        self.REACT = schema.a_react(cfg)
        self.LA0 = 5 + self.K                         # vec index of the last_action one-hot

    def policy_step(self, params, hidden, obs, first, key):
        K, c, REACT, LA0 = self.K, self.V // 2, self.REACT, self.LA0
        n = obs["grid"].shape[0]
        vec, grid = obs["vec"], obs["grid"]
        k1, k2 = jax.random.split(key)
        carrying = vec[:, 4] > 0
        last_react = vec[:, LA0 + REACT] > 0.5
        last_ok = vec[:, 2] > 0.5
        front = grid[:, c - 1, c, 3:3 + K]
        has_front = jnp.max(front, -1) > 0
        kfront = jnp.argmax(front > 0, -1).astype(jnp.int32)
        kcarry = jnp.argmax(vec[:, 5:5 + K] > 0, -1).astype(jnp.int32)
        explore = jnp.where(jax.random.uniform(k1, (n,)) < 0.5, jax.random.randint(k2, (n,), 1, 4), 0)
        if self.kind == "react_spam":
            a = jnp.where(carrying, REACT, jnp.where(has_front, 4 + kfront, explore))
        else:
            a = jnp.where(carrying,
                          jnp.where(last_react & ~last_ok, 4 + K + kcarry, jnp.where(last_react, 0, REACT)),
                          jnp.where(has_front, 4 + kfront, explore))
        z = jnp.zeros((n,), jnp.float32)
        return hidden, a.astype(jnp.int32), z, z


class Schedule(_Scripted):
    """params = {"table": int32[T, N]}; the hidden state counts steps."""
    name = "schedule"

    def policy_step(self, params, hidden, obs, first, key):
        t = hidden[0, 0].astype(jnp.int32)
        a = params["table"][jnp.minimum(t, params["table"].shape[0] - 1)]
        z = jnp.zeros((obs["grid"].shape[0],), jnp.float32)
        return hidden + 1.0, a.astype(jnp.int32), z, z
