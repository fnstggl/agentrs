"""An EVIDENCE-ONLY scripted learner: an observation-only intake policy that D3-VERIFIES on Family A v2 intake
worlds, so that the O2 bit-equivalence evidence covers a VERIFIED verdict end to end through the learner process
(WS-REV REV_PHASE3_BUILD; lead round 2, item 8). It is NEVER a Phase 3 arm (protocol.ARM_SPECS does not list it),
never trains, and is a scripted reference, not a learner result.

Policy (per actor, from its own v5 observation only; jitted, no state, no randomness beyond the sampling key):
* carrying 2 or more units in total: REACT;
* else, matter in the cell in front: GRASP the species with the most units there;
* else explore: MOVE with probability 3/5, TURN_L or TURN_R with 1/5 each.
Its fields are resolved by name from env.observation.ObservationLayout and env.capabilities.action_space; the
log-compressed carry channels are decoded with the configuration's carry_cap.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..env.capabilities import action_space
from ..env.observation import ObservationLayout
from ..learn.base import TRACK_A_COMMON, LearnerBase
from .baselines import CoreAdapter


class ScriptedIntakeCore(LearnerBase):
    name = "scripted_intake"
    trains = False
    STATE_KEYS = ("hidden",)

    def __init__(self, cfg, seed: int = 0, **kw):
        super().__init__(cfg, seed, **kw)
        lay = ObservationLayout(cfg)
        self._matter = np.asarray([lay.grid_names.index(f"matter_{k}") for k in range(cfg.chemistry.n_species)])
        self._carry = np.asarray([lay.vec_names.index(f"carry_{k}") for k in range(cfg.chemistry.n_species)])
        self._cap = float(cfg.carry_cap)
        c = int(cfg.view) // 2
        self._front = (c - 1, c)
        sp = action_space(cfg)
        self._grasp = np.asarray(sp.ids_of("GRASP"), np.int32)
        self._react = int(sp.ids_of("REACT")[0])
        mv, tl, tr = sp.ids_of("MOVE")[0], sp.ids_of("TURN_L")[0], sp.ids_of("TURN_R")[0]
        self._explore = np.asarray([mv, mv, mv, tl, tr], np.int32)

    def init(self) -> dict:
        return {"hidden": self.initial_hidden(self.n_actors)}

    def initial_hidden(self, n: int):
        return jnp.zeros((n, 1), jnp.float32)

    def policy_params(self, ls):
        return {}

    def policy_step(self, params, hidden, obs, first, key):
        g, v = obs["grid"], obs["vec"]
        n = g.shape[0]
        m = g[:, self._front[0], self._front[1], :][:, self._matter]
        carry = jnp.sum(jnp.round(v[:, self._carry] * self._cap), -1)
        explore = jax.random.choice(key, jnp.asarray(self._explore), (n,))
        grasp = jnp.asarray(self._grasp)[jnp.argmax(m, -1)]
        act = jnp.where(carry >= 2, self._react, jnp.where(jnp.any(m > 0, -1), grasp, explore)).astype(jnp.int32)
        return hidden, act, jnp.zeros((n,), jnp.float32), jnp.zeros((n,), jnp.float32)

    def policy_value(self, params, hidden, obs, first):
        return jnp.zeros((obs["grid"].shape[0],), jnp.float32)

    def declared_priors(self) -> dict:
        return dict(TRACK_A_COMMON, learner=self.name, updates_weights=False,
                    algorithm="EVIDENCE-ONLY scripted observation-only intake policy (react when carrying 2, grasp "
                              "matter in front, explore otherwise); never a Phase 3 arm", architecture=None,
                    hyperparameters={})


class ScriptedIntake(CoreAdapter):
    """v5 wrapper of ScriptedIntakeCore (fused path; nothing to learn)."""
    name = "scripted_intake"

    def make_core(self, config, seed):
        return ScriptedIntakeCore(config, seed)
