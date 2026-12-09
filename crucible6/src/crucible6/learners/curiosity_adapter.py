"""v5 adapters (learners.interface) for the WS-WM curiosity learners: PPO-RNN + ICM (learn.wm.icm.PPOICM) and the
existing PPO-RNN + RND (learn.rnd.PPORND), both through the numerics-preserving accounting wrapper
learn.wm.curiosity.Accounted.

The intrinsic rewards are computed by the learners from their own observations (and, for ICM, their own actions)
inside `update`; the declared environment reward of the Transition is never modified, and the update metrics keep
`reward_ext_mean` (environment signal) apart from `reward_int_raw` / `reward_int`. Model-free: no optional
capability is declared (predict_future etc. are `unavailable`, not failed). The object path and checkpoints are
those of learners.world_model_adapter.CoreLearner.
"""
from __future__ import annotations

import numpy as np

from .world_model_adapter import CoreLearner

KINDS = ("icm", "rnd")


class CuriosityLearner(CoreLearner):
    """`kind` "icm" (PPO + ICM) or "rnd" (PPO + RND); hp: learn.PPOHParams; icm / rnd: the bonus hyperparameters."""

    def __init__(self, kind: str = "icm", hp=None, icm=None, rnd=None, *, config=None, seed: int = 0):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.hp, self.icm, self.rnd = kind, hp, icm, rnd
        self.name = f"ppo_{kind}"
        self._maybe_initialize(config, seed)

    def make_core(self, config, seed: int):
        from ..learn.wm.curiosity import Accounted
        if self.kind == "icm":
            from ..learn.wm.icm import PPOICM
            return Accounted(PPOICM(config, seed, hp=self.hp, icm=self.icm))
        from ..learn.rnd import PPORND
        return Accounted(PPORND(config, seed, hp=self.hp, rnd=self.rnd))

    def per_update_spend(self, n_actors: int) -> dict:
        hp = self.core.hp
        u = self.core.flop_units()
        rows = hp.n_steps * int(n_actors)
        return {"gradient_updates": hp.update_epochs * hp.n_minibatches, "imagined_transitions": 0,
                "training_flops": rows * hp.update_epochs * (u["ac_train_row"] + u["aux_train_row"])
                + rows * u["intrinsic_row"], "planning_flops": 0}

    def external_memory(self) -> dict:
        n = self._n() or self.core.n_actors
        per = (int(np.prod(self.layout.obs_shapes["grid"])) + int(self.layout.obs_shapes["vec"][0])) * 4
        return {"kind": "on-policy rollout buffer (cleared at every update)",
                "bytes": int(self.core.hp.n_steps * n * per), "n_actors": n}

    def training_mechanisms(self) -> list:
        bonus = ("ICM: inverse model (trains phi) + forward model in phi space; bonus = forward error"
                 if self.kind == "icm" else "RND: fixed random target, trained predictor; bonus = prediction error")
        return ["recurrent PPO (clipped surrogate, two value heads: extrinsic / intrinsic, GAE)", bonus,
                "intrinsic return normalised by a running std; Adam"]


def make_curiosity_learner(name: str, config, seed: int, ppo_hp, icm=None, rnd=None):
    """A ready v5 learner for a Phase 2 arm: "ppo_icm" or "ppo_rnd". ppo_hp: the learn.PPOHParams of the recurrent-PPO
    arm it is compared with (same PPO numerics; only the learner's own curiosity bonus differs); icm / rnd: the bonus
    hyperparameters (None: learn.wm.icm.ICMHParams() / learn.rnd.RNDHParams() defaults)."""
    if name not in ("ppo_icm", "ppo_rnd"):
        raise ValueError(f"unknown curiosity learner {name!r}")
    return CuriosityLearner(name.split("_", 1)[1], ppo_hp, icm, rnd, config=config, seed=seed)
