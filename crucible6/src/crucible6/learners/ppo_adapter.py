"""RecurrentPPO: the v5 adapter of learn.ppo_rnn.PPORNN (recurrent PPO from random initialisation, Track A).

    L = RecurrentPPO(cfg, seed, hp=PPOHParams(...))
    benchmarks.runner.FusedRunner(L, fe, ...)        # fused path: learn.train.FusedTrainer on L.fused_core()
    a = L.act(o); L.observe(tr); L.update(budget)    # object path: core.act / core.update (learn.train.train_python)

The numerics are those of learn.ppo_rnn / learn.train unchanged: the fused path runs FusedTrainer itself (bit-
identical to calling it directly for the same seed and keys, tests/test_v5_harness.py), the object path builds the
same batch as train_python. FrozenLearner(cfg, s, hp=hp) is this learner's matched untrained control.
"""
from __future__ import annotations

from ..learn.ppo_rnn import PPOHParams, PPORNN
from .baselines import CoreAdapter


class RecurrentPPO(CoreAdapter):
    name = "recurrent_ppo"
    training_mechanisms = ("PPO clipped surrogate objective", "clipped value loss", "entropy bonus",
                           "GAE(lambda) cut at episode ends", "Adam with global-norm gradient clipping",
                           "backpropagation through time over each rollout (GRU re-run from the rollout's initial "
                           "hidden state)", "update_epochs passes over minibatches of whole actor sequences")

    def make_core(self, config, seed):
        return PPORNN(config, seed, hp=self._core_kw.get("hp") or PPOHParams())
