"""FusedRunner for learners whose fused core keeps EXACT counters in its own state (WS-WM: learn.wm.DreamerLite /
DreamerMPC and the PPO-family accounting wrapper learn.wm.curiosity.Accounted, behind learners.world_model_adapter /
learners.curiosity_adapter).

    res = CountedFusedRunner(learner, fe_train, RunConfig(...), evaluator=FrozenEvaluator(fe_eval, make)).run()

benchmarks.runner.FusedRunner derives gradient updates and replayed transitions from PPO arithmetic
(update_epochs x n_minibatches; (update_epochs - 1) x active) and has no imagined-transition or planning counter. A
Dreamer-style learner's replay is sampled (its re-presentations are tracked per stored sequence) and its imagination
and planning are separate work, so this runner takes, after every chunk, the DELTAS of the core's own exact counters
(`core.accounting(ls)`: learn.wm.common) for

* gradient_updates, replayed_transitions, imagined_model_transitions (ledger; never added to real experience),
* training / planning / inference FLOPs (XLA cost analysis x exact counters, the core's declared method),

and cross-checks the core's own count of real transitions against the harness's (both exact; a mismatch raises).
Everything else (rollout + update through learn.train.FusedTrainer, active-transition accounting, log-spaced
checkpoints, frozen evaluation, run record) is FusedRunner's, unchanged. A non-training core (frozen control) runs
FusedRunner's rollout-only path as is. Proposed for WS-LI to fold into FusedRunner as a core hook.
"""
from __future__ import annotations

from .runner import FusedRunner, RunConfig  # noqa: F401  (RunConfig re-exported for callers)

COUNTED = ("gradient_updates", "replayed_transitions", "imagined_model_transitions", "agent_environment_transitions",
           "training_flops", "planning_flops", "inference_flops")


class _NoPPOArithmetic:
    """Stand-in for core.hp while FusedRunner.__init__ runs: it reads hp.update_epochs / hp.n_minibatches for PPO
    arithmetic, which this runner replaces by the core's counters (0 here; the exact deltas are added per chunk)."""
    update_epochs = 1
    n_minibatches = 0

    def __init__(self, hp):
        self._hp = hp

    def __getattr__(self, name):
        return getattr(self._hp, name)


class CountedFusedRunner(FusedRunner):
    path_kind = "fused"

    def __init__(self, learner, fe, config, evaluator=None, **kw):
        core = learner.fused_core()
        if core is None or not hasattr(core, "accounting"):
            raise ValueError(f"{learner.name}: CountedFusedRunner needs a fused core with accounting(ls)")
        hp = core.hp
        core.hp = _NoPPOArithmetic(hp)
        try:
            super().__init__(learner, fe, config, evaluator, **kw)
        finally:
            core.hp = hp
        self._acct0 = self._acct() if self.trains else None
        self._acct_last = self._acct0
        self.flops_method = ("core counters (learn.wm.common): " + core.accounting(learner.state)["flops_method"]
                             if self.trains else self.flops_method)

    def _acct(self) -> dict:
        a = self.core.accounting(self.L.state)
        return {k: int(a[k]) for k in COUNTED}

    def _after_chunk(self, wall: float, active: int, metrics: dict | None) -> None:
        if self.trains:
            now = self._acct()
            d = {k: now[k] - self._acct_last[k] for k in COUNTED}
            if d["agent_environment_transitions"] != int(active):
                raise RuntimeError(f"core counted {d['agent_environment_transitions']} real transitions, the harness "
                                   f"{active}: accounting disagrees")
            self.ledger.record_update(gradient_updates=d["gradient_updates"], replayed=d["replayed_transitions"],
                                      imagined=d["imagined_model_transitions"], learner_updates=0)
            for k in ("training_flops", "planning_flops", "inference_flops"):
                self.compute[k] = float(now[k] - self._acct0[k])
            self._acct_last = now
        super()._after_chunk(wall, active, metrics)
