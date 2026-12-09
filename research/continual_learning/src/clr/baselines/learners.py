"""Baseline learners of Round 5 that need a thin adaptation of library code (EVAL-P5).

* ``RFRidge``      clr.analytic.AnalyticLearner (fixed ReLU random features + exact cumulative ridge, gamma = 1, or
                   exponentially discounted ridge, gamma < 1, per-sample discount) — only adds the declaration of the
                   regenerable feature-map bytes (E-B12 strict frontier). Exactness tests: tests/test_analytic.py.
* ``FreshPerTask`` clr.neural_basic.FineTune whose network AND optimiser are re-initialised at every ``end_task``:
                   the plasticity reference ("a matched fresh learner per task"). It uses the hidden boundaries
                   (setting "boundaries") and is NOT a continual learner: its rows after a task are meaningless.
* ``JointEvery``   clr.neural_basic.Joint (stores every distinct sample, re-initialises and retrains on the union) with
                   retraining at every ``retrain_every``-th boundary (``end_task``); the upper-bound reference. Uses
                   boundaries; unbounded memory (all data).
MLP + reservoir replay and DER++ are used unchanged from clr.neural_replay (Replay, DERpp).
"""
from __future__ import annotations

from typing import Optional

from ..analytic import AnalyticLearner, FeatureMap
from ..neural_basic import FineTune, Joint


class RFRidge(AnalyticLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", width: int = 512, lam: float = 1.0,
                 gamma: float = 1.0, scale: float = 1.0, seed: int = 0, name: Optional[str] = None):
        fm = FeatureMap("relu", int(in_dim), int(width), seed=int(seed), scale=float(scale))
        super().__init__(fm, int(out_dim), lam=float(lam), gamma=float(gamma),
                         classification=kind == "classification",
                         name=name or f"rf-ridge[D={width},lam={lam},g={gamma}]")

    def resources(self) -> dict:
        r = dict(super().resources())
        fm = self.fmap
        r["regenerable_bytes"] = int(fm.W.nbytes + fm.b.nbytes) if fm.W is not None else 0
        return r


class FreshPerTask(FineTune):
    uses_boundaries = True

    def __init__(self, in_dim, out_dim, kind="regression", name=None, **kw):
        super().__init__(in_dim, out_dim, kind, name=name or "fresh-per-task", **kw)

    def _consolidate(self, task_id) -> None:
        self.net.reset_parameters(self.gen)
        self.opt = self._make_opt()

    def notes(self) -> str:
        return "plasticity reference: MLP re-initialised at every boundary (uses hidden boundaries)"


class JointEvery(Joint):
    uses_boundaries = True

    def __init__(self, in_dim, out_dim, kind="regression", retrain_every: int = 1, name=None, **kw):
        self.retrain_every = max(1, int(retrain_every))
        super().__init__(in_dim, out_dim, kind, name=name or f"joint[every={retrain_every}]", **kw)

    def _consolidate(self, task_id) -> None:
        # self.n_boundaries counts boundaries BEFORE this one (incremented after _consolidate by _boundary)
        if (self.n_boundaries + 1) % self.retrain_every == 0:
            super()._consolidate(task_id)
        elif self.data_x:
            import torch
            X, Y = torch.cat(self.data_x), torch.cat(self.data_y)
            self.data_x, self.data_y = [X], [Y]

    def config(self) -> dict:
        return {**super().config(), "retrain_every": self.retrain_every}
