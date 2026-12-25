"""Privileged experiment choice. For diagnosis and for training targets on training worlds only; never part of an evaluated learner.

At every step the planner tries each candidate experiment in the real (training) world, updates a copy of the belief with the result and measures the true error on a separate
set of questions. Its score is an upper bound for what any one-step chooser can gain with this updater, and its branches are honest labels for a value function.
"""
from __future__ import annotations

import numpy as np
import torch

from . import worlds as W
from .core import rng_of
from .episodes import _run_arrays
from .neural_agent import NeuralAgent


class Planner(NeuralAgent):
    """``depth`` 1: error right after the probe. 2: after one more probe chosen by the learner's own rule (what the probe makes possible)."""

    def __init__(self, model, lab, rng, world, judge, n=16, depth=1, per_price=True, keep=False, **kw):
        super().__init__(model, lab, rng, "disagree", n, **kw)
        self.world, self.judge, self.depth, self.per_price, self.branches = world, judge, depth, per_price, [] if keep else None

    def _measure(self, a, r, spent):
        w = self.world
        x, y = w.simulate([a], w.T, w.regime_at(spent), rng=r)
        tr = W.canon(self.spec, [a], w.T)
        tr["y"] = y + r.normal(0, 1, y.shape) * w.sigma
        tr["x"] = None if x is None else x + r.normal(0, 1, x.shape) * 0.3 * w.sigma
        return _run_arrays(tr, self.spec["N"], self.spec["T"])

    def _error(self, tabs, spent):
        """True error of several beliefs at once on the planner's own questions."""
        from .neural_agent import planned
        c, T, q = self.judge.canon, self.world.T_long, len(tabs)
        p = planned(c, T)
        B = len(p["y0"])
        X, Y = self.m.rollout(tabs.repeat_interleave(B, 0), {k: v.repeat((q,) + (1,) * (v.dim() - 1)) for k, v in p.items()}, T, self.spec["dt"])
        reg = self.world.regime_at(spent)
        return np.array([self.judge.errors(None if X is None else X[..., i * B:(i + 1) * B], Y[..., i * B:(i + 1) * B], reg).mean() for i in range(q)])

    def _after(self, runs):
        """Beliefs after each of several alternative next runs."""
        keep, n = self.runs, len(self.runs)
        self.runs = keep + runs
        t = self._belief([list(range(n)) + [n + i] for i in range(len(runs))])
        self.runs = keep
        return t

    def choose(self):
        left = self.spec["budget"] - self.lab.spent()
        acts = [a for a in self.lab.sample(self.rng, self.n) if a["price"] <= left]
        if not acts:
            return None
        sp = self.lab.spent()
        r = np.random.default_rng(self.rng.integers(1, 2 ** 31))
        e0 = self._error(self.table[-1], sp)[0]
        e1 = self._error(self._after([self._measure(a, r, sp) for a in acts]), sp)
        pr = np.array([a["price"] for a in acts])
        gain = np.log(e0 + 0.02) - np.log(e1 + 0.02)
        if self.branches is not None:
            d = self.disagreement(acts) if self.runs else np.zeros(len(acts))
            self.branches.append({"k": len(self.runs), "left": left, "price": pr, "disagreement": d, "gain": gain, "error": e0})
        return acts[int(np.argmax(gain / pr if self.per_price else gain))]


def run_planner(model, world, judge, seed=0, **kw):
    """Same episode and scoring as ``neural_agent.run_episode`` with the privileged chooser. The planner's questions are not the evaluation probes."""
    from .evaluate import area
    lab = W.Lab(world, None)
    own = W.Judge(world, 8, "planner", menu=2)
    ag = Planner(model, lab, rng_of("agent", seed, *world.key), world, own, **kw)
    snaps = [(0.0, ag.freeze())]
    while ag.step():
        snaps.append((lab.spent(), ag.freeze()))
    errs, cache = [], {}
    for b in W.GRID:
        i = max(k for k, (s, _) in enumerate(snaps) if s <= b + 1e-9)
        reg = world.regime_at(b)
        if (i, reg) not in cache:
            x, y = ag.predict(snaps[i][1], judge.canon, world.T_long)
            cache[(i, reg)] = float(judge.errors(x, y, reg).mean())
        errs.append(cache[(i, reg)])
    return {"e": [round(v, 5) for v in errs], "J": area(errs), "e_end": errs[-1], "runs": len(ag.runs), "family": world.family, "key": list(world.key), "seed": seed}, ag.branches
