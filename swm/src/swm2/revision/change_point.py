"""Bayesian online change-point detection (Adams & MacKay 2007) with a run-length posterior.

``BOCPD(model, hazard)`` keeps P(current segment started at s | data) for the surviving start times s (pruned to the
``max_runs`` most probable). Segment models:

* ``BetaBernoulli``     raw prediction error e_t in {0, 1} (the standard baseline: BOCPD on raw error);
* ``Robust(model, d)``  outlier mixture (1 - d) P_model + d Q: a single surprising observation carries bounded
                        evidence, and the segment statistics are updated with the inlier responsibility only
                        (a simple robust variant in the spirit of Knoblauch et al. 2018, not their beta-divergence);
* ``ConditionalFlip``   CONDITIONAL mechanism predictions: an observation is (y, p) with p = P(y = 1 | x) of the
                        current mechanism; inside a segment P(y) = (1 - k) P_mech(y) + k (1 - P_mech(y)) with k on a
                        grid (k = 0: the mechanism holds). Unlike raw error, a shift of the inputs towards the
                        uncertain region of a well-calibrated mechanism is NOT a change here;
* ``InputMarginal``     the inputs only (Dirichlet-categorical per binned feature): detects distribution shift of x.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

NEG = -1e300


def logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    if m <= NEG:
        return NEG
    return m + math.log(sum(math.exp(v - m) for v in vals))


class SegmentModel:
    def init(self) -> Any:
        raise NotImplementedError

    def advance(self, obs: Any) -> None:
        """Called once per observation after all runs were updated (shared statistics)."""
        return None

    def logpred(self, state: Any, obs: Any) -> float:
        raise NotImplementedError

    def update(self, state: Any, obs: Any, w: float = 1.0) -> Any:
        raise NotImplementedError


class BetaBernoulli(SegmentModel):
    def __init__(self, a: float = 1.0, b: float = 15.0):
        self.a, self.b = a, b

    def init(self):
        return (self.a, self.b)

    def logpred(self, st, e):
        a, b = st
        return math.log((a if e else b) / (a + b))

    def update(self, st, e, w=1.0):
        a, b = st
        return (a + w, b) if e else (a, b + w)


class Robust(SegmentModel):
    """Outlier-robust wrapper: P = (1 - d) P_model + d q0(obs)."""

    def __init__(self, model: SegmentModel, d: float = 0.1, q0: float = 0.5):
        self.model, self.d, self.q0 = model, d, q0

    def init(self):
        return self.model.init()

    def logpred(self, st, obs):
        p = math.exp(self.model.logpred(st, obs))
        return math.log((1 - self.d) * p + self.d * self.q0)

    def update(self, st, obs, w=1.0):
        p = math.exp(self.model.logpred(st, obs))
        r_in = (1 - self.d) * p / ((1 - self.d) * p + self.d * self.q0)
        return self.model.update(st, obs, w * r_in)


KAPPAS = (0.0, 0.05, 0.15, 0.3, 0.5, 0.8)


class ConditionalFlip(SegmentModel):
    """obs = (y, p): segment parameter k (grid) mixes the mechanism's prediction with its opposite."""

    def __init__(self, kappas: Sequence[float] = KAPPAS, p_hold: float = 0.6):
        self.kappas = tuple(kappas)
        rest = (1 - p_hold) / (len(self.kappas) - 1)
        self.prior = tuple(math.log(p_hold if k == 0 else rest) for k in self.kappas)

    def init(self):
        return self.prior

    _memo: tuple = (None, None)

    def _lk(self, obs):
        if self._memo[0] == obs:
            return self._memo[1]
        y, p = obs
        py = min(1 - 1e-9, max(1e-9, p if y == 1 else 1 - p))
        lk = [math.log((1 - k) * py + k * (1 - py)) for k in self.kappas]
        self._memo = (obs, lk)
        return lk

    def logpred(self, st, obs):  # states are kept normalised (see update)
        lk = self._lk(obs)
        return logsumexp([a + b for a, b in zip(st, lk)])

    def update(self, st, obs, w=1.0):
        lk = self._lk(obs)
        new = [a + w * b for a, b in zip(st, lk)]
        z = logsumexp(new)
        return tuple(v - z for v in new)

    def kappa_mean(self, st) -> float:
        z = logsumexp(st)
        return sum(k * math.exp(v - z) for k, v in zip(self.kappas, st))


class InputMarginal(SegmentModel):
    """obs = tuple of discrete codes (one per binned input feature); Dirichlet(alpha) per feature. A run's state is
    just its start index: segment counts are differences of shared cumulative counts (``advance`` appends)."""

    def __init__(self, sizes: Sequence[int], alpha: float = 1.0):
        self.sizes, self.alpha = tuple(sizes), alpha
        self.cum: list[list[list[int]]] = [[[0] * k for k in self.sizes]]

    def init(self):
        return len(self.cum) - 1

    def logpred(self, st, obs):
        now, then = self.cum[-1], self.cum[st]
        n = len(self.cum) - 1 - st
        s = 0.0
        for k, v in enumerate(obs):
            s += math.log((now[k][v] - then[k][v] + self.alpha) / (n + self.alpha * self.sizes[k]))
        return s

    def update(self, st, obs, w=1.0):
        return st

    def advance(self, obs) -> None:
        new = [list(c) for c in self.cum[-1]]
        for k, v in enumerate(obs):
            new[k][v] += 1
        self.cum.append(new)


class BOCPD:
    """Run-length posterior over segment start times. ``update(obs, t)`` returns log P(obs | past)."""

    def __init__(self, model: SegmentModel, hazard: float = 1 / 250, max_runs: int = 60, prune: float = 30.0):
        self.model, self.hazard, self.max_runs, self.prune = model, float(hazard), max_runs, prune
        self.runs: list[list[Any]] = []  # [start_t, log prob, state]
        self.t_last: int | None = None

    def reset(self) -> None:
        self.runs = []

    def update(self, obs: Any, t: int) -> float:
        m = self.model
        self.t_last = t
        if not self.runs:
            lp0 = m.logpred(m.init(), obs)
            self.runs = [[t, 0.0, m.update(m.init(), obs)]]
            m.advance(obs)
            return lp0
        lh, l1h = math.log(self.hazard), math.log(1 - self.hazard)
        new = []
        for start, lp, st in self.runs:
            new.append([start, lp + l1h + m.logpred(st, obs), m.update(st, obs)])
        lcp = logsumexp([r[1] for r in self.runs]) + lh + m.logpred(m.init(), obs)
        new.append([t, lcp, m.update(m.init(), obs)])
        m.advance(obs)
        z = logsumexp([r[1] for r in new])
        for r in new:
            r[1] -= z
        new = [r for r in new if r[1] > -self.prune]
        if len(new) > self.max_runs:
            oldest = min(new, key=lambda r: r[0])
            new.sort(key=lambda r: -r[1])
            new = new[: self.max_runs]
            if not any(r is oldest for r in new):  # keep the no-change run so that its probability stays readable
                new[-1] = oldest
        z2 = logsumexp([r[1] for r in new])  # renormalise after pruning
        for r in new:
            r[1] -= z2
        self.runs = new
        return z

    def warm(self, seq: Sequence[tuple[Any, int]]) -> None:
        for obs, t in seq:
            self.update(obs, t)

    # ---------------------------------------------------------------------------------- reads
    def p_start_after(self, s: int) -> float:
        """Posterior probability that the current segment started strictly after time s."""
        return sum(math.exp(lp) for start, lp, _ in self.runs if start > s)

    def map_start(self) -> int:
        return max(self.runs, key=lambda r: r[1])[0] if self.runs else 0

    def start_posterior(self) -> list[tuple[int, float]]:
        return sorted(((r[0], math.exp(r[1])) for r in self.runs), key=lambda z: -z[1])

    def likely_starts(self, after: int, k: int = 5) -> list[int]:
        return [s for s, _ in self.start_posterior() if s > after][:k]

    def alarm(self, seg_start: int, margin: int = 5, threshold: float = 0.7) -> bool:
        """A change since ``seg_start``: the runs that started after it hold > ``threshold`` of the posterior AND
        the single most probable run is one of them (mass spread thinly over many recent start points -- the usual
        signature of chance clusters in a low-rate Bernoulli stream -- is not enough)."""
        return self.p_start_after(seg_start + margin) > threshold and self.map_start() > seg_start + margin
