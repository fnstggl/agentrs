"""Explicit observation-reliability model.

The label a feedback source reports is the true outcome with probability 1 - eta and a draw from Q otherwise:

    P(y~ | x, t, H, source) = (1 - eta_source(t)) * P_H(y~ | x, t) + eta_source(t) * Q(y~),   Q uniform.

eta is learned PER SOURCE: an exact posterior on a grid of eta values (``ETA_GRID``) whose prior is a Beta
hyper-prior; the predictive eta is its posterior mean. Every hypothesis carries its own ``RelState`` because eta is
identified only jointly with the mechanism. Two regimes of eta exist inside one state:

* baseline: eta_s ~ Beta(a0, b0) (small; meta-learnable) for every source at every time;
* elevated (the H4 component of a hypothesis): from an ``onset`` on, for ``scope`` = one source or ``"all"``, eta_s
  has a broad prior Beta(a1, b1) and is learned from the labels after the onset only.

Active probes go through the ``audit`` channel, which is reliable (eta = ``audit_eta``, default 0).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from .evidence import AUDIT


class ObservationModel:
    """Hyper-parameters of feedback reliability (the meta-learner updates ``base`` and ``elevated``)."""

    def __init__(self, sources: Sequence[str], base: tuple[float, float] = (1.0, 49.0),
                 elevated: tuple[float, float] = (1.0, 3.0), audit_eta: float = 0.0):
        self.sources = tuple(sources)
        self.base = (float(base[0]), float(base[1]))
        self.elevated = (float(elevated[0]), float(elevated[1]))
        self.audit_eta = float(audit_eta)
        self.source_base: dict[str, tuple[float, float]] = {}  # per-source baseline after a committed H4 revision

    def set_source_eta(self, source: str, eta: float, strength: float = 30.0) -> None:
        """Commit a learned corruption rate for one source (all later states start from it)."""
        eta = min(0.9, max(1e-3, eta))
        self.source_base[source] = (eta * strength, (1 - eta) * strength)

    def state(self, onset: int | None = None, scope: str | None = None) -> "RelState":
        return RelState(self, onset, scope)


ETA_GRID = (0.0025, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


_EDGES = [0.0] + [(a + b) / 2 for a, b in zip(ETA_GRID, ETA_GRID[1:])] + [1.0]
_WIDTH = [hi - lo for lo, hi in zip(_EDGES, _EDGES[1:])]


def _beta_grid_logprior(a: float, b: float) -> list[float]:
    """Beta(a, b) mass of each grid cell (density at the grid point times the cell width), normalised."""
    lp = [(a - 1) * math.log(e) + (b - 1) * math.log(1 - e) + math.log(w) for e, w in zip(ETA_GRID, _WIDTH)]
    m = max(lp)
    z = math.log(sum(math.exp(v - m) for v in lp)) + m
    return [v - z for v in lp]


class RelState:
    """Per-source posterior over eta on a grid (exact Bayesian updating of the mixture likelihood; the prior on
    the grid is the Beta hyper-prior). The predictive eta is the posterior mean."""

    def __init__(self, model: ObservationModel, onset: int | None = None, scope: str | None = None):
        self.model = model
        self.onset = onset
        self.scope = scope
        self.base: dict[str, list[float]] = {}
        self.elev: dict[str, list[float]] = {}
        self._mean: dict[tuple[str, bool], float] = {}

    def copy(self) -> "RelState":
        r = RelState(self.model, self.onset, self.scope)
        r.base = {k: list(v) for k, v in self.base.items()}
        r.elev = {k: list(v) for k, v in self.elev.items()}
        r._mean = dict(self._mean)
        return r

    def elevated_for(self, source: str, t: int) -> bool:
        return self.onset is not None and t >= self.onset and (self.scope == "all" or self.scope == source)

    def _post(self, source: str, t: int) -> tuple[list[float], bool]:
        if self.elevated_for(source, t):
            c = self.elev.get(source)
            if c is None:
                c = self.elev[source] = _beta_grid_logprior(*self.model.elevated)
            return c, True
        c = self.base.get(source)
        if c is None:
            c = self.base[source] = _beta_grid_logprior(*self.model.source_base.get(source, self.model.base))
        return c, False

    def eta(self, source: str, t: int) -> float:
        if source == AUDIT:
            return self.model.audit_eta
        lw, el = self._post(source, t)
        key = (source, el)
        m = self._mean.get(key)
        if m is None:
            mx = max(lw)
            ws = [math.exp(v - mx) for v in lw]
            m = sum(w * e for w, e in zip(ws, ETA_GRID)) / sum(ws)
            self._mean[key] = m
        return m

    def p_obs(self, p_true: float, source: str, t: int) -> float:
        """P(reported label = 1)."""
        e = self.eta(source, t)
        return (1.0 - e) * p_true + 0.5 * e

    def loglik_and_update(self, p_true: float, y: int, source: str, t: int) -> tuple[float, float, float]:
        """log P(y~) under the current posterior predictive, then the exact grid update. Returns
        (log-lik, 1 - r, eta) with r the posterior responsibility of corruption."""
        e = self.eta(source, t)
        py = p_true if y == 1 else 1.0 - p_true
        lik = max(1e-12, (1.0 - e) * py + 0.5 * e)
        r = 0.5 * e / lik
        if source != AUDIT:
            lw, el = self._post(source, t)
            for k, g in enumerate(ETA_GRID):
                lw[k] += math.log(max(1e-12, (1.0 - g) * py + 0.5 * g))
            mx = max(lw)
            if mx < -50:  # keep the numbers small
                for k in range(len(lw)):
                    lw[k] -= mx
            self._mean.pop((source, el), None)
        return math.log(lik), 1.0 - r, e

    def etas(self, t: int) -> dict[str, float]:
        return {s: round(self.eta(s, t), 4) for s in self.model.sources}

    def describe(self) -> str:
        if self.onset is None:
            return "baseline"
        return f"elevated[{self.scope}@{self.onset}]"

    def as_dict(self, t: int) -> dict[str, Any]:
        return {"spec": self.describe(), "eta": self.etas(t)}


def mixture_loglik(p_true: float, y: int, eta: float) -> float:
    """log[(1 - eta) P(y) + eta Q(y)] with Q uniform over {0, 1} (stateless helper)."""
    py = p_true if y == 1 else 1.0 - p_true
    return math.log(max(1e-12, (1.0 - eta) * py + 0.5 * eta))
