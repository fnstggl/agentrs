"""Executable candidate explanations of a contradicted rule.

A ``Mechanism`` is a predictive model of the TRUE outcome: ``p1(x, t)`` = P(y = 1 | x, t). Some mechanisms learn
online (prequentially: ``observe`` after the prediction was used), e.g. the width posterior of a soft threshold, the
outcome rate of an exception region, the latent-state filter of a hidden-variable model.

A ``Hypothesis`` pairs a mechanism with a reliability state (``observation_model.RelState``: how the OBSERVED label
relates to the true outcome for each feedback source), a cause label (H0..H6, a composite such as ``H2+H4``, or
``unknown``), a description length ``dl`` (nats; -log of its prior probability within its cause, computed by the
proposer from ``priors.Priors``) and its provenance (creation time, the data the proposer read). ``predict(x, t,
context)`` returns a distribution over outcomes.

Cause labels
  H0 unchanged mechanism (surprises at the expected rate)     H1 misspecified (another rule explains old AND new)
  H2 stable context-dependent exception                        H3 change of regime (abrupt / gradual / recurring)
  H4 unreliable feedback (corruption, global or per source)    H5 hidden variable (latent switching state)
  H6 input distribution shift, conditional mechanism unchanged unknown: no candidate explains the data
"""
from __future__ import annotations

import bisect
import copy
import dataclasses
import math
from typing import Any, Mapping, Sequence

CAUSES = ("H0", "H1", "H2", "H3", "H4", "H5", "H6")
UNKNOWN = "unknown"
ALL_CAUSES = CAUSES + (UNKNOWN,)
CAUSE_NAMES = {"H0": "unchanged", "H1": "misspecified", "H2": "exception", "H3": "regime_change",
               "H4": "unreliable_feedback", "H5": "hidden_variable", "H6": "input_shift", UNKNOWN: "unknown"}
WIDTHS = (2.0, 10.0, 25.0, 50.0, 80.0)


def sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def clip(p: float, lo: float = 1e-6) -> float:
    return lo if p < lo else (1.0 - lo if p > 1.0 - lo else p)


def primary_cause(cause: str) -> str:
    """The structural part of a composite label (``H2+H4`` -> ``H2``)."""
    return cause.split("+")[0]


# ================================================================================================ mechanisms
class Mechanism:
    """P(true y = 1 | x, t). ``shared``: the component is owned (and updated) elsewhere -- composites never call
    its ``observe``."""
    shared = False

    def p1(self, x: Mapping[str, Any], t: int) -> float:
        raise NotImplementedError

    def observe(self, x: Mapping[str, Any], t: int, y: int, w: float = 1.0, eta: float = 0.0) -> None:
        return None

    def key(self) -> str:
        raise NotImplementedError

    def describe(self) -> str:
        return self.key()

    def fresh(self) -> "Mechanism":
        """An independent copy for a new hypothesis (shared components are kept by reference)."""
        memo: dict[int, Any] = {}
        for c in self.shared_components():
            memo[id(c)] = c
        return copy.deepcopy(self, memo)

    def shared_components(self) -> list["Mechanism"]:
        return [self] if self.shared else []

    def children(self) -> list["Mechanism"]:
        return []


OFFSETS = (-60.0, -45.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 45.0, 60.0)
NEW_OFFSETS = (-40.0, -20.0, 0.0, 20.0, 40.0)  # a freshly proposed threshold is uncertain too


class Threshold(Mechanism):
    """y = 1 below (``below=1``) or above (``below=0``) a threshold on a numeric feature, with a soft boundary
    (logistic) and a floor ``eps`` of intrinsic stochasticity. Parameter uncertainty is a posterior over cells
    (threshold offset, width): the offsets (``offsets``; only the incumbent rule carries more than one) let the
    unchanged mechanism refine an imprecisely estimated threshold -- learning a parameter, not a revision."""

    def __init__(self, feature: str, thr: float, below: int = 1, eps: float = 0.02,
                 widths: Sequence[float] = WIDTHS, logw: Sequence[float] | None = None, learn: bool = True,
                 offsets: Sequence[float] = (0.0,), off_sd: float = 25.0):
        self.feature, self.thr, self.below, self.eps = feature, float(thr), int(below), float(eps)
        self.widths = tuple(widths)
        self.offsets = tuple(offsets)
        self.cells = [(d, w) for d in self.offsets for w in self.widths]
        if logw is not None and len(logw) == len(self.cells):
            self.logw = list(logw)
        elif logw is not None and len(logw) == len(self.widths):
            self.logw = [-0.5 * (d / off_sd) ** 2 + lw for d in self.offsets for lw in logw]
        else:
            self.logw = [-0.5 * (d / off_sd) ** 2 for d, _ in self.cells]
        self.learn = learn
        self._ver = 0
        self._memo: tuple[Any, int, float] = (None, -1, 0.0)
        self._norm()

    def _norm(self) -> None:
        m = max(self.logw)
        z = [math.exp(v - m) for v in self.logw]
        s = sum(z)
        self.wprob = [v / s for v in z]
        self.logw = [math.log(max(v, 1e-300)) for v in self.wprob]
        self.active = [k for k, p in enumerate(self.wprob) if p > 1e-3]
        za = sum(self.wprob[k] for k in self.active)
        self.aprob = [self.wprob[k] / za for k in self.active]
        self.map_cell = max(range(len(self.wprob)), key=self.wprob.__getitem__)
        self._thr_eff = self.thr + sum(p * self.cells[k][0] for k, p in enumerate(self.wprob))

    def _pc(self, v: float, thr: float, k: int) -> float:
        d, w = self.cells[k]
        p = self.eps + (1.0 - 2.0 * self.eps) * sigmoid((thr + d - v) / w)
        return p if self.below == 1 else 1.0 - p

    def p_at(self, v: float, thr: float) -> float:
        return sum(a * self._pc(v, thr, k) for a, k in zip(self.aprob, self.active))

    def p_fast(self, x, t=0) -> float:
        """P(y = 1) with the MAP cell only (cheap; used to rank proposals, never to score them)."""
        return self._pc(float(x[self.feature]), self.thr, self.map_cell)

    @property
    def thr_eff(self) -> float:
        """Posterior-mean threshold (fitted threshold + mean offset)."""
        return self._thr_eff

    def width_logw(self) -> list[float]:
        """Log posterior of the width (marginal over offsets)."""
        out = []
        for w in self.widths:
            out.append(math.log(max(1e-300, sum(p for (d, ww), p in zip(self.cells, self.wprob) if ww == w))))
        return out

    def p1(self, x, t):
        i = x.get("_id")
        if i is not None and self._memo[0] == i and self._memo[1] == self._ver:
            return self._memo[2]
        p = self.p_at(float(x[self.feature]), self.thr)
        if i is not None:
            self._memo = (i, self._ver, p)
        return p

    def observe(self, x, t, y, w=1.0, eta=0.0):
        if not self.learn or w <= 0:
            return
        v = float(x[self.feature])
        for k in range(len(self.cells)):
            p = self._pc(v, self.thr, k)
            py = p if y == 1 else 1.0 - p
            self.logw[k] += w * math.log(max(1e-12, (1.0 - eta) * py + 0.5 * eta))
        self._norm()
        self._ver += 1

    def key(self):
        return f"thr[{self.feature}{'<' if self.below else '>='}{10 * round(self.thr / 10):.0f}]"

    def describe(self):
        return f"thr[{self.feature}{'<' if self.below else '>='}{self.thr_eff:.1f}]"

    def with_thr(self, thr: float, below: int | None = None, eps: float | None = None,
                 offsets: Sequence[float] = NEW_OFFSETS) -> "Threshold":
        """A new (unshared) threshold rule that starts from this rule's width calibration (its two most probable
        widths) with a small offset grid of its own, learned prequentially."""
        lw = self.width_logw()
        top = sorted(range(len(self.widths)), key=lambda k: -lw[k])[:2]
        return Threshold(self.feature, thr, self.below if below is None else below, self.eps if eps is None else eps,
                         [self.widths[k] for k in top], [lw[k] for k in top], learn=True, offsets=offsets)

    def recentred(self) -> "Threshold":
        """The same rule with its offset posterior folded into the threshold (for committing a version)."""
        return Threshold(self.feature, self.thr_eff, self.below, self.eps, self.widths, self.width_logw(),
                         learn=True, offsets=self.offsets)


class CategoricalRule(Mechanism):
    """y = 1 iff x[feature] is in ``pos`` (floor ``eps``)."""

    def __init__(self, feature: str, pos: Sequence[str], eps: float = 0.02):
        self.feature, self.pos, self.eps = feature, frozenset(str(v) for v in pos), float(eps)

    def p1(self, x, t):
        return 1.0 - self.eps if str(x[self.feature]) in self.pos else self.eps

    def key(self):
        return f"cat[{self.feature} in {{{','.join(sorted(self.pos))}}}]"


class AdaptiveConst(Mechanism):
    """A constant outcome rate with a Beta posterior learned online (an exception region's outcome)."""

    def __init__(self, a: float, b: float):
        self.a, self.b = float(a), float(b)

    def p1(self, x, t):
        return self.a / (self.a + self.b)

    def observe(self, x, t, y, w=1.0, eta=0.0):
        self.a += w * (y == 1)
        self.b += w * (y == 0)

    def key(self):
        return f"const[{round(self.a / (self.a + self.b), 1)}]"


@dataclasses.dataclass(frozen=True)
class Pred:
    """A context predicate: ``feature == value`` (categorical) or ``feature < value`` / ``feature >= value``."""
    feature: str
    op: str
    value: Any

    def __call__(self, x: Mapping[str, Any]) -> bool:
        v = x.get(self.feature)
        if v is None:
            return False
        if self.op == "==":
            return str(v) == str(self.value)
        if self.op == "<":
            return float(v) < float(self.value)
        return float(v) >= float(self.value)

    def key(self) -> str:
        val = f"{self.value:.0f}" if isinstance(self.value, float) else str(self.value)
        return f"{self.feature}{self.op}{val}"


class WithException(Mechanism):
    """``base`` everywhere except where ``pred`` holds, where ``sub`` decides (the parent rule is kept)."""

    def __init__(self, base: Mechanism, pred: Pred, sub: Mechanism):
        self.base, self.pred, self.sub = base, pred, sub

    def p1(self, x, t):
        return self.sub.p1(x, t) if self.pred(x) else self.base.p1(x, t)

    def observe(self, x, t, y, w=1.0, eta=0.0):
        m = self.sub if self.pred(x) else self.base
        if not m.shared:
            m.observe(x, t, y, w, eta)

    def key(self):
        return f"exc[{self.base.key()} | {self.pred.key()} -> {self.sub.key()}]"

    def children(self):
        return [self.base, self.sub]

    def shared_components(self):
        return self.base.shared_components() + self.sub.shared_components()


class Piecewise(Mechanism):
    """Regimes in time: ``segments`` = [(t_from, mechanism), ...] (an abrupt change, a recurring regime)."""

    def __init__(self, segments: Sequence[tuple[int, Mechanism]]):
        self.segments = sorted(segments, key=lambda s: s[0])
        self._starts = [s[0] for s in self.segments]

    def at(self, t: int) -> Mechanism:
        k = max(0, bisect.bisect_right(self._starts, t) - 1)
        return self.segments[k][1]

    def p1(self, x, t):
        return self.at(t).p1(x, t)

    def observe(self, x, t, y, w=1.0, eta=0.0):
        m = self.at(t)
        if not m.shared:
            m.observe(x, t, y, w, eta)

    def key(self):
        return "pw[" + "; ".join(f"{a}:{m.key()}" for a, m in self.segments) + "]"

    def children(self):
        return [m for _, m in self.segments]

    def shared_components(self):
        out: list[Mechanism] = []
        for _, m in self.segments:
            out += m.shared_components()
        return out


class Gradual(Mechanism):
    """A threshold that moves linearly from ``old.thr`` to ``new_thr`` between ``t0`` and ``t1``."""

    def __init__(self, old: Threshold, new_thr: float, t0: int, t1: int):
        self.old, self.new_thr, self.t0, self.t1 = old, float(new_thr), int(t0), int(t1)

    def thr_at(self, t: int) -> float:
        f = min(1.0, max(0.0, (t - self.t0) / max(1, self.t1 - self.t0)))
        return self.old.thr + (self.new_thr - self.old.thr_eff) * f

    def p1(self, x, t):
        return self.old.p_at(float(x[self.old.feature]), self.thr_at(t))

    def p_fast(self, x, t) -> float:
        return self.old._pc(float(x[self.old.feature]), self.thr_at(t), self.old.map_cell)

    def key(self):
        return f"grad[{self.old.feature}:{self.old.thr:.0f}->{self.new_thr:.0f}@{self.t0}-{self.t1}]"

    def children(self):
        return [self.old]

    def shared_components(self):
        return self.old.shared_components()


class Latent(Mechanism):
    """Hidden binary state s (Markov, switching probability ``hazard``): ``m0`` when s = 0, ``m1`` when s = 1. The
    state is filtered online from the observed labels (the predictive is P(s_t = 1 | earlier labels))."""

    def __init__(self, m0: Mechanism, m1: Mechanism, hazard: float, pi1: float = 0.3):
        self.m0, self.m1, self.hazard, self.q = m0, m1, float(hazard), float(pi1)

    def p1(self, x, t):
        return (1.0 - self.q) * self.m0.p1(x, t) + self.q * self.m1.p1(x, t)

    def observe(self, x, t, y, w=1.0, eta=0.0):
        p0, p1 = self.m0.p1(x, t), self.m1.p1(x, t)
        l0 = (1 - eta) * (p0 if y == 1 else 1 - p0) + 0.5 * eta
        l1 = (1 - eta) * (p1 if y == 1 else 1 - p1) + 0.5 * eta
        num = self.q * l1
        post = num / max(1e-300, num + (1.0 - self.q) * l0)
        post = self.q + w * (post - self.q)
        # each state's rule learns from the labels it is responsible for (online EM)
        if not self.m1.shared:
            self.m1.observe(x, t, y, w * post, eta)
        if not self.m0.shared:
            self.m0.observe(x, t, y, w * (1 - post), eta)
        self.q = post * (1 - self.hazard) + (1 - post) * self.hazard

    def key(self):
        return f"latent[{self.m0.key()} / {self.m1.key()} h={self.hazard}]"

    def children(self):
        return [self.m0, self.m1]

    def shared_components(self):
        return self.m0.shared_components() + self.m1.shared_components()


class ResidualCells(Mechanism):
    """The ``unknown`` catch-all: the base mechanism corrected cell by cell (cells = combinations of a few binned
    features, several such views averaged by their online posterior weights). It commits to no cause; it wins only
    when the data have structure that no candidate explanation captures."""

    def __init__(self, base: Mechanism, views: Sequence[tuple[str, ...]], binner, k0: float = 3.0):
        self.base, self.views, self.binner, self.k0 = base, [tuple(v) for v in views], binner, float(k0)
        self.cells: list[dict[tuple, list[float]]] = [{} for _ in self.views]
        self.logw = [0.0] * len(self.views)

    def _cell(self, k: int, x) -> tuple:
        return tuple(self.binner(f, x) for f in self.views[k])

    def _pv(self, k: int, x, pb: float) -> float:
        c = self.cells[k].get(self._cell(k, x))
        if not c:
            return pb
        return (self.k0 * pb + c[0]) / (self.k0 + c[1])

    def p1(self, x, t):
        pb = self.base.p1(x, t)
        m = max(self.logw)
        ws = [math.exp(v - m) for v in self.logw]
        s = sum(ws)
        return sum(w * self._pv(k, x, pb) for k, w in enumerate(ws)) / s

    def observe(self, x, t, y, w=1.0, eta=0.0):
        pb = self.base.p1(x, t)
        for k in range(len(self.views)):
            p = self._pv(k, x, pb)
            py = (1 - eta) * (p if y == 1 else 1 - p) + 0.5 * eta
            self.logw[k] += math.log(max(1e-12, py))
            c = self.cells[k].setdefault(self._cell(k, x), [0.0, 0.0])
            c[0] += w * (y == 1)
            c[1] += w

    def key(self):
        return "unknown[residual cells]"

    def children(self):
        return [self.base]

    def shared_components(self):
        return self.base.shared_components()


def unshare(m: Mechanism) -> Mechanism:
    """Clear the ``shared`` flag on a mechanism and all its components (a committed version owns its parts)."""
    m.shared = False
    for c in m.children():
        unshare(c)
    return m


def final_segment(m: Mechanism, t: int) -> Mechanism:
    """The mechanism in force at time t inside a piecewise / gradual composite (for committing a regime)."""
    if isinstance(m, Piecewise):
        return m.at(t)
    if isinstance(m, Gradual):
        return m.old.with_thr(m.thr_at(t))
    return m


# ================================================================================================ hypothesis
@dataclasses.dataclass
class Hypothesis:
    hid: str
    cause: str
    mech: Mechanism
    rel: Any  # observation_model.RelState
    dl: float  # description length within its cause (nats)
    created_t: int
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)  # component info (predicate, t0, source, ...)

    def predict(self, x: Mapping[str, Any], t: int, context: Mapping[str, Any] | None = None) -> dict[int, float]:
        """Distribution over outcomes. With ``context["source"]`` the distribution of the label that source would
        REPORT (the reliability mixture); without it, of the true outcome."""
        p = self.mech.p1(x, t)
        if context and context.get("source") is not None:
            p = self.rel.p_obs(p, str(context["source"]), t)
        return {1: p, 0: 1.0 - p}

    def p_obs(self, x, t, source: str) -> float:
        return self.rel.p_obs(self.mech.p1(x, t), source, t)

    def observe(self, x, t, y: int, source: str) -> float:
        """Prequential step: returns log P(observed y) under this hypothesis, then learns from y."""
        p = self.mech.p1(x, t)
        lp, w_clean, eta = self.rel.loglik_and_update(p, y, source, t)
        self.mech.observe(x, t, y, w_clean, eta)
        return lp

    def as_dict(self) -> dict[str, Any]:
        return {"hid": self.hid, "cause": self.cause, "dl": round(self.dl, 3), "created_t": self.created_t,
                "mechanism": self.mech.describe(), "reliability": self.rel.describe(),
                "provenance": dict(self.provenance), **{k: v for k, v in self.meta.items() if not callable(v)}}


# ================================================================================================ fitting helpers
def fit_threshold(rows: Sequence[tuple[Mapping[str, Any], int]], feature: str) -> tuple[float, int, int]:
    """Best single cut on a numeric feature: (threshold, below, errors). ``below=1``: y = 1 below the cut."""
    pts = sorted((float(x[feature]), y) for x, y in rows)
    n = len(pts)
    if n == 0:
        return 0.0, 1, 0
    tot1 = sum(y for _, y in pts)
    cuts: list[tuple[int, int, float]] = []  # (errors, below, cut)
    left1 = 0
    for k in range(n + 1):  # cut between pts[k-1] and pts[k]
        if k > 0:
            left1 += pts[k - 1][1]
        if 0 < k < n and pts[k][0] == pts[k - 1][0]:
            continue
        right1 = tot1 - left1
        cut = (pts[k - 1][0] + pts[k][0]) / 2 if 0 < k < n else (pts[0][0] - 1 if k == 0 else pts[-1][0] + 1)
        cuts.append(((k - left1) + right1, 1, cut))  # predict 1 left of the cut, 0 right of it
        cuts.append((left1 + (n - k - right1), 0, cut))
    emin = min(c[0] for c in cuts)
    below = min((c for c in cuts if c[0] == emin), key=lambda c: (c[1] != 1,))[1]
    plateau = [c[2] for c in cuts if c[0] == emin and c[1] == below]
    # the middle of the plateau of equally good cuts (max margin), not its first point
    lo, hi = min(plateau), max(plateau)
    best = (emin, (lo + hi) / 2 if len(plateau) > 1 else plateau[0], below)
    return best[1], best[2], best[0]


def fit_categorical(rows: Sequence[tuple[Mapping[str, Any], int]], feature: str) -> tuple[frozenset, int]:
    """Values with a majority of y = 1 (ties -> 0): (positive set, errors)."""
    cnt: dict[str, list[int]] = {}
    for x, y in rows:
        c = cnt.setdefault(str(x[feature]), [0, 0])
        c[0] += y
        c[1] += 1
    pos = frozenset(v for v, (a, n) in cnt.items() if a * 2 > n)
    err = sum((n - a) if v in pos else a for v, (a, n) in cnt.items())
    return pos, err


def loglik(mech: Mechanism, rows: Sequence[tuple[Mapping[str, Any], int]], t: int = 0) -> float:
    s = 0.0
    for x, y in rows:
        p = mech.p1(x, t)
        s += math.log(clip(p if y == 1 else 1 - p))
    return s


def fit_calibrated_threshold(rows, feature: str, thr: float, below: int,
                             eps_grid: Sequence[float] = (0.01, 0.02, 0.04, 0.08),
                             offsets: Sequence[float] = OFFSETS) -> Threshold:
    """A threshold rule whose (offset, width) posterior is fitted on ``rows`` (Bayes) and whose floor eps is chosen
    by marginal likelihood."""
    best = None
    for eps in eps_grid:
        m = Threshold(feature, thr, below, eps, offsets=offsets)
        ll = 0.0
        for x, y in rows:
            p = m.p1(x, 0)  # prequential marginal likelihood
            ll += math.log(clip(p if y == 1 else 1 - p))
            m.observe(x, 0, y)
        if best is None or ll > best[0]:
            best = (ll, m)
    return best[1]
