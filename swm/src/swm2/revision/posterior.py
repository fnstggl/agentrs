"""Bayesian model comparison of competing explanations, with honest (prospective / held-out) credit.

Every hypothesis h is compared with the incumbent (the active mechanism with baseline reliability, H0) by a log
likelihood ratio that ONLY counts observations h could not have been fitted to:

  * held-out credit: observations of the current segment that are older than h but lie in a fold its proposer did
    not read (proposers read fold 0 only, see ``evidence.fold_of``); a hypothesis written by someone who saw all the
    data (``provenance["read_folds"] = (0, 1)``) gets no held-out credit at all;
  * prospective credit: every observation that arrives after h was created.

Both h and a shadow copy of the incumbent are replayed prequentially over the same observations (each with its own
reliability state), so the ratio compares like with like. The unnormalised log posterior of h is

    log pi(cause(h)) - DL(h) + LLR_heldout(h) + LLR_prospective(h)

and the incumbent's is log pi(H0) + log pi(H6) (its slot is split into H0 / H6 by the input-shift posterior). The
explicit ``unknown`` alternative is one of the scored hypotheses (``hypotheses.ResidualCells``) with its own prior
mass and a large description length, so it always keeps a nonzero weight.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Iterable, Mapping

from .evidence import Obs
from .hypotheses import ALL_CAUSES, Hypothesis, UNKNOWN, primary_cause
from .observation_model import RelState
from .priors import Priors


@dataclasses.dataclass
class Scored:
    hyp: Hypothesis
    shadow: RelState  # the incumbent's reliability, replayed on the same observations
    ll_ho: float = 0.0
    n_ho: int = 0
    ll_pr: float = 0.0
    n_pr: int = 0

    @property
    def llr(self) -> float:
        return self.ll_ho + self.ll_pr


def replay(h: Hypothesis, shadow: RelState, p_inc: Callable[[Obs], float], obs: Iterable[Obs],
           credit: Callable[[Obs], bool]) -> tuple[float, int]:
    """Prequential replay of h and the incumbent over ``obs`` (time order). Returns (LLR on credited obs, n)."""
    llr, n = 0.0, 0
    for o in obs:
        lp = h.observe(o.x, o.t, o.y, o.source)
        l0 = shadow.loglik_and_update(p_inc(o), o.y, o.source, o.t)[0]
        if credit(o):
            llr += lp - l0
            n += 1
    return llr, n


class Posterior:
    def __init__(self, priors: Priors):
        self.priors = priors
        self.items: dict[str, Scored] = {}

    def __len__(self) -> int:
        return len(self.items)

    def has(self, hid: str) -> bool:
        return hid in self.items

    def add(self, h: Hypothesis, shadow: RelState, past: Iterable[Obs], p_inc: Callable[[Obs], float]) -> Scored:
        """Score a new hypothesis on the past observations it may get credit for, then keep it for prospective
        scoring. ``past``: the segment's observations before ``h.created_t`` (all of them are replayed so that online
        parameters and latent filters are in the right state; only held-out ones are credited)."""
        read = set(h.provenance.get("read_folds", (0,)))
        ll, n = replay(h, shadow, p_inc, past, lambda o: o.fold not in read and o.t < h.created_t)
        s = Scored(h, shadow, ll_ho=ll, n_ho=n)
        self.items[h.hid] = s
        return s

    def step(self, o: Obs, p_inc: float) -> None:
        """Prospective update with one new observation (every live hypothesis was created before it)."""
        for s in self.items.values():
            lp = s.hyp.observe(o.x, o.t, o.y, o.source)
            l0 = s.shadow.loglik_and_update(p_inc, o.y, o.source, o.t)[0]
            s.ll_pr += lp - l0
            s.n_pr += 1

    # ------------------------------------------------------------------------------------------ weights
    def logw(self, s: Scored) -> float:
        return self.priors.log_cause(s.hyp.cause) - s.hyp.dl + s.llr

    def log_incumbent(self) -> float:
        cp = self.priors.cause_prior()
        return math.log(cp["H0"] + cp["H6"])

    def weights(self) -> tuple[float, list[tuple[Scored, float]]]:
        """(incumbent weight, [(item, weight)]) normalised to sum to 1, items sorted by weight."""
        l0 = self.log_incumbent()
        lws = [(s, self.logw(s)) for s in self.items.values()]
        m = max([l0] + [v for _, v in lws])
        z = math.exp(l0 - m) + sum(math.exp(v - m) for _, v in lws)
        w0 = math.exp(l0 - m) / z
        out = sorted(((s, math.exp(v - m) / z) for s, v in lws), key=lambda a: -a[1])
        return w0, out

    def cause_posterior(self, p_shift: float = 0.0) -> dict[str, float]:
        """P(cause | data). Composite labels are kept (``H2+H4``); the incumbent slot is split into H0 and H6 by
        the posterior probability ``p_shift`` that the input distribution changed."""
        w0, ws = self.weights()
        out = {c: 0.0 for c in ALL_CAUSES}
        out["H0"] += w0 * (1 - p_shift)
        out["H6"] += w0 * p_shift
        for s, w in ws:
            out[s.hyp.cause] = out.get(s.hyp.cause, 0.0) + w
        return out

    def top(self, k: int = 10) -> list[tuple[Scored, float]]:
        return self.weights()[1][:k]

    def best_of(self, cause: str) -> Scored | None:
        best = None
        for s in self.items.values():
            if s.hyp.cause == cause and (best is None or self.logw(s) > self.logw(best)):
                best = s
        return best

    def prune(self, now: int, keep: int = 60, min_age: int = 30, margin: float = 15.0) -> None:
        if not self.items:
            return
        lw = {k: self.logw(s) for k, s in self.items.items()}
        m = max(lw.values())
        for k in list(self.items):
            s = self.items[k]
            if s.hyp.cause == UNKNOWN:
                continue
            if lw[k] < m - margin and now - s.hyp.created_t >= min_age:
                del self.items[k]
        if len(self.items) > keep:
            order = sorted(self.items, key=lambda k: -lw.get(k, -1e9))
            for k in order[keep:]:
                if self.items[k].hyp.cause != UNKNOWN:
                    del self.items[k]


def collapse(cp: Mapping[str, float]) -> dict[str, float]:
    """Cause posterior with composites folded into their primary cause."""
    out: dict[str, float] = {}
    for c, p in cp.items():
        out[primary_cause(c)] = out.get(primary_cause(c), 0.0) + p
    return out
