"""Active probes chosen by expected information gain about the CAUSE (Bayesian experimental design).

A probe sets the inputs (amount, context, ...) of one case from a permitted set and receives the true outcome
through the reliable ``audit`` channel. For a probe x the hypotheses' predictions of the TRUE outcome are mixed
within each cause (weights = current posterior), and

    EIG(x) = H[ sum_c P(c) P_c(y | x) ] - sum_c P(c) H[ P_c(y | x) ]       (mutual information of y and the cause)

is computed. ``choose_probe`` returns the probe with the largest EIG per unit cost; ``value_of_information`` gives
the expected reduction of the decision loss (``revision_policy``) a probe buys, so the policy can compare it with its
cost. Hypotheses about unreliable feedback predict the audit outcome WITHOUT corruption -- which is what makes a
probe able to tell "the label was wrong" from "the world is different here".
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Mapping, Sequence

from .hypotheses import Hypothesis


@dataclasses.dataclass(frozen=True)
class Probe:
    x: Mapping[str, Any]
    cost: float = 1.0

    def key(self) -> str:
        return ",".join(f"{k}={v}" for k, v in sorted(self.x.items()) if not k.startswith("_"))


def entropy(p: float) -> float:
    p = min(1 - 1e-12, max(1e-12, p))
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def cause_predictions(weighted: Sequence[tuple[Hypothesis, float]], x: Mapping[str, Any], t: int) -> dict[str, tuple[float, float]]:
    """cause -> (P(cause), P(y = 1 | x, cause)) from weighted hypotheses (weights need not be normalised)."""
    acc: dict[str, list[float]] = {}
    for h, w in weighted:
        p = h.mech.p1(x, t)
        a = acc.setdefault(h.cause, [0.0, 0.0])
        a[0] += w
        a[1] += w * p
    z = sum(a[0] for a in acc.values()) or 1.0
    return {c: (a[0] / z, a[1] / a[0] if a[0] > 0 else 0.5) for c, a in acc.items()}


def eig(weighted: Sequence[tuple[Hypothesis, float]], x: Mapping[str, Any], t: int) -> float:
    cp = cause_predictions(weighted, x, t)
    pm = sum(w * p for w, p in cp.values())
    return entropy(pm) - sum(w * entropy(p) for w, p in cp.values())


def choose_probe(weighted: Sequence[tuple[Hypothesis, float]], probes: Sequence[Probe], t: int,
                 exclude: Sequence[str] = ()) -> tuple[Probe | None, float]:
    """The probe with the largest EIG / cost (ties: first in order). Returns (probe, EIG)."""
    best, best_v, best_g = None, -1.0, 0.0
    ex = set(exclude)
    for pr in probes:
        if pr.key() in ex:
            continue
        g = eig(weighted, pr.x, t)
        v = g / max(1e-9, pr.cost)
        if v > best_v + 1e-12:
            best, best_v, best_g = pr, v, g
    return best, best_g


def sequence_value(cause_post: Mapping[str, float], probes_p1: Sequence[Mapping[str, float]],
                   expected_loss: Callable[[Mapping[str, float]], float]) -> float:
    """Value of a fixed sequence of probes (all outcomes enumerated): current minimal expected loss minus its
    expectation after all of them. Unlike the one-step VOI it sees that two probes can resolve what one cannot."""
    now = expected_loss(cause_post)
    branches = [(1.0, dict(cause_post))]
    for p1 in probes_p1:
        nxt = []
        for w, post in branches:
            pm = sum(post[c] * p1.get(c, 0.5) for c in post)
            for y, py in ((1, pm), (0, 1 - pm)):
                if py <= 1e-12:
                    continue
                nxt.append((w * py, {c: post[c] * (p1.get(c, 0.5) if y == 1 else 1 - p1.get(c, 0.5)) / py
                                     for c in post}))
        branches = nxt
    return now - sum(w * expected_loss(post) for w, post in branches)


def value_of_information(cause_post: Mapping[str, float], cause_p1: Mapping[str, float],
                         expected_loss: Callable[[Mapping[str, float]], float]) -> float:
    """Current minimal expected loss minus its expectation after observing the probe outcome."""
    now = expected_loss(cause_post)
    pm = sum(cause_post[c] * cause_p1.get(c, 0.5) for c in cause_post)
    after = 0.0
    for y, py in ((1, pm), (0, 1 - pm)):
        if py <= 1e-12:
            continue
        post = {c: cause_post[c] * (cause_p1.get(c, 0.5) if y == 1 else 1 - cause_p1.get(c, 0.5)) / py
                for c in cause_post}
        after += py * expected_loss(post)
    return now - after
