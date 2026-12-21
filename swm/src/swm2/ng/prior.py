"""Per-type production distributions over the BASE DSL: local (fast) priors, mixtures, description length.

All distributions are over vocab_of(Registry()) (colour literals collapsed to LIT), normalised within each return
type, exactly as Grammar.productions normalises log-weights. A local prior is a Dirichlet posterior around a base
distribution: P(o) = (n_o + a * P_base(o)) / (N_type + a). Evidence counts n_o may be fractional (weighted).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..ws import dsl
from ..ws.program import Registry, names
from ..ws.recognition import counts_of, vocab_of

VOC, TYP = vocab_of(Registry())
BYT: dict = defaultdict(list)
for _n in VOC:
    BYT[TYP[_n]].append(_n)


def innate() -> dict:
    return normalise({n: math.exp(dsl.INNATE_LOGW.get(n, 0.0)) for n in VOC})


def from_logw(logw: dict) -> dict:
    return normalise({n: math.exp(logw.get(n, 0.0)) for n in VOC})


def normalise(w: dict) -> dict:
    out = {}
    for t, ns in BYT.items():
        z = sum(w.get(n, 0.0) for n in ns)
        for n in ns:
            out[n] = w.get(n, 0.0) / z if z > 0 else 1.0 / len(ns)
    return out


def counts(expr) -> Counter:
    return counts_of(names(expr))


def posterior(ev: Counter | dict, base: dict, a: float) -> dict:
    """Dirichlet posterior mean, per type."""
    out = {}
    for t, ns in BYT.items():
        N = sum(ev.get(n, 0.0) for n in ns)
        for n in ns:
            out[n] = (ev.get(n, 0.0) + a * base[n]) / (N + a)
    return out


def mix(P: dict, Q: dict, lam: float) -> dict:
    """(1 - lam) P + lam Q, per type (both already normalised per type)."""
    return {n: (1 - lam) * P[n] + lam * Q[n] for n in VOC}


def bits(expr, P: dict) -> float:
    return -sum(k * math.log2(max(P.get(n, 0.0), 1e-300)) for n, k in counts(expr).items())


def logw(P: dict) -> dict:
    return {n: math.log(max(p, 1e-300)) for n, p in P.items()}
