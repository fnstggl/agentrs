"""Sparse parent-set learning for one mechanism version (RES-E, clr.mech).

Greedy forward selection (then one backward pass) over candidate inputs, scored by the EXACT NIG log marginal
likelihood of the version's own rows plus a sparsity prior log pi(P) = -|P| log(d) (d = number of candidates; a
Bonferroni-style prior that keeps the expected number of spurious inclusions O(1) under the null). The search space
is small (d <= ~30) and every score is a closed-form Bayesian evidence, so no held-out split is needed; a held-out
check (``holdout_r2``) is reported alongside for transparency.

What the selected set means is decided separately (clr.mech.identify): it is the MAP *predictive* parent set of the
version's conditional p(y | x_P). It is a CAUSAL parent set only under the identification assumptions stated there.
"""
from __future__ import annotations

import numpy as np

from .nig import NIG


def evidence(fb, Xs, y, P, alpha, a0, b0, w=None) -> float:
    Phi = fb(Xs, P)
    s = NIG(Phi.shape[1], alpha, a0, b0)
    s.add(Phi, y, w)
    return s.lml()


def select_parents(fb, Xs, y, candidates, alpha, a0, b0, w=None, max_parents: int = 6, penalty=None,
                   start=(), forced=()) -> dict:
    """Returns {"P": tuple, "score": float, "path": [(P, score)], "marginal": {i: delta_score for single removal}}."""
    cand = [int(c) for c in candidates]
    d = max(1, len(cand))
    pen = np.log(d) if penalty is None else float(penalty)

    def score(P):
        return evidence(fb, Xs, y, tuple(sorted(P)), alpha, a0, b0, w) - pen * len(P)

    P = set(int(c) for c in start) | set(int(c) for c in forced)
    best = score(P)
    path = [(tuple(sorted(P)), best)]
    while len(P) < max_parents:
        trial = [(score(P | {c}), c) for c in cand if c not in P]
        if not trial:
            break
        s, c = max(trial)
        if s <= best:
            break
        P.add(c)
        best = s
        path.append((tuple(sorted(P)), best))
    # one backward pass (remove anything whose removal improves the score)
    changed = True
    while changed and P:
        changed = False
        for c in sorted(P):
            if c in forced:
                continue
            s = score(P - {c})
            if s > best:
                P.discard(c)
                best = s
                changed = True
                path.append((tuple(sorted(P)), best))
                break
    marginal = {}
    for c in sorted(P):
        marginal[c] = float(best - score(P - {c}))       # log Bayes factor for keeping c (given the others)
    return {"P": tuple(sorted(P)), "score": float(best), "path": path, "marginal": marginal}


def holdout_r2(fb, Xs, y, P, alpha, a0, b0, frac: float = 0.25, seed: int = 0) -> float:
    n = len(y)
    if n < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    k = int(n * frac)
    te, tr = idx[:k], idx[k:]
    Phi = fb(Xs, P)
    s = NIG(Phi.shape[1], alpha, a0, b0)
    s.add(Phi[tr], y[tr])
    pred = s.mean(Phi[te])
    v = float(np.var(y[te]))
    return float(1.0 - np.mean((pred - y[te]) ** 2) / max(v, 1e-12))
