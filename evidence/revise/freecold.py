"""Cold Bayesian Boolean induction, unbounded literal reuse on <=4 variables.

The hypothesis class contains *every* Boolean function supported on up to
four of the public coordinates. A truth table is used only for search. The
single exported expression is compiled by cofactor expansion. No target
programs or acquisition state. Conditional on minimal training errors, take
the posterior-accuracy-optimal sparse prediction on uniform public inputs.
"""
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np
from .program import factor, rebind


def _costs(k):
    """Minimum binary-formula leaf count. Negation costs no additional leaf."""
    width = 1 << k
    full = (1 << width) - 1
    levels = [None, np.array([sum(1 << i for i in range(width) if i >> j & 1)
                             for j in range(k)], dtype=np.uint16)]
    cost = np.full(full + 1, 255, np.uint8)
    cost[0], cost[levels[1]] = 0, 1
    ops = 0
    # Modulo output negation, these are the five nontrivial two-input gates.
    # Keep polarity with output 0 on the all-zero input. Exhaust conjunctive,
    # disjunctive and parity compositions in increasing expression length.
    while np.any(cost[::2] == 255):
        n = len(levels)
        for l in range(1, n // 2 + 1):
            a, b = levels[l][:, None], levels[n-l][None, :]
            ops += 5 * a.size * b.size
            for out in (a & b, a | b, a ^ b, a & ~b, b & ~a):
                cost[out] = np.minimum(n, cost[out])
        levels.append(np.flatnonzero(cost == n).astype(np.uint16))
        if not levels[-1].size:
            raise RuntimeError("incomplete grammar")
    cost[1::2] = cost[-2::-2].copy()
    return cost, ops


@lru_cache(maxsize=5)
def _tables(k):
    cost, work = _costs(k)
    width = 1 << k
    codes = np.arange(len(cost), dtype=np.uint16)
    bits = ((codes[:, None] >> np.arange(width, dtype=np.uint16)) & 1).astype(np.uint8)
    # Count each function exactly once by its essential variables.
    full_support = np.ones(len(codes), dtype=bool)
    for j in range(k):
        full_support &= (bits != bits[:, np.arange(width) ^ (1 << j)]).any(axis=1)
    codes, bits = codes[full_support], bits[full_support]
    size = cost[full_support]
    # Universal length penalty followed by uniform choice of essential slots
    # and uniform logical function in that size/support stratum.
    prior = 2. ** (-size.astype(float)) / np.bincount(size)[size]
    return codes, bits, prior, work


@lru_cache(maxsize=11)
def _supports(d):
    all_x = (np.arange(1 << d)[:, None] >> np.arange(d)) & 1
    out = []
    for k in range(min(d, 4) + 1):
        cols = list(combinations(range(d), k))
        keys = (all_x[:, cols] @ (1 << np.arange(k))).T.astype(np.uint8)
        out.append((cols, keys))
    return out


def _count(t):
    return 1 if type(t) is int else sum(_count(c) for c in t[1:])


def solve(X, y, stats=None):
    """Fit from scratch. Returns int leaves or tuples over !, &, |, ^."""
    X, y = np.asarray(X), np.asarray(y)
    if (X.ndim != 2 or not X.shape[0] or not 1 <= X.shape[1] <= 10
            or y.shape != (len(X),) or not ((X == 0) | (X == 1)).all()
            or not ((y == 0) | (y == 1)).all()):
        raise ValueError("require aligned binary rows with 1..10 columns")
    if stats is None:
        stats = {}
    stats.update(rows=len(X), tested=0, compatible=0, projections=0, catalogue_ops=0,
                 catalogue_build_ops=0)
    d = X.shape[1]
    ids = X.astype(np.int64) @ (1 << np.arange(d))
    y = y.astype(bool)
    partial = []
    floor = len(ids)
    # Every projection lower bound is achievable by a function in this class.
    for k, (cols, universe) in enumerate(_supports(d)):
        width = 1 << k
        offset = universe[:, ids] + np.arange(len(cols))[:, None] * width

        def tally(mask):
            return np.bincount(offset[:, mask].ravel(),
                               minlength=len(cols)*width).reshape(-1, width)
        pos, neg = tally(y), tally(~y)
        mistakes = np.minimum(pos, neg).sum(axis=1)
        floor = min(floor, int(mistakes.min()))
        forced = (pos != neg).astype(np.uint16) @ (np.uint16(1) << np.arange(width, dtype=np.uint16))
        target = (pos > neg).astype(np.uint16) @ (np.uint16(1) << np.arange(width, dtype=np.uint16))
        partial.append((mistakes, forced, target, pos - neg))
        stats['projections'] += len(cols)

    # Conditional prior on all minimum-error hypotheses, with no ranking ties
    # broken by borrowing information from other target instances.
    vote = np.zeros(1 << d)
    mass = 0.
    for k, (cols, universe) in enumerate(_supports(d)):
        mistakes, forced, target, _ = partial[k]
        possible = np.flatnonzero(mistakes == floor)
        if not len(possible):
            continue
        before = _tables.cache_info().misses
        codes, bits, prior, work = _tables(k)
        stats["catalogue_ops"] += work
        if _tables.cache_info().misses != before:
            stats["catalogue_build_ops"] += work
        for j in possible:
            keep = np.flatnonzero((codes & forced[j]) == target[j])
            stats["tested"] += len(codes)
            stats["compatible"] += len(keep)
            if len(keep):
                weights = prior[keep] / comb(d, k)
                mass += weights.sum()
                local = (bits[keep] * weights[:, None]).sum(axis=0)
                vote += local[universe[j]]
    if mass <= 0:
        raise ArithmeticError("no fitted Boolean function")
    signed = 2 * vote / mass - 1

    # For each admissible support maximize expected agreement cell by cell
    # subject to fitting the observed majority in occupied cells. Empty and
    # exactly tied cells follow the model average; resolve exact ties by y[0].
    best = -np.inf
    for k, (cols, universe) in enumerate(_supports(d)):
        mistakes, _, _, sign = partial[k]
        for j in np.flatnonzero(mistakes == floor):
            sums = np.bincount(universe[j], weights=signed, minlength=1 << k)
            chosen = np.where(sign[j] != 0, sign[j] > 0,
                              np.where(abs(sums) <= 1e-11, y[0], sums > 0))
            gain = float(np.where(chosen, sums, -sums).sum() / len(signed))
            if gain > best + 1e-12:
                best, decision, selected = gain, chosen, cols[j]
    ast = rebind(factor(decision, len(selected)), selected or (0,))
    stats.update(errors=floor, leaves=_count(ast), support=len(selected),
                 posterior_expected_accuracy=(1 + best) / 2)
    return ast
