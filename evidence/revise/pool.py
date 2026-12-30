"""Bayesian pooled synthesis on binary features with dependent legal inputs.

Same length prior as freecold. Integrate unmeasured and impossible cells out
of the posterior. Maximize expected agreement only on public legal inputs,
using their true multiplicities. No conditioning on private labels beyond
the paid transcript. The prior is over ambient Boolean functions, hence
functions that coincide on legal inputs contribute combined prior mass.
"""
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np
from .freecold import _tables, _count
from .program import factor, rebind


@lru_cache(maxsize=1)
def _public(d, data):
    # Compression is exact, even with nonuniform duplicate input patterns.
    X = np.frombuffer(data, dtype=np.uint8).reshape(-1, d)
    _, index, inverse, weights = np.unique(X @ (1 << np.arange(d)),
        return_index=True, return_inverse=True, return_counts=True)
    legal = X[index]
    out = []
    for k in range(min(d, 4) + 1):
        cols = list(combinations(range(d), k))
        code = np.zeros((len(cols), len(legal)), dtype=np.uint8)
        for bit in range(k):
            code |= legal[:, [c[bit] for c in cols]].T << bit
        out.append((cols, code))
    return out, inverse, weights


@lru_cache(maxsize=5)
def _prior(k):
    codes, bits, weights, work = _tables(k)
    w = np.zeros(1 << (1 << k))
    w[codes] = weights
    votes = np.zeros((len(w), bits.shape[1]), dtype=np.uint8)
    votes[codes] = bits
    return w, votes, work


@lru_cache(maxsize=256)
def _subsets(byte):
    v = np.arange(256, dtype=np.uint16)
    return v[(v & byte) == v]


def _marginal(k, care, answer, w, votes):
    # Only enumerate completions of unforced cells.
    free = ((1 << (1 << k)) - 1) ^ int(care)
    codes = ((_subsets(free >> 8)[:, None] << 8) |
             _subsets(free & 255)[None, :] | answer).ravel()
    keep = codes[w[codes] > 0]
    weights = w[keep]
    # Marginalize all completions, including their possible values at
    # impossible cells. Those cells never enter the final decision utility.
    sums = np.einsum('j,ji->i', weights, votes[keep])
    return sums, weights.sum(), len(keep), len(codes)


def solve(X, ids, y, stats=None):
    X, ids, y = np.asarray(X), np.asarray(ids), np.asarray(y)
    if (X.ndim != 2 or not 1 <= X.shape[1] <= 15 or len(X) > 4096
            or not ((X == 0) | (X == 1)).all()
            or ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
            or (ids < 0).any() or (ids >= len(X)).any()
            or y.shape != ids.shape or not ((y == 0) | (y == 1)).all()):
        raise ValueError("require binary legal inputs, valid paid ids, aligned binary replies")
    if stats is None:
        stats = {}
    y = y.astype(bool)
    d = X.shape[1]
    bank, inverse, weights = _public(d, X.astype(np.uint8).tobytes())
    observed = inverse[ids]
    stats.update(rows=len(y), legal=len(weights), tested=0, compatible=0, distinct_completions=0,
                 projections=0, catalogue_ops=0, catalogue_build_ops=0)
    floor = len(y)
    partial = []
    for k, (cols, code) in enumerate(bank):
        n = 1 << k
        offsets = code[:, observed] + n * np.arange(len(cols))[:, None]

        def tally(mask):
            return np.bincount(offsets[:, mask].ravel(),
                               minlength=len(cols)*n).reshape(-1, n)
        pos, neg = tally(y), tally(~y)
        errors = np.minimum(pos, neg).sum(axis=1)
        floor = min(floor, int(errors.min()))
        bits = np.uint16(1) << np.arange(n, dtype=np.uint16)
        care = (pos != neg).astype(np.uint16) @ bits
        answer = (pos > neg).astype(np.uint16) @ bits
        partial.append((errors, care, answer, pos-neg))
        stats["projections"] += len(cols)

    vote = np.zeros(len(weights))
    mass = 0.
    for k, (cols, code) in enumerate(bank):
        errors, care, answer, _ = partial[k]
        good = np.flatnonzero(errors == floor)
        if not len(good):
            continue
        before = _tables.cache_info().misses
        prior, votes, work = _prior(k)
        stats["catalogue_ops"] += work
        if _tables.cache_info().misses != before:
            stats["catalogue_build_ops"] += work
        local = {}
        norm = comb(d, k)
        for j in good:
            key = care[j], answer[j]
            if key not in local:
                local[key] = _marginal(k, *key, prior, votes)
                stats["distinct_completions"] += local[key][-1]
            v, m, count, tested = local[key]
            stats["tested"] += tested
            stats["compatible"] += count
            mass += m / norm
            vote += (v / norm)[code[j]]
    if mass <= 0:
        raise ArithmeticError("no compatible function")
    signed = (2 * vote / mass - 1) * weights
    best = -np.inf
    for k, (cols, code) in enumerate(bank):
        errors, _, _, signs = partial[k]
        for j in np.flatnonzero(errors == floor):
            sums = np.bincount(code[j], weights=signed, minlength=1 << k)
            chosen = np.where(signs[j] != 0, signs[j] > 0,
                              np.where(abs(sums) < 1e-11, y[0], sums > 0))
            quality = float(np.where(chosen, sums, -sums).sum() / len(X))
            if quality > best + 1e-12:
                best, selected, bits = quality, cols[j], chosen
    ast = rebind(factor(bits, len(selected)), selected or (0,))
    stats.update(errors=floor, support=len(selected), leaves=_count(ast),
                 posterior_expected_accuracy=(1+best)/2)
    return ast
