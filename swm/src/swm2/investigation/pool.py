"""A large stock of really different mechanisms. ``memory.random_tree`` knows only about 14 (found 2026-12-27, ledger V19): its worlds share mechanisms, and "never met in practice" cannot be
said with it. Here: two to four operations on two or three quantities, no two alike (correlation below 0.8 under every order of arguments), split into halves for practice and
examination, so that a mechanism of the examination has no relative in practice."""
from __future__ import annotations

import functools
import itertools

import numpy as np

from . import builder as U
from . import memory as Y
from . import sources as S

OPS, UNARY = U.OPS, [o for o in U.OPS if o in U.UNARY]
BIN = [o for o in OPS if o not in UNARY]
R = 400


def draw(r):
    """A random program of two to four operations; every new step uses the latest result."""
    a, k = int(r.choice([2, 3])), int(r.integers(2, 5))
    t = (BIN[r.integers(len(BIN))], 0, 1)
    for _ in range(k - 1):
        o = OPS[r.integers(len(OPS))]
        if o in UNARY:
            t = (o, t, t)
            continue
        b = int(r.integers(a))
        t = (o, t, b) if r.random() < 0.5 else (o, b, t)
    return Y.strip(t)[0]


def unit(B):
    B = B - B.mean(-1, keepdims=True)
    return B / (np.linalg.norm(B, axis=-1, keepdims=True) + 1e-12)


@functools.lru_cache(None)
def stock(tries=4000, seed=0, level=0.8):
    """-> (practice, examination): two tuples of trees. Everything is drawn once; whoever is alike to an earlier one is left out."""
    r, keep = S.rng("stock", seed), []
    for _ in range(tries):
        t = draw(r)
        a, k = U.size(t)
        if a < 2 or k < 2 or len(set(_leaves(t))) != a:
            continue
        B = Y.behaviour(t)
        v = B[0]
        if not np.isfinite(B).all() or v.std() < 0.5 or np.abs(v - v.mean()).max() > 6 * v.std() or _easy(v, a) > 0.65:
            continue
        N = unit(B)
        if any(np.abs(N @ q).max() > level for b, q, _ in keep if b == a):
            continue
        keep.append((a, N[0], t))
    o = r.permutation(len(keep))
    h = len(o) // 2
    return tuple(keep[i][2] for i in o[:h]), tuple(keep[i][2] for i in o[h:])


def _leaves(t):
    return [t] if isinstance(t, int) else [q for x in t[1:] for q in _leaves(x)]


@functools.lru_cache(None)
def _basis(a):
    F = [Y.PROBE[j] for j in range(a)] + [U.std(U.V.compute(o, Y.PROBE[i], Y.PROBE[j]), R) for o in OPS for i in range(a) for j in range(a) if i != j or o in UNARY]
    A = np.stack([U.std(f, R) for f in F])
    return A, np.linalg.inv(A @ A.T + 4 * np.eye(len(A)))


def _easy(v, a):
    """Share of the variance that single operations on the inputs explain together."""
    A, G = _basis(a)
    v = (v - v.mean()) / v.std()
    return 1 - ((v - (G @ (A @ v)) @ A) ** 2).mean()


def pick(part, key, k):
    """``k`` different mechanisms of one half (0 practice, 1 examination)."""
    s = stock()[part]
    return [s[i] for i in S.rng("stock pick", part, *key).permutation(len(s))[:k]]
