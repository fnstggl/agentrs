"""Geometry discovery for the `scrambled` T2-TAPE condition (hypothesis H-C2).

Assumption (weaker than being told the adjacency): the hidden mechanisms are LOCAL on SOME unknown cyclic 1-D order
of the L positions, and each output position j reads a set of 2r+1 input positions that contains j itself.
Method: for each output position j and each candidate set S of 3 input positions containing j, count pairs of tapes
whose inputs agree on S ("collisions") and the fraction of those pairs whose outputs y_j also agree. A deterministic
function of S has agreement 1; a wrong set has ~1/V. The winning sets define a graph (j -- its two partners); if it
is a single L-cycle, walking it gives the hidden order (up to rotation and reflection, which are harmless because
every task shares the same frame). Nothing is learned from programs; only (x, y) of the first task is used.
"""
from __future__ import annotations

import itertools

import numpy as np


def _agreement(Xs: np.ndarray, y: np.ndarray, V: int) -> float:
    code = np.zeros(len(Xs), np.int64)
    for c in range(Xs.shape[1]):
        code = code * V + Xs[:, c]
    order = np.argsort(code, kind="stable")
    code, yy = code[order], y[order]
    agree = total = 0
    start = 0
    for i in range(1, len(code) + 1):
        if i == len(code) or code[i] != code[start]:
            g = yy[start:i]
            if len(g) > 1:
                cnt = np.bincount(g, minlength=V)
                agree += int((cnt * (cnt - 1)).sum())
                total += len(g) * (len(g) - 1)
            start = i
    return agree / total if total else 0.0


def discover_cycle(X: np.ndarray, Y: np.ndarray, V: int, min_agree: float = 0.9):
    """Return an order (list of L positions) such that X[:, order] is a locally connected cyclic tape, or None."""
    n, L = X.shape
    partners = {}
    for j in range(L):
        best, best_s = None, -1.0
        others = [i for i in range(L) if i != j]
        for a, b in itertools.combinations(others, 2):
            s = _agreement(X[:, [a, j, b]], Y[:, j], V)
            if s > best_s:
                best, best_s = (a, b), s
        if best_s < min_agree:
            return None
        partners[j] = best
    # neighbour graph must be a single cycle in which the relation is symmetric
    adj = {j: set(p) for j, p in partners.items()}
    if any(len(v) != 2 or any(j not in adj[k] for k in v) for j, v in adj.items()):
        return None
    order, prev, cur = [0], None, 0
    while True:
        nxt = [k for k in adj[cur] if k != prev]
        if not nxt:
            return None
        prev, cur = cur, nxt[0]
        if cur == 0:
            break
        order.append(cur)
        if len(order) > L:
            return None
    return order if len(order) == L else None


class GeometryWrapper:
    """Wraps a tape learner: discovers the hidden cyclic order on the first task that allows it, then feeds the
    inner learner re-ordered tapes and maps its predictions back. Before discovery, tasks are buffered (bounded)."""

    def __init__(self, inner, V, max_buffer=8):
        self.inner, self.V = inner, V
        self.order = None
        self.inv = None
        self.buffer = []
        self.max_buffer = max_buffer
        self.events = []

    def _fwd(self, a):
        return a[:, self.order]

    def _back(self, a):
        return a[:, self.inv]

    def learn(self, ctx, x, y):
        if self.order is None:
            self.buffer.append((ctx, x, y))
            o = discover_cycle(np.asarray(x), np.asarray(y), self.V)
            if o is None:
                self.events.append(("geometry-not-yet", ctx))
                self.buffer = self.buffer[-self.max_buffer:]
                return
            self.order = np.array(o)
            self.inv = np.argsort(self.order)
            self.events.append(("geometry-found", ctx, list(map(int, o))))
            for c, xb, yb in self.buffer:
                self.inner.learn(c, self._fwd(xb), self._fwd(yb))
            self.buffer = []
            return
        self.inner.learn(ctx, self._fwd(x), self._fwd(y))

    def adapt(self, ctx, x, y):
        if self.order is None:
            return
        (getattr(self.inner, "adapt", None) or self.inner.learn)(ctx, self._fwd(x), self._fwd(y))

    def predict(self, ctx, x):
        if self.order is None:
            return np.zeros(np.asarray(x).shape, np.int64)
        return self._back(np.asarray(self.inner.predict(ctx, self._fwd(np.asarray(x)))))

    def program(self, ctx):
        return getattr(self.inner, "program", lambda c: None)(ctx)

    def stats(self):
        st = dict(getattr(self.inner, "stats", lambda: {})())
        st["geometry_found"] = self.order is not None
        return st

    @property
    def mods(self):
        return self.inner.mods
