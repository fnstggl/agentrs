"""How far to generalise from one example: variants of a program with chosen leaf types opened, and a learned rule.

A leaf is a nullary part of a verified program: a constant (C, D, I), segmentation (S), sort key (K), predicate (P) or
action (A). Opening a type turns every such leaf into a typed slot (equal leaves share one slot). Slot values are tried
best first: values seen in earlier solutions under the same parent operation, then of the same type, then the rest.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

import numpy as np

from . import templates as T
from .substrate import EXTRA
from ..ws.dsl import PRIMS
from ..ws.program import names

ALL = {**PRIMS, **EXTRA}
KEEP_TYPES = ("C", "D", "I")
OPENABLE = ("S", "K", "P", "A")
NULLARY = defaultdict(list)
for _n, _p in ALL.items():
    if not _p.args and not (_n[0] == "c" and _n[1:].isdigit()):
        NULLARY[_p.ret].append(_n)


def leaf_type(name: str) -> str | None:
    t = T.slot_type(name)
    if t:
        return t
    p = ALL.get(name)
    return p.ret if p is not None and not p.args and p.ret in OPENABLE else None


def leaves(e, parent=None, pos=0):
    """[(leaf name, type, parent operation, argument position)] of the openable leaves."""
    if len(e) == 1:
        t = leaf_type(e[0]) if e[0] != "x" else None
        return [(e[0], t, parent, pos)] if t else []
    return [z for i, c in enumerate(e[1:], 1) for z in leaves(c, e[0], i)]


def open_types(e, kinds):
    """(tree, first binding) with every leaf of the given types opened; equal leaves of a type share a slot."""
    seen, bind = {}, {}

    def go(e):
        if len(e) == 1 and e[0] != "x":
            t = leaf_type(e[0])
            if t in kinds:
                if (t, e[0]) not in seen:
                    s = f"?{t}{sum(1 for k in seen if k[0] == t)}"
                    seen[(t, e[0])] = s
                    bind[s] = e[0]
                return (seen[(t, e[0])],)
            return e
        return (e[0],) + tuple(go(c) for c in e[1:])
    return go(e), bind


def variants(e) -> list:
    """Every choice of opened types that changes something: "" (exact), "CDI", "CDI+S", ... """
    present = [t for t in OPENABLE if any(z[1] == t for z in leaves(e))]
    out, seen = [("exact", ())], {e}
    for m in range(2 ** len(present)):
        kinds = tuple(t for i, t in enumerate(present) if m >> i & 1)
        t, _ = open_types(e, KEEP_TYPES + kinds)
        if t not in seen:
            seen.add(t)
            out.append(("CDI" + "".join("+" + k for k in kinds), KEEP_TYPES + kinds))
    return out


class LeafStats:
    """Experience about leaves: which values occurred under which parent, and how often two solutions of the same shape
    differed in a leaf of that type (the variability a new example should be generalised by)."""

    def __init__(self):
        self.under = defaultdict(Counter)                  # (parent, position) -> Counter(value)
        self.of_type = defaultdict(Counter)
        self.shapes = defaultdict(list)                    # all-open tree -> leaf value lists

    def add(self, e) -> None:
        ls = leaves(e)
        for v, t, p, i in ls:
            self.under[(p, i)][v] += 1
            self.of_type[t][v] += 1
        self.shapes[skeleton(e)].append([(v, t, p, i) for v, t, p, i in ls])

    def variability(self, t: str, parent: str | None = None) -> tuple:
        """(share of pairs with the same skeleton whose leaf of this type (under this parent) differs, log pairs)."""
        d = n = 0
        for lst in self.shapes.values():
            for a in range(len(lst)):
                for b in range(a):
                    for x, y in zip(lst[a], lst[b]):
                        if x[1] == t and (parent is None or x[2] == parent):
                            n += 1
                            d += x[0] != y[0]
        return ((d + 1) / (n + 2), math.log1p(n))


def skeleton(e):
    """All leaves replaced by their type: programs with equal skeletons differ only in leaves."""
    if len(e) == 1:
        t = leaf_type(e[0]) if e[0] != "x" else None
        return ("?" + t,) if t else e
    return (e[0],) + tuple(skeleton(c) for c in e[1:])


def slot_parents(tree) -> dict:
    out = {}

    def go(e):
        for i, c in enumerate(e[1:], 1):
            if c[0][0] == "?" and c[0] not in out:
                out[c[0]] = (e[0], i)
            go(c)
    go(tree)
    return out


def ranked_bindings(tree, bind: dict, dom: dict, stats: LeafStats, roles: dict | None = None, cap: int = 400):
    """Slot assignments in decreasing (approximate) plausibility, best first over the product of ranked values."""
    ss = T.slots(tree)
    par = slot_parents(tree)
    vals, cost = [], []
    for s in ss:
        t = s[1]
        cand = list(dom[t]) if t in dom and t in KEEP_TYPES else list(NULLARY[t])
        if bind.get(s) in cand:
            cand.remove(bind[s])
            cand.insert(0, bind[s])
        u, o = stats.under[par.get(s)], stats.of_type[t]
        w = []
        for k, v in enumerate(cand):
            lit = t == "C" and v[1:].isdigit()
            x = 0.0 if lit else 4.0 * u[v] + 1.0 * o[v]
            if lit and roles is not None:
                x = 6.0 * ("added" in roles.get(v, ())) + 2.0 * ("grows" in roles.get(v, ())) + 1.0 * ("shrinks" in roles.get(v, ()))
            w.append(x + 1.0 / (k + 1) + (1.0 if v == bind.get(s) else 0.0))
        o_ = sorted(range(len(cand)), key=lambda i: (-w[i], i))
        z = sum(w)
        vals.append([cand[i] for i in o_])
        cost.append([-math.log(w[i] / z) for i in o_])
    if not ss:
        yield {}
        return
    start = (0,) * len(ss)
    heap, seen, n = [(sum(c[0] for c in cost), start)], {start}, 0
    while heap and n < cap:
        c, ix = heapq.heappop(heap)
        yield {s: vals[i][ix[i]] for i, s in enumerate(ss)}
        n += 1
        for i in range(len(ss)):
            if ix[i] + 1 < len(vals[i]):
                j = ix[:i] + (ix[i] + 1,) + ix[i + 1:]
                if j not in seen:
                    seen.add(j)
                    heapq.heappush(heap, (c - cost[i][ix[i]] + cost[i][ix[i] + 1], j))


F_NAMES = ("bias", "exact", "opens_S", "opens_K", "opens_P", "opens_A", "log_bindings", "ops", "var_S", "var_K", "var_P", "var_A",
           "varxopen", "not_open_var", "skeleton_seen", "evidence", "substrate", "root_G_ops", "same_skeleton_values")


def features(e, name: str, kinds: tuple, stats: LeafStats) -> np.ndarray:
    """Information available when one program has just been verified: its structure and earlier solutions only."""
    ls = leaves(e)
    tree, _ = open_types(e, kinds) if kinds else (e, {})
    nb = sum(math.log(max(1, 10 if s[1] == "C" else 8 if s[1] == "D" else 3 if s[1] == "I" else len(NULLARY[s[1]])))
             for s in T.slots(tree))
    var = {t: stats.variability(t) for t in OPENABLE}
    pv = {}
    for v, t, p, i in ls:
        if t in OPENABLE:
            pv.setdefault(t, []).append(0.5 * var[t][0] + 0.5 * stats.variability(t, p)[0])
    pv = {t: float(np.mean(x)) for t, x in pv.items()}
    opened = [t for t in OPENABLE if t in kinds and t in pv]
    closed = [t for t in pv if t not in opened]
    sk = stats.shapes.get(skeleton(e), [])
    return np.array([1.0, name == "exact", *(float(t in opened) for t in OPENABLE), nb / 5, len(names(e)) / 8,
                     *(pv.get(t, 0.0) * float(t in opened) for t in OPENABLE),
                     sum(pv[t] for t in opened), sum(pv[t] for t in closed) if name != "exact" else 0.0, math.log1p(len(sk)),
                     math.log1p(sum(len(x) for x in stats.shapes.values())) / 5,
                     float(any(n in EXTRA for n in names(e))), sum(ALL[n].ret == "G" for n in names(e) if n in ALL) / 3,
                     float(len({tuple(v[0] for v in x) for x in sk}) > 1)], dtype=float)


class GeneralisationRule:
    """U_theta: ridge regression of downstream utility on (program, opened types, experience statistics)."""

    def __init__(self, l2: float = 5.0):
        self.l2, self.w = l2, None

    def fit(self, X, r):
        X, r = np.asarray(X, float), np.asarray(r, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.mu[0], self.sd[0] = 0, 1
        Z = (X - self.mu) / self.sd
        R = self.l2 * np.eye(Z.shape[1])
        R[0, 0] = 1e-6
        self.w = np.linalg.solve(Z.T @ Z + R, Z.T @ r)
        return self

    def choose(self, e, stats: LeafStats) -> tuple:
        vs = variants(e)
        q = [float((features(e, n, k, stats) - self.mu) / self.sd @ self.w) for n, k in vs]
        return vs[int(np.argmax(q))]
