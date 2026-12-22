"""Selection rules: expressions whose value is a SET of objects of a segmented grid, and a cost-ordered search over them.

    atom                a visible property (every property of the base language, single cells, enclosed cells, ...)
    rel(S)              objects standing in a relation to a member of S (inside, beside, beyond, same colour, ...)
    max_k(S), min_k(S)  members of S with the largest / smallest value of a key
    not(S)  and(S,T)  or(S,T)

Sets are bit sets, so a rule costs microseconds. HAND-ADDED SUBSTRATE, the same for every learner. What a learner may add are named
rules (see ops.py); they are looked up in `names` and behave like atoms.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..ws.dsl import PRIMS
from ..ws.grid import segment
from .place import PLACE

DIR = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
_BASE = [n for n, p in PRIMS.items() if p.ret == "P" and not p.args]
SEGS = ("cc4", "cc8", "mc4", "mc8", "col", "px")
KEYS = {"size": lambda o: o.size, "h": lambda o: o.h, "w": lambda o: o.w, "row": lambda o: o.r0 + o.r1, "col": lambda o: o.c0 + o.c1,
        "colors": lambda o: o.ncolors(), "minor": lambda o: int((o.colors != o.color).sum()), "holes": lambda o: int(o.holes().sum())}
SCALE = 4


class View:
    """One segmented grid with its relations, computed on demand. Object i is bit i."""

    def __init__(self, g, seg: str):
        self.ctx = segment(g, seg)
        self.objs, self.seg = self.ctx.objs, seg
        self.n = len(self.objs)
        self.all = (1 << self.n) - 1
        self._r: dict = {}
        self._k: dict = {}

    def atom(self, name: str) -> int:
        v = self._r.get(name)
        if v is None:
            v = self._r[name] = ATOMS[name](self)
        return v

    def rel(self, name: str) -> list:
        """rel[i] = bit set of objects j for which i stands in the relation to j (never i itself)."""
        v = self._r.get(name)
        if v is None:
            f = RELS[name]
            ps = f(self)
            v = self._r[name] = ps
        return v

    def key(self, k: str) -> list:
        v = self._k.get(k)
        if v is None:
            v = self._k[k] = [KEYS[k](o) for o in self.objs]
        return v


def _pred(name):
    fn = (PRIMS.get(name) or PLACE[name]).fn()
    return lambda V: sum(1 << i for i, o in enumerate(V.objs) if fn(o, V.ctx))


def _prop(fn):
    return lambda V: sum(1 << i for i, o in enumerate(V.objs) if fn(o, V))


ATOMS = {n: _pred(n) for n in _BASE}
ATOMS |= {"p_cell": _prop(lambda o, V: o.size == 1), "p_line": _prop(lambda o, V: o.size > 1 and min(o.h, o.w) == 1),
          "p_diag": _prop(lambda o, V: o.size > 1 and o.h == o.w == o.size),
          "p_mid": _prop(lambda o, V: abs(o.r0 + o.r1 - V.ctx.H + 1) <= 1 and abs(o.c0 + o.c1 - V.ctx.W + 1) <= 1),
          "p_nearly_rect": _prop(lambda o, V: o.size > 2 and o.size < o.h * o.w and 4 * o.size >= 3 * o.h * o.w)}


def _pairs(test):
    def f(V):
        return [sum(1 << j for j, q in enumerate(V.objs) if j != i and test(o, q)) for i, o in enumerate(V.objs)]
    return f


def _enclosed(V):
    """i lies in cells cut off from the grid border by object j."""
    out = [0] * V.n
    for j, q in enumerate(V.objs):
        h = q.holes()
        if not h.any():
            continue
        for i, o in enumerate(V.objs):
            if i != j and o.r0 >= q.r0 and o.r1 <= q.r1 and o.c0 >= q.c0 and o.c1 <= q.c1 and h[o.rows - q.r0, o.cols - q.c0].all():
                out[i] |= 1 << j
    return out


def _pocket(V):
    """i lies in j's bounding box with j on at least three of its four sides (open containers)."""
    out = [0] * V.n
    for j, q in enumerate(V.objs):
        if q.size < 4:
            continue
        m = q.mask()
        for i, o in enumerate(V.objs):
            if i == j or o.r0 < q.r0 or o.r1 > q.r1 or o.c0 < q.c0 or o.c1 > q.c1:
                continue
            r, c = o.rows[0] - q.r0, o.cols[0] - q.c0
            if bool(m[:r, c].any()) + bool(m[r + 1:, c].any()) + bool(m[r, :c].any()) + bool(m[r, c + 1:].any()) >= 3:
                out[i] |= 1 << j
    return out


def _adjacent(V):
    return [sum(1 << j for j in V.ctx.neighbours(o)) for o in V.objs]


def _beyond(d):
    dr, dc = d
    return _pairs(lambda o, q: (dr == 0 or (o.r1 < q.r0 if dr < 0 else o.r0 > q.r1)) and (dc == 0 or (o.c1 < q.c0 if dc < 0 else o.c0 > q.c1)))


RELS = {"within": _pairs(lambda o, q: q.size > 1 and q.r0 <= o.r0 and o.r1 <= q.r1 and q.c0 <= o.c0 and o.c1 <= q.c1),
        "around": _pairs(lambda o, q: o.size > 1 and o.r0 <= q.r0 and q.r1 <= o.r1 and o.c0 <= q.c0 and q.c1 <= o.c1),
        "enclosed": _enclosed, "pocket": _pocket, "adjacent": _adjacent,
        "same_color": _pairs(lambda o, q: o.color == q.color), "same_size": _pairs(lambda o, q: o.size == q.size),
        "same_shape": _pairs(lambda o, q: o.shape_key() == q.shape_key()),
        "same_rows": _pairs(lambda o, q: o.r0 <= q.r1 and q.r0 <= o.r1), "same_cols": _pairs(lambda o, q: o.c0 <= q.c1 and q.c0 <= o.c1),
        **{f"beyond_{n}": _beyond(d) for n, d in DIR.items()}}
UNARY = ["not"] + list(RELS) + [f"{e}_{k}" for k in KEYS for e in ("max", "min")]
BINARY = ["and", "or"]


def unary(name: str, V: View, s: int) -> int:
    if name == "not":
        return V.all & ~s
    if name in RELS:
        r = V.rel(name)
        return sum(1 << i for i in range(V.n) if r[i] & s) if s else 0
    if not s:
        return 0
    k = V.key(name[4:])
    m = [k[i] for i in range(V.n) if s >> i & 1]
    b = max(m) if name[:3] == "max" else min(m)
    return sum(1 << i for i in range(V.n) if s >> i & 1 and k[i] == b)


def value(e, V: View, names: dict) -> int:
    """Value of a rule. names: rules a learner has added, name -> expression."""
    n = e[0]
    if len(e) == 1:
        return V.atom(n) if n in ATOMS else value(names[n], V, names)
    if len(e) == 2:
        return unary(n, V, value(e[1], V, names))
    a, b = value(e[1], V, names), value(e[2], V, names)
    return a & b if n == "and" else a | b


def expand(e, names: dict):
    """The rule with every added name replaced by its definition."""
    if len(e) == 1:
        return expand(names[e[0]], names) if e[0] in names else e
    return (e[0],) + tuple(expand(c, names) for c in e[1:])


def size(e, names: dict | None = None) -> int:
    e = expand(e, names) if names else e
    return 1 + sum(size(c) for c in e[1:])


def symbols(e) -> list:
    return [e[0]] + [s for c in e[1:] for s in symbols(c)]


# innate log weights: atoms and connectives alike, a preference for plain properties and for "every object"
INNATE = {"p_true": 1.5, "and": 1.0, "or": -0.5, "not": 1.0}


def costs(logw: dict, names: dict) -> dict:
    """Integer cost of each production (4 units per bit) from log weights; one shared distribution over all productions."""
    ps = list(ATOMS) + UNARY + BINARY + list(names)
    w = np.array([logw.get(n, 0.0) + (1.5 if n in ATOMS or n in names else 0.0) for n in ps])
    lp = w - (w.max() + math.log(np.exp(w - w.max()).sum()))
    return {n: max(1, int(round(-x / math.log(2) * SCALE))) for n, x in zip(ps, lp)}


def search(views: list, cost: dict, names: dict, budget: int, hit, max_cost: int = 400) -> tuple:
    """Enumerate rules by cost. views: segmented grids; a rule's value is its bit set on each. hit(expr, vals) is called for every new
    value and stops the search by returning True. Every rule evaluated costs one evaluation. Returns (evaluations, stopped)."""
    bank, seen, evals = defaultdict(list), set(), 0
    atoms = sorted([(c, n) for n, c in cost.items() if n in ATOMS or n in names])
    un = [(cost[n], n) for n in UNARY if n in cost]
    bi = [(cost[n], n) for n in BINARY if n in cost]
    empty = tuple([0] * len(views))

    def offer(e, vals, c) -> bool:
        if vals in seen or vals == empty:
            return False
        seen.add(vals)
        bank[c].append((e, vals))
        return hit(e, vals, evals)
    ai = 0
    for c in range(1, max_cost + 1):
        while ai < len(atoms) and atoms[ai][0] <= c:
            n = atoms[ai][1]
            ai += 1
            evals += 1
            if offer((n,), tuple(value((n,), V, names) for V in views), c):
                return evals, True
            if evals >= budget:
                return evals, False
        for pc, n in un:
            for e, vals in bank.get(c - pc, ()) if c > pc else ():
                if n == "not" and e[0] == "not":
                    continue
                evals += 1
                if offer((n, e), tuple(unary(n, V, s) for V, s in zip(views, vals)), c):
                    return evals, True
                if evals >= budget:
                    return evals, False
        for pc, n in bi:
            r = c - pc
            for a in range(1, r // 2 + 1):
                A, Z = bank.get(a), bank.get(r - a)
                if not A or not Z:
                    continue
                for i, (e, x) in enumerate(A):
                    for j, (f, y) in enumerate(Z):
                        if a == r - a and j <= i:
                            continue
                        evals += 1
                        v = tuple(p & q for p, q in zip(x, y)) if n == "and" else tuple(p | q for p, q in zip(x, y))
                        if offer((n, e, f), v, c):
                            return evals, True
                        if evals >= budget:
                            return evals, False
    return evals, False
