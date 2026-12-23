"""Domains whose rules are plain sets, kept as bit sets in Python integers. One engine for the integers (nums.py) and for logic circuits (bools.py).

A Domain has the interface ops.py expects from rules.py: ATOMS, UNARY, BINARY, INNATE, View, value, expand, symbols, size, costs, search.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .rules import expand, size, symbols

SCALE = 4                                                                     # cost units per bit


class Domain:
    expand, symbols, size = staticmethod(expand), staticmethod(symbols), staticmethod(size)
    SEGS = ("set",)

    def __init__(self, atoms: dict, un: dict, bi: dict, sym: set, innate: dict, full: int, n: int):
        self.ATOMS, self.UN, self.BI, self.SYM, self.INNATE, self.FULL, self.n = atoms, un, bi, sym, innate, full, n
        self.UNARY, self.BINARY = list(un), list(bi)

    def View(self, x=None, seg=None):
        return SetView(self)                                                  # new each time: it remembers values of own rules, whose meaning changes between learners and with revisions

    def value(self, e, V, names: dict) -> int:
        n = e[0]
        if len(e) == 1:
            if n in self.ATOMS:
                return self.ATOMS[n]
            if n not in V.cache:
                V.cache[n] = self.value(names[n], V, names)
            return V.cache[n]
        if len(e) == 2:
            return self.UN[n](self.value(e[1], V, names))
        return self.BI[n](self.value(e[1], V, names), self.value(e[2], V, names))

    def costs(self, logw: dict, names: dict) -> dict:
        """Integer cost of each production from log weights, as in rules.py."""
        ps = list(self.ATOMS) + self.UNARY + self.BINARY + list(names)
        w = np.array([logw.get(n, 0.0) + (1.5 if n in self.ATOMS or n in names else 0.0) for n in ps])
        lp = w - (w.max() + math.log(np.exp(w - w.max()).sum()))
        return {n: max(1, int(round(-x / math.log(2) * SCALE))) for n, x in zip(ps, lp)}

    def search(self, views: list, cost: dict, names: dict, budget: int, hit, max_cost: int = 400) -> tuple:
        """Enumerate rules by cost, one evaluation each; only new values are kept. hit(expr, values, evaluations) may stop the search."""
        ATOMS, UN, BI, SYM = self.ATOMS, self.UN, self.BI, self.SYM
        V, bank, seen, evals = views[0], defaultdict(list), {0}, 0
        atoms = sorted((c, n) for n, c in cost.items() if n in ATOMS or n in names)
        un, bi, ai, last = [(cost[n], n) for n in self.UNARY if n in cost], [(cost[n], n) for n in self.BINARY if n in cost], 0, 0
        for c in range(1, max_cost + 1):
            if ai == len(atoms) and c > 2 * last + 120:
                break
            while ai < len(atoms) and atoms[ai][0] <= c:
                n = atoms[ai][1]
                ai += 1
                evals += 1
                s = self.value((n,), V, names)
                if s not in seen:
                    seen.add(s)
                    bank[c].append(((n,), s))
                    last = c
                    if hit((n,), (s,) * len(views), evals):
                        return evals, True
                if evals >= budget:
                    return evals, False
            for pc, n in un:
                f = UN[n]
                for e, x in bank.get(c - pc, ()) if c > pc else ():
                    if n == e[0] == "not":
                        continue
                    evals += 1
                    s = f(x)
                    if s not in seen:
                        seen.add(s)
                        bank[c].append(((n, e), s))
                        last = c
                        if hit((n, e), (s,) * len(views), evals):
                            return evals, True
                    if evals >= budget:
                        return evals, False
            for pc, n in bi:
                f, r, sym = BI[n], c - pc, n in SYM
                for a in range(1, r // 2 + 1 if sym else r):
                    A, Z = bank.get(a), bank.get(r - a)
                    if not A or not Z:
                        continue
                    for i, (e, x) in enumerate(A):
                        for j, (g, y) in enumerate(Z):
                            if sym and a == r - a and j <= i:
                                continue
                            evals += 1
                            s = f(x, y)
                            if s not in seen:
                                seen.add(s)
                                bank[c].append(((n, e, g), s))
                                last = c
                                if hit((n, e, g), (s,) * len(views), evals):
                                    return evals, True
                            if evals >= budget:
                                return evals, False
        return evals, False


class SetView:
    """Values of own rules under one fixed set of names. Never use a view with two different sets."""

    def __init__(self, dom):
        self.all, self.n, self.cache = dom.FULL, dom.n, {}
