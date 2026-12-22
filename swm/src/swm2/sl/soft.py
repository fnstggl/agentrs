"""Graded generalisation: every stored program is the centre of a distribution over its variations.

A leaf (constant, segmentation, sort key, predicate, action) keeps its value with probability 1 - r and otherwise takes a
value from q. All variations of all stored programs are tried in ONE best-first queue by
    log weight(program | task) + sum over leaves log P(value).
`Spread` holds r and q. With no observations it is a fixed rule; `observe` learns r (per leaf type, sharpened per parent
operation) and q from how solutions with the same shape differed before, i.e. it learns how a new example generalises.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

import numpy as np

from . import generalise as G
from . import templates as T

TYPES = ("C", "D", "I", "S", "K", "P", "A")


class Spread:
    def __init__(self, r0: float = 0.3, strength: float = 4.0, learn_r: bool = True, learn_q: bool = True):
        self.r0, self.strength, self.learn_r, self.learn_q = r0, strength, learn_r, learn_q
        self.chg = defaultdict(lambda: [0.0, 0.0])              # type or (type, parent, pos) -> [changed, seen]
        self.under, self.of_type = defaultdict(Counter), defaultdict(Counter)
        self.shapes = defaultdict(list)
        self.n = 0

    def observe(self, e) -> None:
        """One verified program: compare it with earlier programs of the same shape, then remember its values."""
        ls = G.leaves(e)
        mates = self.shapes[G.skeleton(e)]
        for m in mates:
            for (v, t, p, i), u in zip(ls, m):
                for k in (t, (t, p, i)):
                    self.chg[k][0] += (u != v) / len(mates)
                    self.chg[k][1] += 1 / len(mates)
        mates.append([z[0] for z in ls])
        for v, t, p, i in ls:
            self.under[(p, i)][v] += 1
            self.of_type[t][v] += 1
        self.n += 1

    def rate(self, t: str, parent=None, pos=0) -> float:
        if not self.learn_r:
            return self.r0
        c, n = self.chg[t] if t in self.chg else (0.0, 0.0)
        a = (c + self.strength * self.r0) / (n + self.strength)
        k = (t, parent, pos)
        c, n = self.chg[k] if k in self.chg else (0.0, 0.0)
        return min(0.95, max(0.01, (c + self.strength * a) / (n + self.strength)))

    def values(self, t: str, parent, pos, cand: list, roles: dict | None) -> list:
        """q over candidate values. Colours are weighted by their role in the current demonstrations (fixed rule)."""
        w = []
        for v in cand:
            if t == "C" and v[1:].isdigit():
                r = (roles or {}).get(v, ())
                x = 6.0 * ("added" in r) + 2.0 * ("grows" in r) + 1.0 * ("shrinks" in r)
            else:
                x = 4.0 * self.under[(parent, pos)][v] + self.of_type[t][v] if self.learn_q else 0.0
            w.append(x + 1.0)
        z = sum(w)
        return [x / z for x in w]


class Memory:
    """Verified programs with the features of the tasks they solved (repeats add support, not copies)."""

    def __init__(self):
        self.items: dict = {}                                    # expr -> [features of supporting tasks]

    def add(self, e, f) -> None:
        self.items.setdefault(e, []).append(np.asarray(f))

    def weights(self, f, scale, tau: float = 0.25, floor: float = 0.02) -> list:
        out = []
        for e, F in self.items.items():
            d = (((np.array(F) - f) * scale) ** 2).mean(1)
            out.append((e, float(np.exp(-d / tau).sum()) + floor * len(F)))
        z = sum(w for _, w in out) or 1.0
        return [(e, w / z) for e, w in out]


def proposals(mem: Memory, spread: Spread, f, scale, dom: dict, roles: dict | None, max_n: int = 100000):
    """(log probability, program) in decreasing probability, without duplicates. `dom`: colours, directions, integers."""
    heap, prog = [], []
    for e, w in mem.weights(np.asarray(f), scale):
        tree, bind = G.open_types(e, G.KEEP_TYPES + G.OPENABLE)
        ss = T.slots(tree)
        par = G.slot_parents(tree)
        vals, cost = [], []
        for s in ss:
            t = s[1]
            cand = list(dom[t]) if t in G.KEEP_TYPES else list(G.NULLARY[t])
            own = bind[s]
            if t == "C" and own not in cand:                    # a colour that does not exist here must change
                own = None
            elif own not in cand:
                cand.append(own)
            p, i = par.get(s, (None, 0))
            r = spread.rate(t, p, i) if own is not None else 1.0
            q = spread.values(t, p, i, cand, roles)
            pr = [r * a + ((1 - r) if v == own else 0.0) for v, a in zip(cand, q)]
            o = sorted(range(len(cand)), key=lambda k: (-pr[k], k))
            o = [k for k in o if pr[k] > 0]
            vals.append([cand[k] for k in o])
            cost.append([-math.log(pr[k]) for k in o])
        if any(not v for v in vals):
            continue
        prog.append((tree, ss, vals, cost))
        c0 = -math.log(w) + sum(c[0] for c in cost)
        heapq.heappush(heap, (c0, len(prog) - 1, (0,) * len(ss), 0))
    seen, n = set(), 0
    while heap and n < max_n:
        c, k, ix, last = heapq.heappop(heap)
        tree, ss, vals, cost = prog[k]
        for i in range(last, len(ss)):                           # each index tuple is generated exactly once
            if ix[i] + 1 < len(vals[i]):
                heapq.heappush(heap, (c - cost[i][ix[i]] + cost[i][ix[i] + 1], k, ix[:i] + (ix[i] + 1,) + ix[i + 1:], i))
        e = T.fill(tree, {s: vals[i][ix[i]] for i, s in enumerate(ss)})
        if e not in seen:
            seen.add(e)
            n += 1
            yield -c, e
