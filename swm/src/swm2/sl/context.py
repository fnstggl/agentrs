"""Search with learned relations between operations: the cost of an operation depends on what it is an argument of.

`EdgeCounts` holds weighted counts of (parent, argument position, child) from verified programs; `costs` turns them into
probabilities that back off to the language's own operation weights (which may themselves be adapted by counts).
`search_edges` is swm2.sl.enum.search with per-edge costs. Entries are enumerated by the cost of the cheapest complete
program that could contain them, so with no evidence the order is that of the per-operation search.
"""
from __future__ import annotations

import bisect
import math
import time
from collections import defaultdict

import numpy as np

from ..ws import dsl
from ..ws.grid import EvalError, gkey, segment
from ..ws.program import LIT, PRED_SIG_MODES, SCALE, Entry, Found, _pred_sig, _sig
from .enum import ERR, Language, Result

ROOT = ("", 0)
INF = 10 ** 9


def pooled(n: str) -> str:
    return LIT if dsl.is_color_lit(n) else n


def edges(e, ctx=ROOT):
    """(parent, argument position), operation: the whole program hangs from ROOT; colour literals are pooled."""
    yield ctx, pooled(e[0])
    for i, c in enumerate(e[1:]):
        yield from edges(c, (e[0], i))


class Keyed(Entry):
    __slots__ = ("key",)

    def __init__(self, expr, vals, cost, lp, key):
        super().__init__(expr, vals, cost, lp)
        self.key = key


class EdgeCounts:
    def __init__(self):
        self.c: dict = defaultdict(lambda: defaultdict(float))

    def add(self, es, w: float = 1.0) -> None:
        for ctx, n in es:
            self.c[ctx][n] += w


def edge_costs(lang: Language, colors, ev: EdgeCounts | None, a: float = 1.0):
    """-> (productions [(name, args, ret)], cost(ctx) -> {name: integer cost}) in this language only."""
    prods = lang.productions(colors)
    nlit = max(1, sum(1 for n, _, _ in prods["C"] if dsl.is_color_lit(n))) if "C" in prods else 1

    def cost(ctx, t):
        seen = ev.c.get(ctx, {}) if ev is not None else {}
        tot = sum(v for n, v in seen.items() if n in own[t])
        out = {}
        for n, _, lp in prods[t]:
            k = seen.get(pooled(n), 0.0) / (nlit if dsl.is_color_lit(n) else 1)
            p = (k + a * math.exp(lp)) / (tot + a)
            out[n] = max(1, int(round(-math.log2(p) * SCALE)))
        return out
    own = {t: {pooled(n) for n, _, _ in lst} for t, lst in prods.items()}
    return prods, cost


def search_edges(demo_in, demo_out, test_in, lang: Language, budget: int, ev: EdgeCounts | None = None, a: float = 1.0, colors=None,
                 max_found: int = 200, max_level: int = 400, accept=None, aliases: bool = True) -> Result:
    """aliases: a result already in the bank may be reached by an equivalent program that is cheaper as a certain argument.
    It then takes the first one's place there. No combination of values is evaluated twice."""
    t0 = time.process_time()
    if colors is None:
        colors = set()
        for g in list(demo_in) + list(demo_out) + list(test_in):
            colors |= set(np.unique(g).tolist())
    prods, cost = edge_costs(lang, colors, ev, a)
    n = len(demo_in)
    tkey = b"".join(gkey(y) for y in demo_out)
    ctxs = [[segment(g, m) for m in PRED_SIG_MODES for g in (demo_in[i], demo_out[i])] for i in range(n)]
    ops = [(name, args, t) for t, lst in prods.items() for name, args, _ in lst]
    slot = {(name, i): cost((name, i), t) for name, args, _ in ops for i, t in enumerate(args)}   # cost of each child there
    root = cost(ROOT, "G")
    # cheapest inside cost I(op) (its arguments), then outside cost H(op): the rest of the cheapest program around it
    inside = {name: 0 if not args else INF for name, args, _ in ops}
    by_type = defaultdict(list)
    for name, _, t in ops:
        by_type[t].append(name)

    def cheapest(s, t):
        return min((slot[s][m] + inside[m] for m in by_type[t]), default=INF)
    for _ in range(24):
        ch = False
        for name, args, _ in ops:
            if args:
                v = min(INF, sum(cheapest((name, i), t) for i, t in enumerate(args)))
                if v < inside[name]:
                    inside[name], ch = v, True
        if not ch:
            break
    H = {name: root.get(name, INF) if t == "G" else INF for name, _, t in ops}
    best = {s: cheapest(s, t) for name, args, _ in ops for i, t in enumerate(args) for s in [(name, i)]}
    for _ in range(24):
        ch = False
        for name, args, _ in ops:
            if H[name] >= INF or not args:
                continue
            tot = sum(best[(name, i)] for i in range(len(args)))
            if tot >= INF:
                continue
            for i, t in enumerate(args):
                out = H[name] + tot - best[(name, i)] - 1
                for m, c in slot[(name, i)].items():
                    if out + c < H[m]:
                        H[m], ch = out + c, True
        if not ch:
            break
    order = sorted((o for o in ops if H[o[0]] < INF), key=lambda o: (H[o[0]], o[0]))
    fns = {name: None if name == "x" else lang.prims[name].fn for name, _, _ in ops}
    logp = {s: {m: -c * math.log(2) / SCALE for m, c in d.items()} for s, d in slot.items()}
    users = defaultdict(list)
    for name, args, _ in order:
        for i, t in enumerate(args):
            users[t].append((name, i))
    bank = {s: defaultdict(list) for s in slot}           # argument slot -> cost there -> lists of entries
    costs = {s: [] for s in slot}
    seen = defaultdict(dict)                              # type -> result -> (inside cost, operation) of its first program
    over = {s: {} for s in slot}                          # argument slot -> result -> cost of a cheaper equivalent there
    gain: dict = {}
    found: list[Found] = []
    fkeys: dict = {}
    evals, first, accepted, level, stop, sizes = 0, None, None, 0, False, defaultdict(int)

    def signature(t, vals):
        try:
            if t == "P":
                return _pred_sig(vals, ctxs)
            if t in lang.sigs:
                return lang.sigs[t](vals, ctxs)
        except Exception:
            return None
        return _sig(t, vals)

    def alias(t, name, key, r, expr, vals, lp):
        """Offer an equivalent program to every argument slot where it is cheaper than what is there."""
        r0, name0 = seen[t][key]
        if (name, name0) not in gain:
            gain[(name, name0)] = max((slot[s][name0] - slot[s][name] for s in users[t]), default=-INF)
        if r - r0 >= gain[(name, name0)]:
            return
        e = Keyed(expr, vals, r, lp, key)
        for s in users[t]:
            c = r + slot[s][name]
            if c < min(over[s].get(key, INF), r0 + slot[s][name0]):
                over[s][key] = c
                if c not in bank[s]:
                    bisect.insort(costs[s], c)
                bank[s][c].append([e])

    def combos(ss, r):
        s = ss[0]
        o = over[s]
        if len(ss) == 1:
            for lst in bank[s].get(r, ()):
                for e in lst:
                    if not o or o.get(e.key, r) >= r:
                        yield (e,)
            return
        rest = sum(costs[q][0] if costs[q] else INF for q in ss[1:])
        for c in list(costs[s]):
            if c + rest > r:
                break
            for lst in bank[s][c]:
                for e in lst:
                    if not o or o.get(e.key, c) >= c:
                        for tail in combos(ss[1:], r - c):
                            yield (e,) + tail

    def consistent(expr, lp):
        nonlocal first, accepted
        if len(found) >= max_found:
            return False
        preds = [lang.run(expr, x) for x in test_in]
        pk = b"".join(gkey(p) if p is not None else b"-" for p in preds)
        if pk in fkeys:
            found[fkeys[pk]].dup += 1
            return False
        fkeys[pk] = len(found)
        found.append(Found(expr, lp, evals, preds))
        first = evals if first is None else first
        if accept is not None and accept(expr, preds):
            accepted = len(found) - 1
            return True
        return False

    for level in range(1, max_level + 1):
        new = defaultdict(list)
        for name, args, t in order:
            r = level - H[name]                            # inside cost to be spent on the arguments
            if r < 0:
                break
            if not args:
                if r:
                    continue
                it = [None]
            else:
                ss = [(name, i) for i in range(len(args))]
                if any(not costs[s] for s in ss):
                    continue
                it, ch, fn = combos(ss, r), lang.charge.get(name, 1), fns[name]
            for kids in it:
                if kids is None:
                    vals, expr, lp = tuple(demo_in) if name == "x" else (fns[name](),) * n, (name,), 0.0
                else:
                    if t != "A":
                        evals += ch
                    try:
                        vals = tuple(fn(*[k.vals[i] for k in kids]) for i in range(n))
                        if t == "G":
                            for v in vals:
                                if v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30):
                                    raise EvalError("size")
                    except (EvalError,) + ERR:
                        if evals >= budget:
                            stop = True
                            break
                        continue
                    expr = (name,) + tuple(k.expr for k in kids)
                    lp = sum(k.lp + logp[s][k.expr[0]] for k, s in zip(kids, ss))
                key = None
                if t != "A":
                    key = signature(t, vals)
                    if key is None and t == "P":
                        continue
                    if t == "G" and key == tkey:
                        if consistent(expr, lp - root[name] * math.log(2) / SCALE) or evals >= budget:
                            stop = True
                            break
                        continue
                    if key is not None:
                        if key in seen[t]:
                            if aliases:
                                alias(t, name, key, r, expr, vals, lp)
                            if t != "P" and evals >= budget:
                                stop = True
                                break
                            continue
                        seen[t][key] = (r, name)
                new[(t, name)].append(Keyed(expr, vals, r, lp, key))
                if evals >= budget:
                    stop = True
                    break
            if stop:
                break
        for (t, name), lst in new.items():
            sizes[t] += len(lst)
            for s in users[t]:
                c = lst[0].cost + slot[s][name]
                if c not in bank[s]:
                    bisect.insort(costs[s], c)
                bank[s][c].append(lst)
        if stop:
            break
    return Result(found, evals, time.process_time() - t0, level, first, dict(sizes), accepted)
