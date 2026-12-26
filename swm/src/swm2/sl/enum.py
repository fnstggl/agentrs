"""Typed bottom-up search for the structure learner: the swm2.ws enumerator generalised, L1's copy left untouched.

Additions (all neutral when unused; tests check exact agreement with swm2.ws.program.enumerate_programs):
  * a Language may add primitives and value types to the base DSL without touching the global primitive table;
  * learned macros are productions whose execution is CHARGED for every operation in their body;
  * `accept(expr, preds)` may stop the search at the first program that passes a permitted check;
  * `seeds`: grid values already computed elsewhere can enter the bank at a given cost.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..ws import dsl
from ..ws.dsl import PRIMS, Prim
from ..ws.grid import EvalError, gkey, segment
from ..ws.program import (LIT, PRED_SIG_MODES, SCALE, Entry, Found, SearchResult, _pred_sig, _sig, context_heuristic,
                          names)

ERR = (IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError, OverflowError)


class Language:
    """Primitives (base DSL + extensions + macros), per-type signatures and production weights."""

    def __init__(self, extra: dict | None = None, sigs: dict | None = None, logw: dict | None = None):
        self.prims: dict[str, Prim] = dict(PRIMS)
        self.extra = dict(extra or {})
        self.prims.update(self.extra)
        self.sigs = dict(sigs or {})
        self.logw = dict(logw) if logw is not None else dict(dsl.INNATE_LOGW)
        self.bodies: dict[str, tuple] = {}
        self.charge: dict[str, int] = {}

    def types(self) -> list:
        ts = list(dsl.TYPES)
        for p in self.prims.values():
            for t in (p.ret,) + tuple(p.args):
                if t not in ts:
                    ts.append(t)
        return ts

    def add_macro(self, name: str, args: tuple, ret: str, body: tuple, logw: float) -> None:
        """body: expression over self.prims with parameters ("$i",)."""
        def ev(e, ps):
            n = e[0]
            if n[0] == "$":
                return ps[int(n[1:])]
            return self.prims[n].fn(*[ev(c, ps) for c in e[1:]])
        self.prims[name] = Prim(name, tuple(args), ret, lambda *ps, _b=body: ev(_b, ps), "macro", "")
        self.bodies[name] = body
        self.logw[name] = logw
        n = 0
        for m in names(body):
            if m[0] != "$" and self.prims[m].args and self.prims[m].ret != "A":
                n += self.charge.get(m, 1)
        self.charge[name] = max(1, n)

    def expand(self, e):
        """Rewrite macro calls into the underlying language."""
        kids = tuple(self.expand(c) for c in e[1:])
        if e[0] not in self.bodies:
            return (e[0],) + kids

        def sub(b):
            if b[0][0] == "$":
                return kids[int(b[0][1:])]
            return (b[0],) + tuple(sub(c) for c in b[1:])
        return self.expand(sub(self.bodies[e[0]]))

    def adapt(self, ev: dict, a: float = 2.0) -> None:
        """Operation-count learning (the L1 / Phase 7 kind of evidence) in ANY language: per return type, a Dirichlet
        posterior around the current weights with fractional counts `ev` (colour literals pooled as LIT)."""
        by = defaultdict(list)
        by["G"].append("x")
        for n, p in self.prims.items():
            k = LIT if dsl.is_color_lit(n) else n
            if k not in by[p.ret]:
                by[p.ret].append(k)
        for ns in by.values():
            w = [math.exp(self.logw.get(n, 0.0)) for n in ns]
            z, N = sum(w), sum(ev.get(n, 0.0) for n in ns)
            for n, v in zip(ns, w):
                self.logw[n] = math.log((ev.get(n, 0.0) + a * v / z) / (N + a))

    def productions(self, colors) -> dict:
        cols = {int(c) for c in colors}
        by = defaultdict(list)
        by["G"].append(("x", ()))
        for n, p in self.prims.items():
            if dsl.is_color_lit(n) and int(n[1]) not in cols:
                continue
            by[p.ret].append((n, p.args))
        out = {}
        for t, lst in by.items():
            nlit = sum(1 for n, _ in lst if dsl.is_color_lit(n))
            ws = [self.logw.get(LIT, 0.0) - math.log(nlit) if dsl.is_color_lit(n) else self.logw.get(n, 0.0)
                  for n, _ in lst]
            m = max(ws)
            z = m + math.log(sum(math.exp(v - m) for v in ws))
            out[t] = [(n, a, w - z) for (n, a), w in zip(lst, ws)]
        return out

    def run(self, e, x):
        def ev(e):
            return x if e[0] == "x" else self.prims[e[0]].fn(*[ev(c) for c in e[1:]])
        try:
            v = ev(e)
        except (EvalError,) + ERR:
            return None
        if not isinstance(v, np.ndarray) or v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30):
            return None
        return v


@dataclass
class Result(SearchResult):
    accepted: int | None = None          # index in `found` of the program that stopped the search
    stats: dict = field(default_factory=dict)


def search(demo_in, demo_out, test_in, lang: Language, budget: int, colors=None, max_found: int = 200,
           max_level: int = 400, observe=None, accept=None, seeds=()) -> Result:
    """Cost-ordered enumeration until `budget` evaluations are spent or `accept` returns True for a consistent
    program. seeds: [(expr, vals, cost)] grid values that enter the bank at the given own cost, already paid for."""
    t0 = time.process_time()
    if colors is None:
        colors = set()
        for g in list(demo_in) + list(demo_out) + list(test_in):
            colors |= set(np.unique(g).tolist())
    types = lang.types()
    prods = lang.productions(colors)
    n = len(demo_in)
    tkey = b"".join(gkey(y) for y in demo_out)
    ctxs = [[segment(g, m) for m in PRED_SIG_MODES for g in (demo_in[i], demo_out[i])] for i in range(n)]
    plist = []
    for t, lst in prods.items():
        for name, args, lp in lst:
            c = max(1, int(round(-lp / math.log(2) * SCALE)))
            plist.append((t, name, args, c, lp, None if name == "x" else lang.prims[name].fn))
    plist.sort(key=lambda p: (p[3], p[1]))
    h = _heuristic(plist, types)
    bank = {t: defaultdict(list) for t in types}
    costs = {t: [] for t in types}
    seen = {t: set() for t in types}
    seed_at = defaultdict(list)
    for e, vals, c in seeds:
        seed_at[max(1, c)].append((e, vals))
    found: list[Found] = []
    fkeys: dict = {}
    evals = 0
    first = None
    accepted = None

    def signature(t, vals):
        if t == "P":
            try:
                return _pred_sig(vals, ctxs)
            except Exception:
                return None
        if t in lang.sigs:
            try:
                return lang.sigs[t](vals, ctxs)
            except Exception:
                return None
        return _sig(t, vals)

    def combos(ats, r):
        if len(ats) == 1:
            for e in bank[ats[0]].get(r, ()):
                yield (e,)
            return
        rest = sum(costs[t][0] if costs[t] else 10 ** 9 for t in ats[1:])
        for c in costs[ats[0]]:
            if c + rest > r:
                break
            for e in bank[ats[0]][c]:
                for tail in combos(ats[1:], r - c):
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
        if first is None:
            first = evals
        if accept is not None and accept(expr, preds):
            accepted = len(found) - 1
            return True
        return False

    level, stop = 0, False
    for level in range(1, max_level + 1):
        new = defaultdict(list)
        for e, vals in seed_at.get(level - h["G"], ()):
            k = _sig("G", vals)
            if k != tkey and k not in seen["G"]:
                seen["G"].add(k)
                new["G"].append(Entry(e, vals, level - h["G"], -(level - h["G"]) * math.log(2) / SCALE))
        for t, name, args, pc, plp, fn in plist:
            own = level - h[t]
            r = own - pc
            if r < 0:
                continue
            if not args:
                if r != 0:
                    continue
                vals = tuple(demo_in) if name == "x" else (fn(),) * n
                it = [None]
            else:
                if any(not costs[a] for a in args):
                    continue
                it = combos(args, r)
                ch = lang.charge.get(name, 1)
            for kids in it:
                if kids is None:
                    expr, lp = (name,), plp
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
                    lp = plp + sum(k.lp for k in kids)
                if t != "A":
                    key = signature(t, vals)
                    if key is None and t in ("P",):
                        continue
                    if t == "G" and key == tkey:
                        if consistent(expr, lp) or evals >= budget:
                            stop = True
                            break
                        continue
                    if key is not None:
                        if key in seen[t]:
                            if t != "P" and evals >= budget:
                                stop = True
                                break
                            continue
                        seen[t].add(key)
                    if observe is not None and t == "G":
                        observe(expr, vals, lp, evals)
                new[t].append(Entry(expr, vals, own, lp))
                if evals >= budget:
                    stop = True
                    break
            if stop:
                break
        for t, lst in new.items():
            if lst:
                bank[t][level - h[t]] = lst
                costs[t].append(level - h[t])
        if stop:
            break
    return Result(found, evals, time.process_time() - t0, level, first,
                  {t: sum(len(v) for v in bank[t].values()) for t in types}, accepted)


def _heuristic(plist, types) -> dict:
    """context_heuristic of swm2.ws.program for an arbitrary set of types."""
    if set(types) == set(dsl.TYPES):
        return context_heuristic(plist)
    INF = 10 ** 9
    minc = {t: INF for t in types}
    for _ in range(24):
        for t, _n, args, pc, _l, _f in plist:
            minc[t] = min(minc[t], pc + sum(minc[a] for a in args))
    h = {t: INF for t in types}
    h["G"] = 0
    for _ in range(24):
        for t, _n, args, pc, _l, _f in plist:
            if h[t] >= INF:
                continue
            tot = sum(minc[a] for a in args)
            for a in args:
                h[a] = min(h[a], pc - 1 + h[t] + tot - minc[a])
    return {t: (v if v < INF else 10 ** 6) for t, v in h.items()}
