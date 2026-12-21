"""Programs, the typed PCFG, the evaluator and the bottom-up cost-ordered enumerator.

Expressions are nested tuples ``(name, child, ...)``; leaves are 1-tuples: ``("x",)`` (the input grid), nullary
primitives (constants, nullary predicates/actions) and, inside library bodies only, parameters ``("$0",)``.
Text form is an s-expression: ``(apply x s_cc8 (p_size_lt i2) a_delete)``.

Search is bottom-up enumeration in increasing integer cost (cost = round(-log2 P * SCALE) per production, the
Probe/TF-Coder scheme): every expression is built from strictly cheaper sub-expressions already in the bank, so
expressions come out in (discretised) order of decreasing prior probability. Values are computed once per
sub-expression on the demo inputs and reused; sub-expressions whose demo values were already produced by a cheaper
expression are dropped (observational equivalence). Predicates are deduplicated by their truth values on the
objects of the demo inputs and outputs. Demo-consistent programs are NOT merged with each other: each is run on the
test inputs and kept if its test predictions differ from every cheaper consistent program's.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import dsl
from .dsl import PRIMS, Prim
from .grid import EvalError, check, gkey, segment

SCALE = 2.0
LIT = "LIT"                 # weight key shared by all colour literals of a task
PRED_SIG_MODES = ("cc4", "cc8", "mc8", "col")

# ----------------------------------------------------------------------------------------------- text form


def to_str(e) -> str:
    if len(e) == 1:
        return e[0]
    return "(" + " ".join([e[0]] + [to_str(c) for c in e[1:]]) + ")"


def parse(s: str):
    toks = s.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def rd():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t == "(":
            name = toks[pos]
            pos += 1
            ch = []
            while toks[pos] != ")":
                ch.append(rd())
            pos += 1
            return (name, *ch)
        return (t,)
    e = rd()
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return e


def size(e) -> int:
    return 1 + sum(size(c) for c in e[1:])


def depth(e) -> int:
    return 1 + max((depth(c) for c in e[1:]), default=0)


def names(e, acc=None) -> list:
    acc = [] if acc is None else acc
    acc.append(e[0])
    for c in e[1:]:
        names(c, acc)
    return acc


def subtrees(e):
    yield e
    for c in e[1:]:
        yield from subtrees(c)


# ----------------------------------------------------------------------------------------------- evaluation


class Registry:
    """Name -> Prim for the base DSL plus learned abstractions (each abstraction evaluates its body)."""

    def __init__(self, inventions: dict | None = None):
        self.prims: dict[str, Prim] = dict(PRIMS)
        self.bodies: dict[str, tuple] = {}
        for name, (args, ret, body) in (inventions or {}).items():
            self.add(name, args, ret, body)

    def add(self, name: str, args: tuple, ret: str, body: tuple) -> None:
        reg = self

        def fn(*vals, _b=body):
            return eval_body(_b, vals, reg)
        self.prims[name] = Prim(name, tuple(args), ret, fn, "invented", to_str(body))
        self.bodies[name] = body

    def ret(self, name: str) -> str:
        if name == "x":
            return "G"
        return self.prims[name].ret


def eval_body(e, params, reg: Registry):
    """Evaluate an expression for ONE input; parameters $i are bound to params[i]; ('x',) must not occur."""
    n = e[0]
    if n[0] == "$":
        return params[int(n[1:])]
    p = reg.prims[n]
    return p.fn(*[eval_body(c, params, reg) for c in e[1:]])


def run(e, x: np.ndarray, reg: Registry):
    """Evaluate a closed program on input grid x; returns the value or raises EvalError."""
    def ev(e):
        n = e[0]
        if n == "x":
            return x
        p = reg.prims[n]
        return p.fn(*[ev(c) for c in e[1:]])
    try:
        v = ev(e)
    except EvalError:
        raise
    except (IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError, OverflowError) as ex:
        raise EvalError(repr(ex))
    if isinstance(v, np.ndarray):
        check(v)
    return v


def run_safe(e, x, reg):
    try:
        v = run(e, x, reg)
        return v if isinstance(v, np.ndarray) else None
    except EvalError:
        return None


# ----------------------------------------------------------------------------------------------- grammar


@dataclass
class Grammar:
    """Typed PCFG: P(production | return type) = softmax of log-weights over the productions available for a task.
    All colour literals share the weight LIT, split uniformly over the task's colours."""
    reg: Registry
    logw: dict = field(default_factory=dict)

    def w(self, name: str) -> float:
        if dsl.is_color_lit(name):
            return self.logw.get(LIT, 0.0)
        return self.logw.get(name, 0.0)

    def productions(self, colors) -> dict:
        """{type: [(name, argtypes, logprob)]} for a task with the given colour palette."""
        cols = sorted(set(int(c) for c in colors))
        by: dict = defaultdict(list)
        by["G"].append(("x", ()))
        for n, p in self.reg.prims.items():
            if dsl.is_color_lit(n) and int(n[1]) not in cols:
                continue
            by[p.ret].append((n, p.args))
        out = {}
        for t, lst in by.items():
            nlit = sum(1 for n, _ in lst if dsl.is_color_lit(n))
            ws = []
            for n, a in lst:
                w = self.w(n)
                if dsl.is_color_lit(n):
                    w -= math.log(nlit)
                ws.append(w)
            m = max(ws)
            z = m + math.log(sum(math.exp(v - m) for v in ws))
            out[t] = [(n, a, w - z) for (n, a), w in zip(lst, ws)]
        return out

    def logprior(self, e, colors) -> float:
        prods = self.productions(colors)
        lp = {n: l for t in prods for n, _, l in prods[t]}
        return sum(lp.get(n, -50.0) for n in names(e))


def program_logprior(e, prods_lp: dict) -> float:
    return sum(prods_lp.get(n, -50.0) for n in names(e))


# ----------------------------------------------------------------------------------------------- enumeration


class Entry:
    __slots__ = ("expr", "vals", "cost", "lp")

    def __init__(self, expr, vals, cost, lp):
        self.expr, self.vals, self.cost, self.lp = expr, vals, cost, lp


@dataclass
class Found:
    expr: tuple
    lp: float               # log prior (nats) under the search grammar
    evals: int              # evaluations spent when it was found
    preds: list             # test predictions (np arrays or None)
    dup: int = 0            # later consistent programs with identical test predictions

    @property
    def text(self) -> str:
        return to_str(self.expr)


@dataclass
class SearchResult:
    found: list
    evals: int
    cpu: float
    levels: int
    first_evals: int | None
    bank_sizes: dict


def _sig(t, vals):
    if t == "G":
        return b"".join(gkey(v) for v in vals)
    if t in ("C", "I", "S", "D"):
        return tuple(vals)
    if t == "O":
        return tuple((o.r0, o.c0, o.size, o.rows.tobytes(), o.cols.tobytes()) for o in vals)
    return None


def _pred_sig(vals, ctxs):
    bits = []
    for i, ctx_list in enumerate(ctxs):
        P = vals[i]
        for ctx in ctx_list:
            bits.append(bytes(1 if P(o, ctx) else 0 for o in ctx.objs))
    return b"|".join(bits)


def context_heuristic(plist) -> dict:
    """h[T] = a lower bound (minus one per production step, so that children are always scheduled strictly before
    their parents) on the extra cost of embedding a type-T expression into a complete Grid program. Expressions of
    type T and own cost c are generated at global level c + h[T]: a sub-expression is only built once a complete
    program containing it could be within the current cost bound (demand-driven bottom-up search)."""
    INF = 10 ** 9
    minc = {t: INF for t in dsl.TYPES}
    for _ in range(20):
        for t, name, args, pc, lp, fn in plist:
            v = pc + sum(minc[a] for a in args)
            if v < minc[t]:
                minc[t] = v
    h = {t: INF for t in dsl.TYPES}
    h["G"] = 0
    for _ in range(20):
        for t, name, args, pc, lp, fn in plist:
            if h[t] >= INF:
                continue
            tot = sum(minc[a] for a in args)
            for j, a in enumerate(args):
                v = pc - 1 + h[t] + tot - minc[a]
                if v < h[a]:
                    h[a] = v
    return {t: (v if v < INF else 10 ** 6) for t, v in h.items()}


def enumerate_programs(demo_in, demo_out, test_in, grammar: Grammar, budget: int, colors=None,
                       patience: int | None = None, max_found: int = 200, max_level: int = 400,
                       time_limit: float | None = None, observe=None) -> SearchResult:
    """Bottom-up enumeration in increasing cost until `budget` evaluations are spent.

    An evaluation = computing one candidate sub-expression's values on all demo inputs (or a predicate's truth
    values for its deduplication signature). Returns every demo-consistent program found (distinct test
    predictions), in the order found, with its log prior.

    observe: optional callback(expr, vals, lp, evals) called for every NEW (deduplicated, not demo-consistent)
    Grid-typed candidate as it enters the bank. Analysis / next-generation learners only; None changes nothing."""
    t0 = time.process_time()
    reg = grammar.reg
    if colors is None:
        colors = set()
        for g in list(demo_in) + list(demo_out) + list(test_in):
            colors |= set(np.unique(g).tolist())
    prods = grammar.productions(colors)
    n = len(demo_in)
    tkey = b"".join(gkey(y) for y in demo_out)
    ctxs = [[segment(g, m) for m in PRED_SIG_MODES for g in (demo_in[i], demo_out[i])] for i in range(n)]

    plist = []  # (type, name, argtypes, cost, lp, fn)
    for t, lst in prods.items():
        for name, args, lp in lst:
            c = max(1, int(round(-lp / math.log(2) * SCALE)))
            fn = None if name == "x" else reg.prims[name].fn
            plist.append((t, name, args, c, lp, fn))
    plist.sort(key=lambda p: (p[3], p[1]))
    h = context_heuristic(plist)

    bank: dict = {t: defaultdict(list) for t in dsl.TYPES}
    costs: dict = {t: [] for t in dsl.TYPES}
    seen: dict = {t: set() for t in dsl.TYPES}
    found: list[Found] = []
    found_keys: dict = {}
    evals = 0
    first = None
    stop = False

    def combos(argtypes, r):
        t0_ = argtypes[0]
        if len(argtypes) == 1:
            yield from ((e,) for e in bank[t0_].get(r, ()))
            return
        rest_min = sum(costs[t][0] if costs[t] else 10 ** 9 for t in argtypes[1:])
        for c in costs[t0_]:
            if c + rest_min > r:
                break
            for e in bank[t0_][c]:
                for tail in combos(argtypes[1:], r - c):
                    yield (e,) + tail

    level = 0
    for level in range(1, max_level + 1):
        new: dict = defaultdict(list)
        for t, name, args, pc, plp, fn in plist:
            own = level - h[t]          # own cost of the expressions of type t scheduled at this global level
            r = own - pc
            if r < 0:
                continue
            if not args:
                if r != 0:
                    continue
                if name == "x":
                    vals = tuple(demo_in)
                else:
                    v = fn()
                    vals = (v,) * n
                cand = [((name,), vals, plp)]
                kids_iter = None
            else:
                if any(not costs[a] for a in args):
                    continue
                kids_iter = combos(args, r)
                cand = None
            it = cand if kids_iter is None else kids_iter
            for item in it:
                if kids_iter is None:
                    expr, vals, lp = item
                else:
                    kids = item
                    if t != "A":
                        evals += 1
                    try:
                        vals = tuple(fn(*[k.vals[i] for k in kids]) for i in range(n))
                        if t == "G":
                            for v in vals:
                                if v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30):
                                    raise EvalError("size")
                    except EvalError:
                        vals = None
                    except (IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError,
                            OverflowError):
                        vals = None
                    if vals is None:
                        if evals >= budget:
                            stop = True
                            break
                        continue
                    expr = (name,) + tuple(k.expr for k in kids)
                    lp = plp + sum(k.lp for k in kids)
                if t == "P":
                    try:
                        key = _pred_sig(vals, ctxs)
                    except Exception:
                        key = None
                    if key is None:
                        continue
                    if key in seen[t]:
                        continue
                    seen[t].add(key)
                elif t != "A":
                    key = _sig(t, vals)
                    if t == "G" and key == tkey:
                        if len(found) < max_found:
                            preds = []
                            for x in test_in:
                                preds.append(run_safe(expr, x, reg))
                            pk = b"".join(gkey(p) if p is not None else b"-" for p in preds)
                            if pk in found_keys:
                                found[found_keys[pk]].dup += 1
                            else:
                                found_keys[pk] = len(found)
                                found.append(Found(expr, lp, evals, preds))
                                if first is None:
                                    first = evals
                        if evals >= budget:
                            stop = True
                            break
                        continue
                    if key in seen[t]:
                        if evals >= budget:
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
                if patience is not None and first is not None and evals - first >= patience:
                    stop = True
                    break
            if stop:
                break
            if time_limit is not None and time.process_time() - t0 > time_limit:
                stop = True
                break
        for t, lst in new.items():
            if lst:
                c = level - h[t]
                bank[t][c] = lst
                costs[t].append(c)
        if stop:
            break
    return SearchResult(found, evals, time.process_time() - t0, level, first,
                        {t: sum(len(v) for v in bank[t].values()) for t in dsl.TYPES})
