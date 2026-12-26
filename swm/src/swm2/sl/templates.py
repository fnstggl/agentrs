"""Ordered, slot-bound program structure: templates, fragments and their charged execution.

A template is an expression of the base DSL in which constants are typed slots ("?C0", "?D0", "?I0", "?S0") and
fragments may contain one grid hole ("?G"). Unlike operation counts, a template keeps the order of operations, which
argument each value fills, and which constants are shared (one slot used twice must take one value).

Execution is charged in the enumerator's unit: one evaluation = computing one new sub-expression on all demo inputs
(nullary leaves and action closures are free, exactly as in swm2.ws.program.enumerate_programs). Sub-expressions are
memoised per task, so shared parts of different instantiations are paid for once.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from ..ws import dsl
from ..ws.dsl import PRIMS
from ..ws.grid import EvalError
from ..ws.program import subtrees, to_str

HOLE = ("?G",)
DIRS4 = ("d_up", "d_down", "d_left", "d_right")
DIRS8 = DIRS4 + ("d_ul", "d_ur", "d_dl", "d_dr")
INTS = ("i1", "i2", "i3")
SEGS = tuple(n for n, p in PRIMS.items() if p.ret == "S")


def slot_type(name: str) -> str | None:
    """Type of a constant leaf that may become a slot, else None."""
    if dsl.is_color_lit(name):
        return "C"
    if name in DIRS8:
        return "D"
    if name in INTS:
        return "I"
    return None


def ret(name: str) -> str:
    if name == "x" or name == "?G":
        return "G"
    if name[0] == "?":
        return name[1]
    return PRIMS[name].ret


def abstract(e, kinds=("C", "D", "I"), share: bool = True):
    """(template, binding). share=True: equal constants of a type become ONE slot (the minimal hypothesis)."""
    bind: dict = {}
    seen: dict = {}

    def go(e):
        n = e[0]
        if len(e) == 1:
            t = slot_type(n)
            if t in kinds:
                key = (t, n) if share else (t, len(bind))
                if key not in seen:
                    s = f"?{t}{sum(1 for k in bind if k[1] == t)}"
                    seen[key] = s
                    bind[s] = n
                return (seen[key],)
            return e
        return (n,) + tuple(go(c) for c in e[1:])
    return go(e), bind


def slots(tpl) -> list:
    out = []
    for s in subtrees(tpl):
        if s[0][0] == "?" and s[0] != "?G" and s[0] not in out:
            out.append(s[0])
    return out


def fill(tpl, bind: dict, hole=None):
    n = tpl[0]
    if n == "?G":
        return hole if hole is not None else tpl
    if n[0] == "?":
        v = bind[n]
        return v if isinstance(v, tuple) else (v,)
    if len(tpl) == 1:
        return tpl
    return (n,) + tuple(fill(c, bind, hole) for c in tpl[1:])


def canonical(tpl):
    """(tree, renaming): slots renumbered per type in order of first occurrence."""
    ren: dict = {}

    def go(e):
        n = e[0]
        if n[0] == "?" and n != "?G":
            if n not in ren:
                ren[n] = f"?{n[1]}{sum(1 for k in ren if k[1] == n[1])}"
            return (ren[n],)
        return (n,) + tuple(go(c) for c in e[1:])
    return go(tpl), ren


def lgg(a, b, types: dict):
    """Least general generalisation of two templates: identical structure stays concrete, constant slots pair up,
    and one differing sub-expression per place becomes a typed hole. Returns (tree, holes) with holes: slot ->
    (left value, right value), or None when the two do not share their root or would need a grid-typed hole.
    `types`: production name -> return type."""
    holes: dict = {}
    keys: dict = {}

    def ty(e):
        n = e[0]
        return n[1] if n[0] == "?" else ("G" if n == "x" else types[n])

    def go(a, b):
        if a == b and a[0][0] != "?":
            if len(a) == 1:
                return a
        if a[0][0] != "?" and a[0] == b[0] and len(a) == len(b):
            kids = tuple(go(x, y) for x, y in zip(a[1:], b[1:]))
            return None if any(k is None for k in kids) else (a[0],) + kids
        t = ty(a)
        if t != ty(b) or t == "G":
            return None
        if (a, b) not in keys:
            s = f"?{t}{sum(1 for v in keys.values() if v[1] == t)}"
            keys[(a, b)] = s
            holes[s] = (a, b)
        return (keys[(a, b)],)
    if a[0] != b[0]:
        return None
    t = go(a, b)
    return None if t is None else (t, holes)


def fragments(e) -> list:
    """Grid-to-grid contexts of a program: every grid-typed subtree s with one grid-typed proper subtree t that
    contains x (or is x) replaced by the hole, where nothing else in s mentions x outside t. Includes the program
    itself with x as the hole when x occurs once."""
    out = []

    def has_x(e):
        return e == ("x",) or any(has_x(c) for c in e[1:])

    def contexts(s):
        """All (context, inner) with inner grid-typed, containing every x of s."""
        res = [(HOLE, s)]
        withx = [i for i, c in enumerate(s[1:], 1) if has_x(c)]
        if len(withx) == 1:
            i = withx[0]
            c = s[i]
            if ret(c[0]) == "G" or len(c) > 1:
                for ctx, inner in contexts(c):
                    res.append((s[:i] + (ctx,) + s[i + 1:], inner))
        return res
    for s in subtrees(e):
        if ret(s[0]) != "G" or not has_x(s):
            continue
        for ctx, inner in contexts(s):
            if ctx != HOLE and ret(inner[0]) == "G":
                out.append((ctx, inner))
    return out


def domains(task) -> dict:
    """Slot value domains from the current demonstrations only. Colours: those the outputs add, then the others in
    the demonstrations or test inputs, plus the task-relative colours."""
    cin = set().union(*(set(np.unique(g).tolist()) for g in task.demo_in))
    cout = set().union(*(set(np.unique(g).tolist()) for g in task.demo_out))
    allc = set(task.colors())
    order = sorted(cout - cin) + sorted(cout & cin) + sorted(allc - cout)
    return {"C": [f"c{c}" for c in order], "D": list(DIRS4) + list(DIRS8[4:]), "I": list(INTS), "S": list(SEGS)}


def bindings(tpl, dom: dict, first: dict | None = None, cap: int = 512):
    """All slot assignments, the originating values first when they are in the domain."""
    ss = slots(tpl)
    lists = []
    for s in ss:
        vals = list(dom[s[1]])
        if first and first.get(s) in vals:
            vals.remove(first[s])
            vals.insert(0, first[s])
        lists.append(vals)
    for k, combo in enumerate(itertools.product(*lists)):
        if k >= cap:
            return
        yield dict(zip(ss, combo))


class Exec:
    """Charged, memoised evaluation of closed programs on the demo inputs of one task."""

    def __init__(self, inputs, prims=None):
        self.xs = list(inputs)
        self.n = len(self.xs)
        self.memo: dict = {("x",): tuple(self.xs)}
        self.evals = 0
        self.prims = prims or PRIMS

    def vals(self, e):
        if e in self.memo:
            return self.memo[e]
        p = self.prims[e[0]]
        if len(e) == 1:
            v = p.fn()
            out = (v,) * self.n
        else:
            kids = [self.vals(c) for c in e[1:]]
            if any(k is None for k in kids):
                self.memo[e] = None
                return None
            if p.ret != "A":
                self.evals += 1
            try:
                out = tuple(p.fn(*[k[i] for k in kids]) for i in range(self.n))
                if p.ret == "G":
                    for v in out:
                        if v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30):
                            raise EvalError("size")
            except (EvalError, IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError,
                    OverflowError):
                out = None
        self.memo[e] = out
        return out


def same(vals, ys) -> bool:
    return vals is not None and all(v.shape == y.shape and bool((v == y).all()) for v, y in zip(vals, ys))


_BITS: dict = {}


def innate_bits(tpl) -> float:
    """Innate description length of the concrete structure of a template (slots, hole and x are free)."""
    if tpl not in _BITS:
        from ..ng import prior as PR
        P = _BITS.setdefault("P", PR.innate())
        _BITS[tpl] = sum(-math.log2(max(P.get(s[0], 1e-3), 1e-9)) for s in subtrees(tpl) if s[0][0] != "?" and s[0] != "x")
    return _BITS[tpl]


def text(e) -> str:
    return to_str(e)
