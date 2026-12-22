"""Counting and copying: a third, HAND-ADDED language (language test after cycle 9). Not learned knowledge.

Two operations write to the grid: `tally` draws a number as a row of equal marks, `stamp` places copies of listed objects.
Where they write is a layout constant. As with colour literals, only constants that occur in the task are offered: they are
fitted to the demonstrations (inputs and outputs) and must hold in every one of them. WHAT is counted or copied is never
fitted; it has to be found by search over masks, lists and predicates, and that is what a learner can get better at.

Every learner, the untrained one included, gets the same operations, constants and charges.
"""
from __future__ import annotations

import ast

import numpy as np

from .enum import Language
from .substrate import EXTRA, SIGS, SUB_LOGW, LVal, _sel
from ..ws import dsl
from ..ws.dsl import PRIMS, Prim
from ..ws.grid import EvalError, Obj, bg_of, segment

PLACE: dict[str, Prim] = {}
SEGS = ("cc4", "cc8", "mc4", "mc8", "col")
MAX_LIT = 8


def _p(name, args, ret):
    def deco(fn):
        PLACE[name] = Prim(name, args, ret, fn, "place", (fn.__doc__ or "").strip())
        return fn
    return deco


# ---------------------------------------------------------------------------------------------- numbers, masks, lists


@_p("n_cells", ("M",), "I")
def n_cells(m):
    """Number of cells in the mask."""
    return int(m.sum())


@_p("n_parts", ("M",), "I")
def n_parts(m):
    """Number of 4-connected parts of the mask."""
    todo, H, W, n = m.ravel().tolist(), *m.shape, 0
    for i in range(H * W):
        if todo[i]:
            n, todo[i], stack = n + 1, False, [i]
            while stack:
                j = stack.pop()
                c = j % W
                for k in ((j - W) if j >= W else -1, (j + W) if j + W < H * W else -1, j - 1 if c else -1, j + 1 if c + 1 < W else -1):
                    if k >= 0 and todo[k]:
                        todo[k] = False
                        stack.append(k)
    return n


@_p("n_rows", ("M",), "I")
def n_rows(m):
    """Number of rows with a mask cell."""
    return int(m.any(1).sum())


@_p("n_cols", ("M",), "I")
def n_cols(m):
    """Number of columns with a mask cell."""
    return int(m.any(0).sum())


@_p("n_distinct", ("L", "K"), "I")
def n_distinct(l, k):
    """Number of different values of the key among the listed objects."""
    return len({int(k(o)) for o in l.objs})


@_p("n_first", ("L", "K"), "I")
def n_first(l, k):
    """Value of the key for the first listed object."""
    return int(k(l.objs[0]))


@_p("n_diff", ("I", "I"), "I")
def n_diff(a, b):
    """Absolute difference."""
    return abs(a - b)


@_p("m_fg", ("G",), "M")
def m_fg(g):
    """Non-background cells."""
    return g != bg_of(g)


@_p("m_holes", ("G", "S", "P"), "M")
def m_holes(g, seg, pred):
    """Cells enclosed by the selected objects."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        m[o.r0:o.r1 + 1, o.c0:o.c1 + 1] |= o.holes()
    return m


@_p("m_frame", ("G", "S", "P"), "M")
def m_frame(g, seg, pred):
    """Outermost cells of the bounding boxes of the selected objects."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        m[[o.r0, o.r1], o.c0:o.c1 + 1] = True
        m[o.r0:o.r1 + 1, [o.c0, o.c1]] = True
    return m


@_p("m_lack", ("G", "S", "P"), "M")
def m_lack(g, seg, pred):
    """Cells each selected object lacks to be left-right and up-down symmetric within its bounding box."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        k = o.mask()
        m[o.r0:o.r1 + 1, o.c0:o.c1 + 1] |= (k | k[::-1] | k[:, ::-1] | k[::-1, ::-1]) & ~k
    return m


for _n, _b in (("sym_lr", "sym_lr"), ("sym_ud", "sym_ud"), ("sym_4", "sym_4"), ("period", "repair_period"), ("connect", "connect")):
    PLACE[f"m_{_n}"] = Prim(f"m_{_n}", ("G",), "M", (lambda g, f=PRIMS[_b].fn: f(g) != g), "place", f"Cells that {_b} would change.")


@_p("p_beyond", ("P", "D"), "P")
def p_beyond(ref, d):
    """Object lies entirely on side d of an object satisfying the reference predicate."""
    def f(o, ctx):
        for r in ctx.objs:
            if r is not o and ref(r, ctx) and (d[0] == 0 or (o.r1 < r.r0 if d[0] < 0 else o.r0 > r.r1)) \
                    and (d[1] == 0 or (o.c1 < r.c0 if d[1] < 0 else o.c0 > r.c1)):
                return True
        return False
    return f


@_p("p_within", (), "P")
def p_within():
    """Object lies in the bounding box of another object (sides may touch)."""
    return lambda o, ctx: any(r is not o and r.size > 1 and r.r0 <= o.r0 and o.r1 <= r.r1 and r.c0 <= o.c0 and o.c1 <= r.c1 for r in ctx.objs)


def _box(g, bg, o):
    q = g[o.r0:o.r1 + 1, o.c0:o.c1 + 1]
    r, c = np.nonzero(q != bg)
    return Obj(r + o.r0, c + o.c0, q[r, c])


def _join(objs):
    return Obj(np.concatenate([o.rows for o in objs]), np.concatenate([o.cols for o in objs]), np.concatenate([o.colors for o in objs]))


@_p("l_box", ("L",), "L")
def l_box(l):
    """Each object together with everything inside its bounding box."""
    return LVal(l.grid, l.bg, [_box(l.grid, l.bg, o) for o in l.objs])


@_p("l_join", ("L",), "L")
def l_join(l):
    """All listed objects as one object."""
    if len(l.objs) < 2:
        raise EvalError("two objects needed")
    return LVal(l.grid, l.bg, [_join(l.objs)])


# ---------------------------------------------------------------------------------------------- the two writing operations


@_p("tally", ("G", "I", "Y"), "G")
def tally(g, n, y):
    """Draw n equal marks. y = (colour, axis, side it starts from, distance to that side, gap, side across, distance to that
    side, width across)."""
    c, ax, s, off, gap, s2, off2, w = y
    if not 0 <= n <= 30:
        raise EvalError("tally")
    out = (g if ax == 0 else g.T).copy()
    H, W = out.shape
    i = off + np.arange(n) * (1 + gap)
    a = off2 if s2 == 0 else W - w - off2
    if (n and i[-1] >= H) or a < 0 or a + w > W:
        raise EvalError("does not fit")
    out[i if s == 0 else H - 1 - i, a:a + w] = c
    return out if ax == 0 else out.T.copy()


def _at(rule, o0, ln, N) -> int:
    k, v = rule
    return {"start": v, "end": N - ln - v, "mid": (N - ln) // 2 + v, "by": o0 + v, "after": o0 + ln + v, "before": o0 - ln - v,
            "mirror": N - ln - o0}[k]


@_p("stamp", ("L", "Q"), "G")
def stamp(l, q):
    """Paint a copy of every listed object at each place of q; a place is a (row rule, column rule)."""
    out = l.grid.copy()
    H, W = out.shape
    for o in l.objs:
        for a, b in q:
            r, c = _at(a, o.r0, o.h, H), _at(b, o.c0, o.w, W)
            if r < 0 or c < 0 or r + o.h > H or c + o.w > W:
                raise EvalError("does not fit")
            out[o.rows - o.r0 + r, o.cols - o.c0 + c] = o.colors
    return out


# ---------------------------------------------------------------------------------------------- layout constants


def fit_tally(xs, ys) -> list:
    """Layouts of single-coloured rows of marks that fit the added cells of every demonstration."""
    common = None
    for x, y in zip(xs, ys):
        d = x != y
        cs = np.unique(y[d])
        if len(cs) != 1:
            return []
        here = set()
        for ax, m in ((0, d), (1, d.T)):
            H, W = m.shape
            r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
            w = len(c)
            if c[-1] - c[0] + 1 != w or not m[r].all(0)[c].all():
                continue
            st = set(np.diff(r).tolist())
            if len(st) > 1:
                continue
            for gap in ([st.pop() - 1] if st else range(4)):
                for s, off in ((0, int(r[0])), (1, int(H - 1 - r[-1]))):
                    for s2, off2 in ((0, int(c[0])), (1, int(W - 1 - c[-1]))):
                        here.add((int(cs[0]), ax, s, off, gap, s2, off2, w))
        common = here if common is None else common & here
        if not common:
            return []
    return sorted(common, key=lambda t: (t[3] + t[6], t[4], t))[:MAX_LIT]


def _rules(r, o0, ln, N) -> list:
    """(cost, rule) for one axis."""
    out = [(1 + v, (k, v)) for k, v in (("start", r), ("end", N - ln - r)) if v <= 4]
    v = r - (N - ln) // 2
    if abs(v) <= 1:
        out.append((1 + 2 * abs(v), ("mid", v)))
    out.append((1 if r == o0 else 5, ("by", r - o0)))
    out += [(2 + v, (k, v)) for k, v in (("after", r - o0 - ln), ("before", o0 - ln - r)) if 0 <= v <= 4]
    if r == N - ln - o0:
        out.append((3, ("mirror", 0)))
    return out


def _sources(x) -> list:
    """Candidate objects of one input: every segmentation, plain, with box content, and joined."""
    out, seen, bg = [], set(), bg_of(x)
    for s in SEGS:
        obs = segment(x, s).objs[:40]
        for o in list(obs) + [_box(x, bg, o) for o in obs] + ([_join(obs)] if len(obs) > 1 else []):
            k = tuple(sorted(zip(o.rows.tolist(), o.cols.tolist(), o.colors.tolist())))
            if k not in seen:
                seen.add(k)
                out.append(o)
    return out


def _places(x, y) -> dict:
    """(row rule, column rule) -> {object: added cells it explains (bit set)}, for copies that agree with the output."""
    d = x != y
    H, W = d.shape
    ids = {(r, c): i for i, (r, c) in enumerate(zip(*map(np.ndarray.tolist, np.nonzero(d))))}
    out: dict = {}
    for n, o in enumerate(_sources(x)):
        R, C = H - o.h + 1, W - o.w + 1
        ok, new = np.ones((R, C), dtype=bool), np.zeros((R, C), dtype=bool)
        rr, cc = (o.rows - o.r0).tolist(), (o.cols - o.c0).tolist()
        for a, b, v in zip(rr, cc, o.colors.tolist()):
            ok &= y[a:a + R, b:b + C] == v
            new |= d[a:a + R, b:b + C]
        for r, c in zip(*map(np.ndarray.tolist, np.nonzero(ok & new))):
            bits = 0
            for a, b in zip(rr, cc):
                i = ids.get((r + a, c + b))
                if i is not None:
                    bits |= 1 << i
            for w1, a in _rules(r, o.r0, o.h, H):
                for w2, b in _rules(c, o.c0, o.w, W):
                    e = out.setdefault((a, b), [w1 + w2, {}])
                    e[0] = min(e[0], w1 + w2)
                    e[1][n] = bits
    return out


def fit_stamp(xs, ys, max_places: int = 4, max_checks: int = 300) -> tuple:
    """(sets of places that explain every demonstration for some choice of objects, candidate sets checked)."""
    P, full = [], []
    for x, y in zip(xs, ys):
        P.append(_places(x, y))
        full.append((1 << int((x != y).sum())) - 1)
        if not P[-1]:
            return [], 0
    common = [q for q in P[0] if all(q in p for p in P[1:])]
    cost = {q: max(p[q][0] for p in P) for q in common}
    common.sort(key=lambda q: (cost[q], q))
    checks, out = 0, []

    def holds(Q) -> bool:
        for p, f in zip(P, full):
            objs, got = set.intersection(*(set(p[q][1]) for q in Q)), 0
            for n in objs:
                for q in Q:
                    got |= p[q][1][n]
            if got != f:
                return False
        return True
    for q in common:
        checks += 1
        if holds((q,)):
            out.append((q,))
        if checks >= max_checks:
            break
    if not out:
        tried = set()
        for n in sorted({n for q in common for n in P[0][q][1]}):
            mine = [q for q in common if n in P[0][q][1]]
            stack = [((), 0)]
            while stack and checks < max_checks:
                Q, got = stack.pop()
                if got == full[0]:
                    k = tuple(sorted(Q))
                    if k not in tried:
                        tried.add(k)
                        checks += 1
                        if holds(k):
                            out.append(k)
                    continue
                if len(Q) < max_places:
                    low = ~got & (got + 1)                     # first added cell not yet explained
                    stack += [(Q + (q,), got | P[0][q][1][n]) for q in reversed(mine) if P[0][q][1][n] & low]
    out.sort(key=lambda Q: (len(Q), sum(cost[q] for q in Q), Q))
    return out[:MAX_LIT], checks


# ---------------------------------------------------------------------------------------------- the language


def add_layouts(lang: Language, names) -> None:
    """Make the layout constants named in a stored program available again (their name spells out their value)."""
    for n in names:
        if n[1:2] == ":":
            lang.prims[n] = Prim(n, (), n[0].upper(), (lambda v=ast.literal_eval(n[2:]): v), "layout", "layout constant fitted to the demonstrations")


PLACE_G = ("tally", "stamp")
PLACE_LOGW = {**SUB_LOGW, "n_diff": -1.0}
_DROP_M = ("m_alt", "m_side", "m_few", "m_grow", "m_shift")          # shape edits: they never change what is there to count
SIG_FN = {**SIGS, "Y": lambda vals, ctxs: vals[0], "Q": lambda vals, ctxs: vals[0]}


def place_language(task) -> Language | None:
    """The third queue for one task, or None if no layout fits its demonstrations (the queue then costs nothing)."""
    xs, ys = task.demo_in, task.demo_out
    if any(x.shape != y.shape or not (x != y).any() for x, y in zip(xs, ys)):
        return None
    Y = fit_tally(xs, ys)
    Q, checks = fit_stamp(xs, ys)
    if not Y and not Q:
        return None
    L = Language(extra={**EXTRA, **PLACE}, sigs=SIG_FN, logw=dict(PLACE_LOGW))
    for n in [n for n, p in L.prims.items() if (p.ret == "G" and n not in PLACE_G) or p.ret in ("A", "O") or n in _DROP_M
              or any(a in ("A", "O") for a in p.args) or (n == "tally" and not Y) or (n == "stamp" and not Q)]:
        del L.prims[n]
    add_layouts(L, [f"{t}:{v}".replace(" ", "") for t, lits in (("y", Y), ("q", Q)) for v in lits])
    L.fit_cost = checks + len(Y)                                 # charged like any other evaluation on the demonstrations
    return L


assert not set(PLACE) & (set(PRIMS) | set(EXTRA))
