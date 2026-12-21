"""A richer, bounded typed substrate: cell masks (M), object lists (L) and sort keys (K).

HAND-ADDED LANGUAGE, NOT LEARNED KNOWLEDGE. These are general building blocks (indexing, filtering, neighbourhoods,
sorting, placement). Nothing here solves a task family on its own; whatever useful combinations exist must be found by
search and kept by the learner. Every comparison gives the untrained learner exactly the same language.

The base DSL table is not modified: `rich_language()` returns a private Language.
"""
from __future__ import annotations

import numpy as np

from .enum import Language
from ..ws.dsl import PRIMS, Prim
from ..ws.grid import EvalError, bg_of, gkey, segment

EXTRA: dict[str, Prim] = {}


def _p(name, args, ret):
    def deco(fn):
        EXTRA[name] = Prim(name, args, ret, fn, "substrate", (fn.__doc__ or "").strip())
        return fn
    return deco


def _sel(g, seg, pred):
    ctx = segment(g, seg)
    s = [o for o in ctx.objs if pred(o, ctx)]
    if not s:
        raise EvalError("nothing selected")
    return ctx, s


# ------------------------------------------------------------------------------------------------ masks


@_p("m_objs", ("G", "S", "P"), "M")
def m_objs(g, seg, pred):
    """Cells of the selected objects."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        m[o.rows, o.cols] = True
    return m


@_p("m_boxes", ("G", "S", "P"), "M")
def m_boxes(g, seg, pred):
    """All cells of the bounding boxes of the selected objects."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        m[o.r0:o.r1 + 1, o.c0:o.c1 + 1] = True
    return m


@_p("m_alt", ("G", "S", "P", "D"), "M")
def m_alt(g, seg, pred, d):
    """Every second row / column / diagonal cell of each selected object, counted from its side facing d."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        k = np.zeros(o.size, dtype=np.int64)
        if d[0]:
            k = k + (o.rows - o.r0 if d[0] < 0 else o.r1 - o.rows)
        if d[1]:
            k = k + (o.cols - o.c0 if d[1] < 0 else o.c1 - o.cols)
        q = k % 2 == 0
        m[o.rows[q], o.cols[q]] = True
    return m


@_p("m_side", ("G", "S", "P", "D"), "M")
def m_side(g, seg, pred, d):
    """Cells of each selected object on its extreme row / column in direction d (corner cell set for diagonals)."""
    _, s = _sel(g, seg, pred)
    m = np.zeros(g.shape, dtype=bool)
    for o in s:
        q = np.ones(o.size, dtype=bool)
        if d[0]:
            q &= o.rows == (o.r0 if d[0] < 0 else o.r1)
        if d[1]:
            q &= o.cols == (o.c0 if d[1] < 0 else o.c1)
        m[o.rows[q], o.cols[q]] = True
    return m


@_p("m_color", ("G", "C"), "M")
def m_color(g, c):
    """Cells of colour c."""
    m = g == c
    if not m.any():
        raise EvalError("colour absent")
    return m


def _nbrs(m):
    p = np.pad(m.astype(np.int8), 1)
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]


@_p("m_few", ("M", "I"), "M")
def m_few(m, k):
    """Cells of the mask with at most k of their 4 neighbours in the mask."""
    return m & (_nbrs(m) <= k)


@_p("m_grow", ("M",), "M")
def m_grow(m):
    """The mask and its 4-neighbours."""
    return m | (_nbrs(m) > 0)


@_p("m_shift", ("M", "D"), "M")
def m_shift(m, d):
    """The mask moved one cell in direction d."""
    out = np.zeros_like(m)
    H, W = m.shape
    dr, dc = d
    out[max(dr, 0):H + min(dr, 0), max(dc, 0):W + min(dc, 0)] = m[max(-dr, 0):H + min(-dr, 0), max(-dc, 0):W + min(-dc, 0)]
    return out


@_p("m_and", ("M", "M"), "M")
def m_and(a, b):
    """Intersection."""
    return a & b


@_p("m_or", ("M", "M"), "M")
def m_or(a, b):
    """Union."""
    return a | b


@_p("m_minus", ("M", "M"), "M")
def m_minus(a, b):
    """Difference."""
    return a & ~b


@_p("paint", ("G", "M", "C"), "G")
def paint(g, m, c):
    """Set the masked cells to colour c."""
    if m.shape != g.shape or not m.any() or not isinstance(c, (int, np.integer)) or c < 0:
        raise EvalError("paint")
    out = g.copy()
    out[m] = c
    return out


@_p("erase", ("G", "M"), "G")
def erase(g, m):
    """Set the masked cells to the background colour."""
    if m.shape != g.shape or not m.any():
        raise EvalError("erase")
    out = g.copy()
    out[m] = bg_of(g)
    return out


# ------------------------------------------------------------------------------------------------ object lists


class LVal:
    __slots__ = ("grid", "bg", "objs", "key")

    def __init__(self, grid, bg, objs):
        self.grid, self.bg, self.objs = grid, bg, objs
        self.key = gkey(grid) + b"|" + b",".join(b"%d.%d.%d" % (o.r0, o.c0, o.size) for o in objs)


@_p("l_objs", ("G", "S", "P"), "L")
def l_objs(g, seg, pred):
    """The selected objects as a list, in reading order."""
    ctx, s = _sel(g, seg, pred)
    return LVal(g, ctx.bg, sorted(s, key=lambda o: (o.r0, o.c0)))


@_p("l_sort", ("L", "K"), "L")
def l_sort(l, k):
    """Stable sort, ascending by key."""
    return LVal(l.grid, l.bg, sorted(l.objs, key=k))


@_p("l_rev", ("L",), "L")
def l_rev(l):
    """Reverse."""
    return LVal(l.grid, l.bg, l.objs[::-1])


@_p("l_take", ("L", "I"), "L")
def l_take(l, k):
    """The first k objects."""
    if k >= len(l.objs):
        raise EvalError("take")
    return LVal(l.grid, l.bg, l.objs[:k])


for _n, _f, _d in (
        ("k_size", lambda o: o.size, "number of cells"), ("k_height", lambda o: o.h, "bounding-box height"),
        ("k_width", lambda o: o.w, "bounding-box width"), ("k_row", lambda o: o.r0, "top row"),
        ("k_col", lambda o: o.c0, "left column"),
        ("k_colors", lambda o: o.ncolors(), "number of colours"),
        ("k_minor", lambda o: int((o.colors != o.color).sum()), "cells not in the majority colour"),
        ("k_holes", lambda o: int(o.holes().sum()), "enclosed empty cells"),
        ("k_color", lambda o: o.color, "majority colour value")):
    EXTRA[_n] = Prim(_n, (), "K", (lambda f=_f: f), "substrate", _d)


def _axis(d):
    if bool(d[0]) == bool(d[1]):
        raise EvalError("orthogonal direction needed")
    return ("c0", "c1", "w") if d[1] else ("r0", "r1", "h"), (d[0] + d[1]) > 0


@_p("arrange", ("L", "D"), "G")
def arrange(l, d):
    """Re-lay the listed objects along the axis of d in list order, inside their original span and with the original
    gaps; every object keeps its coordinate on the other axis."""
    (a0, a1, ln), fwd = _axis(d)
    if len(l.objs) < 2:
        raise EvalError("two objects needed")
    pos = sorted(l.objs, key=lambda o: getattr(o, a0))
    gaps = [getattr(q, a0) - getattr(p, a1) - 1 for p, q in zip(pos, pos[1:])]
    if min(gaps) < 0:
        raise EvalError("overlap")
    out = l.grid.copy()
    for o in l.objs:
        out[o.rows, o.cols] = l.bg
    cur = getattr(pos[0], a0)
    seq = l.objs if fwd else l.objs[::-1]
    for i, o in enumerate(seq):
        dr, dc = (0, cur - o.c0) if d[1] else (cur - o.r0, 0)
        out[o.rows + dr, o.cols + dc] = o.colors
        cur += getattr(o, ln) + (gaps[i] if i < len(gaps) else 0)
    return out


@_p("pack", ("L", "D", "D"), "G")
def pack(l, d, side):
    """Blank canvas; the listed objects stacked without gaps along d, aligned to the canvas side `side`."""
    (_, _, ln), fwd = _axis(d)
    _axis(side)
    if bool(d[0]) == bool(side[0]):
        raise EvalError("perpendicular side needed")
    H, W = l.grid.shape
    out = np.full_like(l.grid, l.bg)
    if sum(getattr(o, ln) for o in l.objs) > (W if d[1] else H):
        raise EvalError("does not fit")
    cur = 0 if fwd else (W if d[1] else H)
    for o in l.objs:
        if not fwd:
            cur -= getattr(o, ln)
        r = cur if d[0] else (0 if side[0] < 0 else H - o.h)
        c = cur if d[1] else (0 if side[1] < 0 else W - o.w)
        out[o.rows - o.r0 + r, o.cols - o.c0 + c] = o.colors
        if fwd:
            cur += getattr(o, ln)
    return out


def _sig_m(vals, ctxs):
    return b"".join(bytes(m.shape) + np.packbits(m).tobytes() for m in vals)


def _sig_l(vals, ctxs):
    return b"#".join(v.key for v in vals)


def _sig_k(vals, ctxs):
    return tuple(int(vals[i](o)) for i, cs in enumerate(ctxs) for c in cs for o in c.objs)


SIGS = {"M": _sig_m, "L": _sig_l, "K": _sig_k}


def rich_language(logw: dict | None = None) -> Language:
    return Language(extra=EXTRA, sigs=SIGS, logw=logw)


# The substrate searched on its own: the base grid operations are left out, so that its programs do not compete with
# every base program at the root. Same primitives, no task knowledge; the untrained learner uses the same queue.
SUB_G = ("arrange", "pack", "paint", "erase")
SUB_LOGW = {"x": 1.0, "p_true": 2.0, "d_ul": -1.0, "d_ur": -1.0, "d_dl": -1.0, "d_dr": -1.0, "LIT": 1.0, "p_and": -1.0}


def substrate_language(logw: dict | None = None) -> Language:
    L = Language(extra=EXTRA, sigs=SIGS, logw=dict(SUB_LOGW) if logw is None else logw)
    for n in [n for n, p in L.prims.items() if (p.ret == "G" and n not in SUB_G) or p.ret in ("A", "O")
              or any(a in ("A", "O") for a in p.args)]:
        del L.prims[n]
    return L


# checked at import: the substrate never shadows a base primitive
assert not set(EXTRA) & set(PRIMS)
