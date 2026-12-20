"""A generic, typed ARC-style DSL (trusted, hand-written primitives executed in-process).

Types
    G Grid        numpy int8 array (<= 30x30)
    C Color       int 0..9
    I Int         small int
    D Dir         (dr, dc) unit step, 8 directions
    S Seg         segmenter name (see grid.SEG_MODES); a segmenter maps a grid to its objects (Objs)
    O Obj         one object (cells with colours)
    P Pred        predicate over an object in the context of its segmentation: f(obj, ctx) -> bool
    A Action      in-place edit of a grid copy given the selected objects: f(out, sel, ctx) -> None

Every primitive is a pure function of its (per-input) arguments. Primitives raise grid.EvalError when undefined;
all outputs are size-guarded (grid.MAXS) and every loop is bounded by the grid size, so evaluation cannot hang.
Nothing here is specific to any benchmark generator: the operations are the usual ARC vocabulary (geometry,
colour maps, connected objects, selection predicates, per-object actions, symmetry, periodicity, overlay).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .grid import DT, MAXS, SEG_MODES, EvalError, Obj, bg_of, check, segment

TYPES = ("G", "C", "I", "D", "S", "O", "P", "A")
DIRS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1),
        "ul": (-1, -1), "ur": (-1, 1), "dl": (1, -1), "dr": (1, 1)}


@dataclass(frozen=True)
class Prim:
    name: str
    args: tuple
    ret: str
    fn: Callable
    group: str
    doc: str = ""


PRIMS: dict[str, Prim] = {}
_tok = itertools.count()


def prim(name: str, args: tuple, ret: str, group: str):
    def deco(fn):
        PRIMS[name] = Prim(name, tuple(args), ret, fn, group, (fn.__doc__ or "").strip())
        return fn
    return deco


def const(name: str, ret: str, value, group: str, doc: str):
    PRIMS[name] = Prim(name, (), ret, (lambda v=value: v), group, doc)


# ----------------------------------------------------------------------------------------------- constants
for _c in range(10):
    const(f"c{_c}", "C", _c, "color_lit", f"literal colour {_c} (only offered when it occurs in the task)")
const("c_own", "C", -1, "color", "the colour of the object being acted on (only meaningful inside actions; "
      "grid-level colour operations reject it)")
for _k in (1, 2, 3):
    const(f"i{_k}", "I", _k, "int", f"integer {_k}")
for _d, _v in DIRS.items():
    const(f"d_{_d}", "D", _v, "dir", f"direction {_d} {_v}")
for _m in SEG_MODES:
    const(f"s_{_m}", "S", _m, "seg", f"segmenter {_m}")

def _col(c):
    if c < 0:
        raise EvalError("c_own outside an action")


def _oc(col, o):
    """Resolve an action colour: c_own (-1) means the object's own colour."""
    return o.color if col < 0 else col


# ----------------------------------------------------------------------------------------------- geometry


@prim("rot90", ("G",), "G", "geom")
def rot90(g):
    """Rotate 90 degrees clockwise."""
    return np.ascontiguousarray(np.rot90(g, -1))


@prim("rot180", ("G",), "G", "geom")
def rot180(g):
    """Rotate 180 degrees."""
    return np.ascontiguousarray(np.rot90(g, 2))


@prim("rot270", ("G",), "G", "geom")
def rot270(g):
    """Rotate 90 degrees counter-clockwise."""
    return np.ascontiguousarray(np.rot90(g, 1))


@prim("flip_lr", ("G",), "G", "geom")
def flip_lr(g):
    """Mirror left-right."""
    return np.ascontiguousarray(g[:, ::-1])


@prim("flip_ud", ("G",), "G", "geom")
def flip_ud(g):
    """Mirror up-down."""
    return np.ascontiguousarray(g[::-1])


@prim("transpose", ("G",), "G", "geom")
def transpose(g):
    """Transpose (mirror about the main diagonal)."""
    return np.ascontiguousarray(g.T)


@prim("crop_content", ("G",), "G", "geom")
def crop_content(g):
    """Crop to the bounding box of all non-background cells."""
    rr, cc = np.nonzero(g != bg_of(g))
    if not len(rr):
        raise EvalError("empty")
    return g[rr.min():rr.max() + 1, cc.min():cc.max() + 1].copy()


@prim("upscale", ("G", "I"), "G", "geom")
def upscale(g, k):
    """Scale each cell up to a k x k block."""
    if k < 1 or g.shape[0] * k > MAXS or g.shape[1] * k > MAXS:
        raise EvalError("upscale")
    return np.repeat(np.repeat(g, k, axis=0), k, axis=1)


@prim("downscale", ("G", "I"), "G", "geom")
def downscale(g, k):
    """Inverse of upscale: keep the top-left cell of each k x k block (sides must be divisible by k)."""
    if k < 2 or g.shape[0] % k or g.shape[1] % k:
        raise EvalError("downscale")
    return g[::k, ::k].copy()


@prim("tile", ("G", "I", "I"), "G", "geom")
def tile(g, a, b):
    """Tile the grid a times vertically and b times horizontally."""
    if a < 1 or b < 1 or g.shape[0] * a > MAXS or g.shape[1] * b > MAXS:
        raise EvalError("tile")
    return np.tile(g, (a, b))


@prim("hcat", ("G", "G"), "G", "geom")
def hcat(a, b):
    """Concatenate side by side (equal heights)."""
    if a.shape[0] != b.shape[0]:
        raise EvalError("hcat")
    return check(np.hstack([a, b]))


@prim("vcat", ("G", "G"), "G", "geom")
def vcat(a, b):
    """Stack vertically (equal widths)."""
    if a.shape[1] != b.shape[1]:
        raise EvalError("vcat")
    return check(np.vstack([a, b]))


# ----------------------------------------------------------------------------------------------- colour


@prim("bg", ("G",), "C", "color")
def bg(g):
    """Background colour (most common colour)."""
    return bg_of(g)


def _fg_counts(g):
    bc = np.bincount(g.ravel().astype(np.int64), minlength=10)
    bc[bg_of(g)] = 0
    return bc


@prim("fg_most", ("G",), "C", "color")
def fg_most(g):
    """Most common non-background colour."""
    bc = _fg_counts(g)
    if bc.max() == 0:
        raise EvalError("no fg")
    return int(bc.argmax())


@prim("fg_least", ("G",), "C", "color")
def fg_least(g):
    """Least common non-background colour that is present."""
    bc = _fg_counts(g)
    if bc.max() == 0:
        raise EvalError("no fg")
    bc = np.where(bc > 0, bc, 10 ** 6)
    return int(bc.argmin())


@prim("recolor", ("G", "C", "C"), "G", "color")
def recolor(g, a, b):
    """Replace every cell of colour a by colour b."""
    if a == b or a < 0 or b < 0:
        raise EvalError("noop")
    out = g.copy()
    out[g == a] = b
    return out


@prim("keep_color", ("G", "C"), "G", "color")
def keep_color(g, c):
    """Keep only cells of colour c; everything else becomes background."""
    _col(c)
    out = np.full_like(g, bg_of(g))
    out[g == c] = c
    return out


@prim("remove_color", ("G", "C"), "G", "color")
def remove_color(g, c):
    """Cells of colour c become background."""
    _col(c)
    out = g.copy()
    out[g == c] = bg_of(g)
    return out


@prim("map_fg", ("G", "C"), "G", "color")
def map_fg(g, c):
    """Every non-background cell becomes colour c."""
    _col(c)
    out = g.copy()
    out[g != bg_of(g)] = c
    return out


# ----------------------------------------------------------------------------------------------- regions


def _reach_from_border(free: np.ndarray) -> np.ndarray:
    """Cells of `free` 4-reachable from the grid border through `free` cells."""
    H, W = free.shape
    reach = np.zeros_like(free)
    stack = [(r, c) for r in range(H) for c in (0, W - 1) if free[r, c]]
    stack += [(r, c) for c in range(W) for r in (0, H - 1) if free[r, c]]
    for r, c in stack:
        reach[r, c] = True
    while stack:
        r, c = stack.pop()
        for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and not reach[rr, cc]:
                reach[rr, cc] = True
                stack.append((rr, cc))
    return reach


@prim("fill_enclosed", ("G", "C"), "G", "region")
def fill_enclosed(g, c):
    """Background cells not 4-connected to the border through background become colour c."""
    _col(c)
    b = bg_of(g)
    free = g == b
    enc = free & ~_reach_from_border(free)
    out = g.copy()
    out[enc] = c
    return out


@prim("gravity", ("G", "D"), "G", "region")
def gravity(g, d):
    """Every non-background cell falls in direction d (orthogonal only) within its row/column."""
    dr, dc = d
    if dr and dc:
        raise EvalError("diagonal gravity")
    b = bg_of(g)
    h = g
    if dc:
        h = g.T
    out = np.full_like(h, b)
    down = (dr if dr else dc) > 0
    for j in range(h.shape[1]):
        col = h[:, j]
        vals = col[col != b]
        if down:
            out[h.shape[0] - len(vals):, j] = vals
        else:
            out[:len(vals), j] = vals
    return out.T.copy() if dc else out


@prim("connect", ("G",), "G", "region")
def connect(g):
    """Join every pair of same-coloured cells in a row or column that only have background between them."""
    b = bg_of(g)
    out = g.copy()
    for arr, o in ((g, out), (g.T, out.T)):
        for i in range(arr.shape[0]):
            row = arr[i]
            idx = np.nonzero(row != b)[0]
            for a, z in zip(idx[:-1], idx[1:]):
                if z > a + 1 and row[a] == row[z]:
                    seg = o[i, a + 1:z]
                    seg[seg == b] = row[a]
    return out


# ----------------------------------------------------------------------------------------------- symmetry


def _sym_fill_lr(g):
    b = bg_of(g)
    H, W = g.shape
    fg = g != b
    cols = np.nonzero(fg.any(0))[0]
    if not len(cols):
        raise EvalError("empty")
    best, bs = None, None
    for s in range(2 * int(cols.min()), 2 * int(cols.max()) + 1):
        lo, hi = max(0, s - W + 1), min(W - 1, s)
        a = g[:, lo:hi + 1]
        m = g[:, s - hi:s - lo + 1][:, ::-1]
        fa, fm = fg[:, lo:hi + 1], fg[:, s - hi:s - lo + 1][:, ::-1]
        both = fa & fm
        eq = a == m
        agree = int((both & eq).sum())
        conflict = int(both.sum()) - agree
        sc = agree - 2 * conflict
        if bs is None or sc > bs:
            bs, best = sc, s
    s = best
    lo, hi = max(0, s - W + 1), min(W - 1, s)
    out = g.copy()
    src = g[:, s - hi:s - lo + 1][:, ::-1]
    dst = out[:, lo:hi + 1]
    fill = (dst == b) & (src != b)
    dst[fill] = src[fill]
    return out


@prim("sym_lr", ("G",), "G", "sym")
def sym_lr(g):
    """Complete left-right mirror symmetry: find the best vertical axis, fill background cells from their mirror."""
    return _sym_fill_lr(g)


@prim("sym_ud", ("G",), "G", "sym")
def sym_ud(g):
    """Complete up-down mirror symmetry (best horizontal axis)."""
    return np.ascontiguousarray(_sym_fill_lr(g.T).T)


@prim("sym_4", ("G",), "G", "sym")
def sym_4(g):
    """Complete both mirror symmetries (left-right then up-down then left-right)."""
    return _sym_fill_lr(np.ascontiguousarray(_sym_fill_lr(_sym_fill_lr(g).T).T))


@prim("overlay", ("G", "G"), "G", "sym")
def overlay(a, b):
    """Paint the non-background cells of b over a (equal shapes)."""
    if a.shape != b.shape:
        raise EvalError("overlay shape")
    out = a.copy()
    m = b != bg_of(b)
    out[m] = b[m]
    return out


@prim("repair_period", ("G",), "G", "sym")
def repair_period(g):
    """Find the 2-D period (py, px) that best explains the grid (MDL: tile size + 4 x exceptions, every residue
    class having >= 3 cells) and repaint each cell with the majority colour of its residue class (restores a
    periodic pattern with a few corrupted cells)."""
    H, W = g.shape
    rr, cc = np.indices((H, W))
    flat = g.ravel().astype(np.int64)
    best = None
    for py in sorted(set(range(1, min(H, 8) + 1)) | {H}):
        for px in sorted(set(range(1, min(W, 8) + 1)) | {W}):
            area = py * px
            if area * 3 > H * W or area > 64:
                continue
            cls = ((rr % py) * px + (cc % px)).ravel()
            cnt = np.bincount(cls * 10 + flat, minlength=area * 10).reshape(area, 10)
            err = H * W - int(cnt.max(1).sum())
            key = (area + 4 * err, area)
            if best is None or key < best[0]:
                best = (key, py, px, cnt.argmax(1).astype(DT).reshape(py, px))
    if best is None:
        raise EvalError("no period")
    _, py, px, maj = best
    out = np.tile(maj, (H // py + 1, W // px + 1))[:H, :W]
    return np.ascontiguousarray(out)


# ----------------------------------------------------------------------------------------------- objects


def _select(g, seg, pred):
    ctx = segment(g, seg)
    return ctx, [o for o in ctx.objs if pred(o, ctx)]


@prim("apply", ("G", "S", "P", "A"), "G", "obj")
def apply_sel(g, seg, pred, act):
    """Segment g, select the objects satisfying pred, apply the action to them (on a copy of g)."""
    ctx, sel = _select(g, seg, pred)
    if not sel:
        raise EvalError("nothing selected")
    out = g.copy()
    act(out, sel, ctx)
    return out


@prim("keep", ("G", "S", "P"), "G", "obj")
def keep_sel(g, seg, pred):
    """Keep only the selected objects; everything else becomes background."""
    ctx, sel = _select(g, seg, pred)
    if not sel:
        raise EvalError("nothing selected")
    out = np.full_like(g, ctx.bg)
    for o in sel:
        out[o.rows, o.cols] = o.colors
    return out


@prim("crop_sel", ("G", "S", "P"), "G", "obj")
def crop_sel(g, seg, pred):
    """Crop to the union bounding box of the selected objects."""
    ctx, sel = _select(g, seg, pred)
    if not sel:
        raise EvalError("nothing selected")
    r0 = min(o.r0 for o in sel); r1 = max(o.r1 for o in sel)
    c0 = min(o.c0 for o in sel); c1 = max(o.c1 for o in sel)
    return g[r0:r1 + 1, c0:c1 + 1].copy()


@prim("the_obj", ("G", "S", "P"), "O", "obj")
def the_obj(g, seg, pred):
    """The selected object (the largest one, first in reading order, if several are selected)."""
    ctx, sel = _select(g, seg, pred)
    if not sel:
        raise EvalError("nothing selected")
    return max(sel, key=lambda o: (o.size, -o.idx))


@prim("obj_color", ("O",), "C", "obj")
def obj_color(o):
    """Majority colour of an object."""
    return o.color


@prim("count_sel", ("G", "S", "P"), "I", "obj")
def count_sel(g, seg, pred):
    """Number of selected objects."""
    return len(_select(g, seg, pred)[1])


@prim("bar", ("I", "C"), "G", "obj")
def bar(n, c):
    """A 1 x n grid of colour c (a count rendered as a bar)."""
    if not 1 <= n <= MAXS or c < 0:
        raise EvalError("bar")
    return np.full((1, n), c, dtype=DT)


# ----------------------------------------------------------------------------------------------- predicates


@prim("p_true", (), "P", "pred")
def p_true():
    """Every object."""
    return lambda o, c: True


@prim("p_size_eq", ("I",), "P", "pred")
def p_size_eq(k):
    """Object has exactly k cells."""
    return lambda o, c: o.size == k


@prim("p_size_gt", ("I",), "P", "pred")
def p_size_gt(k):
    """Object has more than k cells."""
    return lambda o, c: o.size > k


@prim("p_size_lt", ("I",), "P", "pred")
def p_size_lt(k):
    """Object has fewer than k cells."""
    return lambda o, c: o.size < k


@prim("p_largest", (), "P", "pred")
def p_largest():
    """Object has the maximum size in its segmentation."""
    return lambda o, c: o.size == c.maxsize


@prim("p_smallest", (), "P", "pred")
def p_smallest():
    """Object has the minimum size in its segmentation."""
    return lambda o, c: o.size == c.minsize


@prim("p_color", ("C",), "P", "pred")
def p_color(col):
    """Object's majority colour is col."""
    _col(col)
    return lambda o, c: o.color == col


@prim("p_border", (), "P", "pred")
def p_border():
    """Object touches the grid border."""
    return lambda o, c: o.r0 == 0 or o.c0 == 0 or o.r1 == c.H - 1 or o.c1 == c.W - 1


@prim("p_rect", (), "P", "pred")
def p_rect():
    """Object is a solid rectangle of at least 2 cells."""
    return lambda o, c: o.size > 1 and o.size == o.h * o.w


@prim("p_hollow", (), "P", "pred")
def p_hollow():
    """Object encloses at least one non-object cell (has a hole)."""
    return lambda o, c: bool(o.holes().any())


@prim("p_hline", (), "P", "pred")
def p_hline():
    """Object is a horizontal line (height 1, width >= 2)."""
    return lambda o, c: o.h == 1 and o.w >= 2


@prim("p_vline", (), "P", "pred")
def p_vline():
    """Object is a vertical line (width 1, height >= 2)."""
    return lambda o, c: o.w == 1 and o.h >= 2


@prim("p_taller", (), "P", "pred")
def p_taller():
    """Bounding box is taller than wide."""
    return lambda o, c: o.h > o.w


@prim("p_wider", (), "P", "pred")
def p_wider():
    """Bounding box is wider than tall."""
    return lambda o, c: o.w > o.h


@prim("p_square", (), "P", "pred")
def p_square():
    """Bounding box is square."""
    return lambda o, c: o.w == o.h


def _extreme(attr, fn):
    def mk():
        def f(o, c):
            v = c.get(("ext", attr), lambda: fn(getattr(q, attr) for q in c.objs))
            return getattr(o, attr) == v
        return f
    return mk


PRIMS["p_top"] = Prim("p_top", (), "P", _extreme("r0", min), "pred", "Object's top row is the topmost of all objects.")
PRIMS["p_bottom"] = Prim("p_bottom", (), "P", _extreme("r1", max), "pred", "Object's bottom row is the lowest.")
PRIMS["p_left"] = Prim("p_left", (), "P", _extreme("c0", min), "pred", "Object's left column is the leftmost.")
PRIMS["p_right"] = Prim("p_right", (), "P", _extreme("c1", max), "pred", "Object's right column is the rightmost.")


@prim("p_color_unique", (), "P", "pred")
def p_color_unique():
    """No other object has the same majority colour."""
    return lambda o, c: c.color_counts[o.color] == 1


@prim("p_color_common", (), "P", "pred")
def p_color_common():
    """Object's colour is the most frequent object colour (and shared by >= 2 objects)."""
    def f(o, c):
        cc = c.color_counts
        m = max(cc.values())
        return m > 1 and cc[o.color] == m
    return f


@prim("p_shape_unique", (), "P", "pred")
def p_shape_unique():
    """No other object has the same shape (translation-invariant cell mask)."""
    return lambda o, c: c.shape_counts[o.shape_key()] == 1


@prim("p_shape_common", (), "P", "pred")
def p_shape_common():
    """At least one other object has the same shape."""
    return lambda o, c: c.shape_counts[o.shape_key()] > 1


@prim("p_sym", (), "P", "pred")
def p_sym():
    """Object's colour pattern is left-right or up-down symmetric (and not a single cell)."""
    def f(o, c):
        if o.size < 2:
            return False
        p = o.patch()
        return bool((p == p[:, ::-1]).all() or (p == p[::-1]).all())
    return f


@prim("p_multicolor", (), "P", "pred")
def p_multicolor():
    """Object has more than one colour."""
    return lambda o, c: o.ncolors() > 1


@prim("p_inside", (), "P", "pred")
def p_inside():
    """Object's bbox lies strictly inside another object's bbox."""
    def f(o, c):
        return any(q.r0 < o.r0 and q.r1 > o.r1 and q.c0 < o.c0 and q.c1 > o.c1 for q in c.objs if q is not o)
    return f


@prim("p_contains", (), "P", "pred")
def p_contains():
    """Another object's bbox lies strictly inside this object's bbox."""
    def f(o, c):
        return any(o.r0 < q.r0 and o.r1 > q.r1 and o.c0 < q.c0 and o.c1 > q.c1 for q in c.objs if q is not o)
    return f


def _ref_extreme(pred, tok, attr, fn):
    """Return f(ctx) -> (best, second_best, argbest idx) over objects satisfying pred, by attr with min/max fn."""
    def get(c):
        def mk():
            vals = sorted(((getattr(q, attr), q.idx) for q in c.objs if pred(q, c)), reverse=(fn is max))
            return vals
        return c.get(("ref", tok, attr), mk)
    return get


def _rel(attr_o, attr_r, cmp, sel):
    def mk(P):
        tok = next(_tok)
        get = _ref_extreme(P, tok, attr_r, sel)

        def f(o, c):
            vals = get(c)
            for v, i in vals:
                if i != o.idx:
                    return cmp(getattr(o, attr_o), v)
            return False
        return f
    return mk


PRIMS["p_above"] = Prim("p_above", ("P",), "P", _rel("r1", "r0", lambda a, b: a < b, min), "pred",
                        "Object lies entirely above every other object satisfying the reference predicate.")
PRIMS["p_below"] = Prim("p_below", ("P",), "P", _rel("r0", "r1", lambda a, b: a > b, max), "pred",
                        "Object lies entirely below every other object satisfying the reference predicate.")
PRIMS["p_leftof"] = Prim("p_leftof", ("P",), "P", _rel("c1", "c0", lambda a, b: a < b, min), "pred",
                         "Object lies entirely left of every other object satisfying the reference predicate.")
PRIMS["p_rightof"] = Prim("p_rightof", ("P",), "P", _rel("c0", "c1", lambda a, b: a > b, max), "pred",
                          "Object lies entirely right of every other object satisfying the reference predicate.")


@prim("p_adjacent", ("P",), "P", "pred")
def p_adjacent(P):
    """Object is 8-adjacent to another object satisfying the reference predicate."""
    tok = next(_tok)

    def f(o, c):
        refs = c.get(("adj", tok), lambda: {q.idx for q in c.objs if P(q, c)})
        return bool(c.neighbours(o) & refs)
    return f


@prim("p_hits", ("D",), "P", "pred")
def p_hits(d):
    """Another object lies ahead of this one in orthogonal direction d (overlapping row/column band)."""
    dr, dc = d

    def f(o, c):
        if dr and dc:
            return False
        for q in c.objs:
            if q is o:
                continue
            if dr:
                if q.c1 < o.c0 or q.c0 > o.c1:
                    continue
                if (dr < 0 and q.r1 < o.r0) or (dr > 0 and q.r0 > o.r1):
                    return True
            else:
                if q.r1 < o.r0 or q.r0 > o.r1:
                    continue
                if (dc < 0 and q.c1 < o.c0) or (dc > 0 and q.c0 > o.c1):
                    return True
        return False
    return f


@prim("p_not", ("P",), "P", "pred")
def p_not(P):
    """Negation."""
    return lambda o, c: not P(o, c)


@prim("p_and", ("P", "P"), "P", "pred")
def p_and(P, Q):
    """Conjunction."""
    return lambda o, c: P(o, c) and Q(o, c)


# ----------------------------------------------------------------------------------------------- actions


def _paint(out, rows, cols, colors):
    H, W = out.shape
    ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    if isinstance(colors, np.ndarray):
        out[rows[ok], cols[ok]] = colors[ok]
    else:
        out[rows[ok], cols[ok]] = colors


@prim("a_recolor", ("C",), "A", "action")
def a_recolor(col):
    """Recolour the selected objects to col."""
    def f(out, sel, c):
        if col < 0:
            raise EvalError("noop")
        for o in sel:
            out[o.rows, o.cols] = col
    return f


@prim("a_delete", (), "A", "action")
def a_delete():
    """Erase the selected objects (paint background)."""
    def f(out, sel, c):
        for o in sel:
            out[o.rows, o.cols] = c.bg
    return f


@prim("a_fill_bbox", ("C",), "A", "action")
def a_fill_bbox(col):
    """Fill the background cells of each selected object's bounding box with col."""
    def f(out, sel, c):
        for o in sel:
            sub = out[o.r0:o.r1 + 1, o.c0:o.c1 + 1]
            sub[sub == c.bg] = _oc(col, o)
    return f


@prim("a_outline", ("C",), "A", "action")
def a_outline(col):
    """Paint the background cells 8-adjacent to each selected object with col (a halo)."""
    def f(out, sel, c):
        H, W = out.shape
        for o in sel:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr or dc:
                        rr, cc = o.rows + dr, o.cols + dc
                        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                        rr, cc = rr[ok], cc[ok]
                        m = out[rr, cc] == c.bg
                        out[rr[m], cc[m]] = _oc(col, o)
    return f


@prim("a_fill_holes", ("C",), "A", "action")
def a_fill_holes(col):
    """Fill the enclosed interior (holes) of each selected object with col."""
    def f(out, sel, c):
        for o in sel:
            rr, cc = np.nonzero(o.holes())
            rr, cc = rr + o.r0, cc + o.c0
            m = out[rr, cc] == c.bg
            out[rr[m], cc[m]] = _oc(col, o)
    return f


def _order_along(sel, d):
    dr, dc = d
    return sorted(sel, key=lambda o: (-(dr * (o.r0 + o.r1) + dc * (o.c0 + o.c1)), o.idx))


@prim("a_move", ("D",), "A", "action")
def a_move(d):
    """Slide each selected object in direction d until it is blocked by a non-background cell or the border
    (objects nearest the destination move first)."""
    dr, dc = d

    def f(out, sel, c):
        H, W = out.shape
        for o in _order_along(sel, d):
            out[o.rows, o.cols] = c.bg
            k = 0
            while k < MAXS:
                rr, cc = o.rows + (k + 1) * dr, o.cols + (k + 1) * dc
                if rr.min() < 0 or cc.min() < 0 or rr.max() >= H or cc.max() >= W:
                    break
                if (out[rr, cc] != c.bg).any():
                    break
                k += 1
            out[o.rows + k * dr, o.cols + k * dc] = o.colors
    return f


@prim("a_move_border", ("D",), "A", "action")
def a_move_border(d):
    """Translate each selected object in direction d until it touches the grid border (ignoring obstacles)."""
    dr, dc = d

    def f(out, sel, c):
        H, W = out.shape
        for o in sel:
            out[o.rows, o.cols] = c.bg
        for o in sel:
            ks = []
            if dr:
                ks.append(H - 1 - o.r1 if dr > 0 else o.r0)
            if dc:
                ks.append(W - 1 - o.c1 if dc > 0 else o.c0)
            k = min(ks)
            out[o.rows + k * dr, o.cols + k * dc] = o.colors
    return f


@prim("a_move_by", ("D", "I"), "A", "action")
def a_move_by(d, k):
    """Translate each selected object k cells in direction d (cells leaving the grid are dropped)."""
    dr, dc = d

    def f(out, sel, c):
        for o in sel:
            out[o.rows, o.cols] = c.bg
        for o in sel:
            _paint(out, o.rows + k * dr, o.cols + k * dc, o.colors)
    return f


def _lead_cells(o, dr, dc):
    """Object cells whose neighbour in direction (dr, dc) is not part of the object."""
    m = o.mask()
    rr, cc = o.rows - o.r0, o.cols - o.c0
    nr, nc = rr + dr, cc + dc
    inside = (nr >= 0) & (nr < m.shape[0]) & (nc >= 0) & (nc < m.shape[1])
    blocked = np.zeros(len(rr), dtype=bool)
    blocked[inside] = m[nr[inside], nc[inside]]
    return np.nonzero(~blocked)[0]


def _rays(out, sel, bgc, d, col, through):
    dr, dc = d
    H, W = out.shape
    for o in sel:
        for i in _lead_cells(o, dr, dc):
            r, cl = int(o.rows[i]) + dr, int(o.cols[i]) + dc
            v = int(o.colors[i]) if (col is None or col < 0) else col
            while 0 <= r < H and 0 <= cl < W:
                if out[r, cl] != bgc:
                    if not through:
                        break
                else:
                    out[r, cl] = v
                r += dr
                cl += dc


@prim("a_ray", ("D",), "A", "action")
def a_ray(d):
    """From each leading cell of the object, draw a ray in direction d in the cell's colour until the border or the
    first non-background cell."""
    return lambda out, sel, c: _rays(out, sel, c.bg, d, None, False)


@prim("a_ray_c", ("D", "C"), "A", "action")
def a_ray_c(d, col):
    """As a_ray but the ray has colour col."""
    return lambda out, sel, c: _rays(out, sel, c.bg, d, col, False)


@prim("a_ray_thru", ("D",), "A", "action")
def a_ray_thru(d):
    """Ray in direction d to the border, painting only background cells (passes behind obstacles)."""
    return lambda out, sel, c: _rays(out, sel, c.bg, d, None, True)


@prim("a_mirror_lr", (), "A", "action")
def a_mirror_lr():
    """Mirror each selected object left-right in place (within its bbox)."""
    def f(out, sel, c):
        for o in sel:
            out[o.rows, o.cols] = c.bg
        for o in sel:
            out[o.rows, o.c0 + o.c1 - o.cols] = o.colors
    return f


@prim("a_mirror_ud", (), "A", "action")
def a_mirror_ud():
    """Mirror each selected object up-down in place (within its bbox)."""
    def f(out, sel, c):
        for o in sel:
            out[o.rows, o.cols] = c.bg
        for o in sel:
            out[o.r0 + o.r1 - o.rows, o.cols] = o.colors
    return f


@prim("a_copy", ("D",), "A", "action")
def a_copy(d):
    """Paint a copy of each selected object directly next to it in direction d (shifted by its height/width)."""
    dr, dc = d

    def f(out, sel, c):
        for o in sel:
            _paint(out, o.rows + dr * o.h, o.cols + dc * o.w, o.colors)
    return f


@prim("a_reflect", ("D",), "A", "action")
def a_reflect(d):
    """Paint the mirror image of each selected object next to it in direction d (reflection across its edge)."""
    dr, dc = d

    def f(out, sel, c):
        for o in sel:
            rows = (2 * o.r1 + 1 - o.rows) if dr > 0 else (2 * o.r0 - 1 - o.rows) if dr < 0 else o.rows
            cols = (2 * o.c1 + 1 - o.cols) if dc > 0 else (2 * o.c0 - 1 - o.cols) if dc < 0 else o.cols
            _paint(out, rows, cols, o.colors)
    return f


@prim("a_hline", ("C",), "A", "action")
def a_hline(col):
    """Paint the background cells of every row the object spans with col."""
    def f(out, sel, c):
        for o in sel:
            sub = out[o.r0:o.r1 + 1]
            sub[sub == c.bg] = _oc(col, o)
    return f


@prim("a_vline", ("C",), "A", "action")
def a_vline(col):
    """Paint the background cells of every column the object spans with col."""
    def f(out, sel, c):
        for o in sel:
            sub = out[:, o.c0:o.c1 + 1]
            sub[sub == c.bg] = _oc(col, o)
    return f


@prim("a_grow", (), "A", "action")
def a_grow():
    """Grow each selected object by one cell in the 4 orthogonal directions (background cells only, own colours)."""
    def f(out, sel, c):
        H, W = out.shape
        for o in sel:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = o.rows + dr, o.cols + dc
                ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                rr, cc, cols = rr[ok], cc[ok], o.colors[ok]
                m = out[rr, cc] == c.bg
                out[rr[m], cc[m]] = cols[m]
    return f


@prim("a_center", ("C",), "A", "action")
def a_center(col):
    """Paint the centre cell(s) of each selected object's bounding box (1 or 2 per axis) with col."""
    def f(out, sel, c):
        for o in sel:
            rs = sorted({(o.r0 + o.r1) // 2, (o.r0 + o.r1 + 1) // 2})
            cs = sorted({(o.c0 + o.c1) // 2, (o.c0 + o.c1 + 1) // 2})
            for r in rs:
                for cc in cs:
                    out[r, cc] = _oc(col, o)
    return f


# ----------------------------------------------------------------------------------------------- registry utils

BASE_NAMES = tuple(PRIMS)

# Innate prior (log-weights, nats; default 0): a generic "simple things first" prior shared by every condition,
# learned weights replace it once experience exists. It only expresses that the input grid is the usual argument,
# that colour literals are common, that the object combinator is the main workhorse, that orthogonal directions are
# more common than diagonal ones, and that auxiliary channels (counting, object extraction) are rarer.
INNATE_LOGW = {
    "x": 3.0, "LIT": 1.0, "apply": 1.0, "keep": 0.5, "p_true": 1.0, "obj_color": -2.0, "count_sel": -3.0,
    "the_obj": 0.0, "d_ul": -1.0, "d_ur": -1.0, "d_dl": -1.0, "d_dr": -1.0, "p_and": -1.0, "bar": -2.0,
}


def by_type() -> dict[str, list[str]]:
    d: dict[str, list[str]] = {t: [] for t in TYPES}
    for n, p in PRIMS.items():
        d[p.ret].append(n)
    return d


def is_color_lit(name: str) -> bool:
    return len(name) == 2 and name[0] == "c" and name[1].isdigit()
