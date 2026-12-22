"""Sub-goals: what an input/output pair says about WHICH objects an effect was applied to.

An effect is a segmentation plus something done to selected objects (an action of the language, keeping, cropping, or a fitted copy
layout). Applying it to one object at a time shows, for every object of a demonstration, whether the output agrees. That
gives labels (acted on / not acted on / cannot tell) without knowing the selection rule. The rule itself is not derived here.

Engineering, shared by every learner that is compared. Only the pairs passed in are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ws.dsl import DIRS, PRIMS
from ..ws.grid import EvalError, segment
from .rules import SEGS
from .place import fit_stamp, stamp
from .substrate import LVal

MAX_OBJ = 60
_COL = ("a_recolor", "a_fill_bbox", "a_outline", "a_fill_holes", "a_hline", "a_vline", "a_center")
_DIR = ("a_move", "a_move_border", "a_ray", "a_ray_thru", "a_copy", "a_reflect")
_NIL = ("a_delete", "a_mirror_lr", "a_mirror_ud", "a_grow")


@dataclass
class Goal:
    """One effect that explains every given pair, with the labels of the objects of each pair."""
    seg: str
    kind: str                                   # apply | keep | crop | stamp
    arg: object                                 # action expression, or fitted places
    pos: list = field(default_factory=list)     # per pair: bit set of objects that must be selected
    neg: list = field(default_factory=list)     # per pair: bit set of objects that must not be selected


def actions(xs, ys) -> list:
    """Closed action expressions whose colours occur in what the outputs add."""
    new = sorted(set().union(*(set(y[x != y].tolist()) if x.shape == y.shape else set() for x, y in zip(xs, ys))))
    cols = [f"c{c}" for c in new] + ["c_own"]
    out = [(a,) for a in _NIL] + [(a, (c,)) for a in _COL for c in cols]
    for a in _DIR:
        out += [(a, (f"d_{d}",)) for d in DIRS]
    out += [("a_move_by", (f"d_{d}",), (f"i{k}",)) for d in DIRS for k in (1, 2, 3)]
    return out + [("a_ray_c", (f"d_{d}",), (c,)) for d in DIRS for c in cols]


def act_fn(e):
    return PRIMS[e[0]].fn(*[PRIMS[a[0]].fn() for a in e[1:]])


def _bits(idx) -> int:
    return sum(1 << i for i in idx)


def _label_apply(x, y, ctx, act):
    """(must be selected, must not be selected) or None if no selection of objects explains the pair."""
    if x.shape != y.shape:
        return None
    d, cov, pos, neg = x != y, np.zeros(x.shape, dtype=bool), [], []
    for i, o in enumerate(ctx.objs):
        out = x.copy()
        try:
            act(out, [o], ctx)
        except (EvalError, IndexError, ValueError):
            neg.append(i)
            continue
        ch = out != x
        if not ch.any():
            continue                             # the action would do nothing: this pair cannot tell
        if (out[ch] == y[ch]).all():
            pos.append(i)
            cov |= ch
        else:
            neg.append(i)
    if not pos or (d & ~cov).any():
        return None
    out = x.copy()
    try:
        act(out, [ctx.objs[i] for i in pos], ctx)
    except (EvalError, IndexError, ValueError):
        return None
    return (_bits(pos), _bits(neg)) if (out == y).all() else None


def _label_keep(x, y, ctx):
    if x.shape != y.shape:
        return None
    pos, neg, out = [], [], np.full_like(x, ctx.bg)
    for i, o in enumerate(ctx.objs):
        v = y[o.rows, o.cols]
        if (v == o.colors).all():
            pos.append(i)
            out[o.rows, o.cols] = o.colors
        elif (v == ctx.bg).all():
            neg.append(i)
        else:
            return None
    return (_bits(pos), _bits(neg)) if pos and neg and (out == y).all() else None


def _label_crop(x, y, ctx):
    """Exactly one object whose bounding box is the output."""
    if y.shape[0] > x.shape[0] or y.shape[1] > x.shape[1] or x.shape == y.shape:
        return None
    pos = [i for i, o in enumerate(ctx.objs) if (o.h, o.w) == y.shape and (x[o.r0:o.r1 + 1, o.c0:o.c1 + 1] == y).all()]
    return (_bits(pos), _bits(i for i in range(len(ctx.objs)) if i not in pos)) if len(pos) == 1 else None


def _label_stamp(x, y, ctx, q):
    if x.shape != y.shape:
        return None
    d, cov, pos, neg = x != y, np.zeros(x.shape, dtype=bool), [], []
    for i, o in enumerate(ctx.objs):
        try:
            out = stamp(LVal(x, ctx.bg, [o]), q)
        except EvalError:
            neg.append(i)
            continue
        ch = out != x
        if not ch.any():
            continue
        if (out[ch] == y[ch]).all():
            pos.append(i)
            cov |= ch
        else:
            neg.append(i)
    return (_bits(pos), _bits(neg)) if pos and not (d & ~cov).any() else None


def label(goal: Goal, x, y):
    """Labels of one further pair under a known effect, or None if the effect does not explain it."""
    ctx = segment(x, goal.seg)
    if not ctx.objs or len(ctx.objs) > MAX_OBJ:
        return None
    if goal.kind == "apply":
        return _label_apply(x, y, ctx, act_fn(goal.arg))
    return _label_keep(x, y, ctx) if goal.kind == "keep" else _label_crop(x, y, ctx) if goal.kind == "crop" else _label_stamp(x, y, ctx, goal.arg)


def goals(xs, ys) -> tuple:
    """(effects that explain every pair, number of effects tried). Each tried effect is one evaluation for the budget."""
    pairs, tried, out = list(zip(xs, ys)), 0, []
    same = all(x.shape == y.shape for x, y in pairs)
    if any(x.shape == y.shape and (x == y).all() for x, y in pairs):
        return [], 0
    if same:
        cand = [("keep", None)] + [("apply", a) for a in actions(xs, ys)]
        Q, checks = fit_stamp(xs, ys)
        cand += [("stamp", q) for q in Q]
        tried += checks
    else:
        cand = [("crop", None)]
    for seg in SEGS:
        if any(not segment(x, seg).objs or len(segment(x, seg).objs) > MAX_OBJ for x in xs):
            continue
        for kind, arg in cand:
            if kind == "stamp" and seg == "px":
                continue
            tried += 1
            g = Goal(seg, kind, arg)
            for x, y in pairs:
                l = label(g, x, y)
                if l is None:
                    break
                g.pos.append(l[0])
                g.neg.append(l[1])
            else:
                out.append(g)
    return out, tried
