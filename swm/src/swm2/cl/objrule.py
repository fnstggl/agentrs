"""Object-rule layer: a SHARED typed interface so that pieces learned from different tasks recombine.

ConceptARC-style rules are mostly "for each object with property P, do A" or "output the object with property P".
A library of whole grid->grid stages welds P and A together, so a new task needing a known P with a known A is out
of reach. Here P and A are separate library entries over one object format, and two generic combinators compose
them. Composition search over (segmenter x predicate x action) then covers |P| x |A| rules from |P| + |A| learned
pieces: coverage can grow faster than the library.

Interface (stated to the model, used by the search):
    object     = list of (row, col, colour) tuples
    objects    : def f(grid, **params) -> list of objects                      (segmentation)
    predicate  : def f(obj, objs, grid, **params) -> bool                      (property, may be relative)
    action     : def f(grid, obj, objs, **params) -> NEW grid                  (acts on one object)
    apply_rule(grid, objects_fn, predicate_fn, action_fn, op={}, pp={}, ap={}, negate=False)
    select_crop(grid, objects_fn, predicate_fn, op={}, pp={}, negate=False)   -> crop of the one selected object
The segmenters below are architecture (generic perception, present at zero experience); predicates and actions are
learned.
"""
from __future__ import annotations

import json
import time
from typing import Any

from swm2.carc.sandbox import run_programs

from .library import Library

COMBINATORS = r'''
def apply_rule(grid, objects_fn, predicate_fn, action_fn, op=None, pp=None, ap=None, negate=False):
    objs = objects_fn(grid, **(op or {}))
    out = [r[:] for r in grid]
    for o in objs:
        if bool(predicate_fn(o, objs, grid, **(pp or {}))) != bool(negate):
            out = action_fn(out, o, objs, **(ap or {}))
    return out


def select_crop(grid, objects_fn, predicate_fn, op=None, pp=None, negate=False):
    objs = objects_fn(grid, **(op or {}))
    sel = [o for o in objs if bool(predicate_fn(o, objs, grid, **(pp or {}))) != bool(negate)]
    if len(sel) != 1:
        raise ValueError("selection is not one object")
    rs = [r for r, _, _ in sel[0]]
    cs = [c for _, c, _ in sel[0]]
    return [row[min(cs):max(cs) + 1] for row in grid[min(rs):max(rs) + 1]]
'''

BASE_OBJECTS = [
    {"name": "objects_by_colour_4", "kind": "objects", "doc": "4-connected groups of one non-background colour",
     "domain": {}, "code": '''def objects_by_colour_4(grid, diag=False):
    h, w = len(grid), len(grid[0])
    bg = max(range(10), key=lambda c: sum(r.count(c) for r in grid))
    seen = set()
    out = []
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
    for i in range(h):
        for j in range(w):
            if grid[i][j] != bg and (i, j) not in seen:
                col = grid[i][j]
                st, cells = [(i, j)], []
                seen.add((i, j))
                while st:
                    a, b = st.pop()
                    cells.append((a, b, col))
                    for da, db in steps:
                        x, y = a + da, b + db
                        if 0 <= x < h and 0 <= y < w and (x, y) not in seen and grid[x][y] == col:
                            seen.add((x, y))
                            st.append((x, y))
                out.append(sorted(cells))
    return out'''},
    {"name": "objects_by_colour_8", "kind": "objects", "doc": "8-connected groups of one non-background colour",
     "domain": {}, "code": '''def objects_by_colour_8(grid):
    return objects_by_colour_4(grid, diag=True)'''},
    {"name": "objects_multicolour", "kind": "objects", "doc": "8-connected groups of non-background cells, any colours",
     "domain": {}, "code": '''def objects_multicolour(grid):
    h, w = len(grid), len(grid[0])
    bg = max(range(10), key=lambda c: sum(r.count(c) for r in grid))
    seen = set()
    out = []
    for i in range(h):
        for j in range(w):
            if grid[i][j] != bg and (i, j) not in seen:
                st, cells = [(i, j)], []
                seen.add((i, j))
                while st:
                    a, b = st.pop()
                    cells.append((a, b, grid[a][b]))
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            x, y = a + da, b + db
                            if 0 <= x < h and 0 <= y < w and (x, y) not in seen and grid[x][y] != bg:
                                seen.add((x, y))
                                st.append((x, y))
                out.append(sorted(cells))
    return out'''},
]


def base_library() -> Library:
    """The architecture's generic segmenters (no experience). Added to every agent's library at creation."""
    from .learn import _sig
    lib = Library()
    for e in BASE_OBJECTS:
        lib.admit({**e, "sig": _sig(e, lib.source())}, origin="base", step=0)
    for n in lib.entries:
        lib.entries[n]["deps"] = lib.deps_of(lib.entries[n]["code"], n)
    return lib


RULE_SEARCH = r'''
import json as _json
_EX = __EX__
_SEG = [__SEG__]
_SEGD = __SEGD__
_PRED = [__PRED__]
_PREDD = __PREDD__
_ACT = [__ACT__]
_ACTD = __ACTD__
_MAXSOL = 3

def _diff(x, y):
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        return None
    return {(r, c): y[r][c] for r in range(len(y)) for c in range(len(y[0])) if x[r][c] != y[r][c]}

def _effect(x, g):
    if not isinstance(g, list) or len(g) != len(x) or not g or len(g[0]) != len(x[0]):
        return None
    return {(r, c): g[r][c] for r in range(len(x)) for c in range(len(x[0])) if g[r][c] != x[r][c]}

def _search():
    sols = []
    diffs = [_diff(x, y) for x, y in _EX]
    same_shape = all(d is not None for d in diffs)
    for si, seg in enumerate(_SEG):
        for spi, sp in enumerate(_SEGD[si]):
            try:
                objs = [seg([r[:] for r in x], **sp) for x, _ in _EX]
            except Exception:
                continue
            if not all(objs) or max(len(o) for o in objs) > 30:
                continue
            sels = []
            for pi, pred in enumerate(_PRED):
                for ppi, pp in enumerate(_PREDD[pi]):
                    try:
                        s = [frozenset(k for k, o in enumerate(os) if pred(o, os, x, **pp)) for os, (x, _) in zip(objs, _EX)]
                    except Exception:
                        continue
                    sels.append((pi, ppi, s, False))
                    sels.append((pi, ppi, [frozenset(range(len(os))) - t for os, t in zip(objs, s)], True))
            if same_shape:
                for ai, act in enumerate(_ACT):
                    for api, ap in enumerate(_ACTD[ai]):
                        effs = []
                        ok = True
                        for os, (x, _) in zip(objs, _EX):
                            row = []
                            for o in os:
                                try:
                                    row.append(_effect(x, act([r[:] for r in x], o, os, **ap)))
                                except Exception:
                                    row.append(None)
                            effs.append(row)
                        for pi, ppi, s, neg in sels:
                            good = True
                            for d, row, t in zip(diffs, effs, s):
                                if not t:
                                    good = False
                                    break
                                m = {}
                                for k in sorted(t):
                                    e = row[k]
                                    if e is None:
                                        good = False
                                        break
                                    m.update(e)
                                if not good or m != d:
                                    good = False
                                    break
                            if good:
                                sols.append(("rule", si, spi, pi, ppi, ai, api, neg))
                                if len(sols) >= _MAXSOL:
                                    return sols
            else:
                for pi, ppi, s, neg in sels:
                    good = True
                    for os, t, (x, y) in zip(objs, s, _EX):
                        if len(t) != 1:
                            good = False
                            break
                        o = os[next(iter(t))]
                        rs = [r for r, _, _ in o]
                        cs = [c for _, c, _ in o]
                        if [row[min(cs):max(cs) + 1] for row in x[min(rs):max(rs) + 1]] != y:
                            good = False
                            break
                    if good:
                        sols.append(("crop", si, spi, pi, ppi, -1, -1, neg))
                        if len(sols) >= _MAXSOL:
                            return sols
    return sols

_SOLS = _search()

def transform(arg):
    k = arg["k"]
    if k >= len(_SOLS):
        raise ValueError("no solution")
    kind, si, spi, pi, ppi, ai, api, neg = _SOLS[k]
    if arg.get("path"):
        return [[1 if kind == "rule" else 0, si, spi // 10, spi % 10, pi // 10, pi % 10, ppi // 100, ppi // 10 % 10, ppi % 10,
                 max(ai, 0) // 10, max(ai, 0) % 10, max(api, 0) // 100, max(api, 0) // 10 % 10, max(api, 0) % 10, 1 if neg else 0]]
    g = arg["grid"]
    if kind == "rule":
        return apply_rule(g, _SEG[si], _PRED[pi], _ACT[ai], _SEGD[si][spi], _PREDD[pi][ppi], _ACTD[ai][api], neg)
    return select_crop(g, _SEG[si], _PRED[pi], _SEGD[si][spi], _PREDD[pi][ppi], neg)
'''


def rule_search(lib: Library, order: list[str], pairs: list[list[Any]], tests: list[Any], *, max_pred: int = 40,
                max_act: int = 30, time_s: float = 30.0) -> dict[str, Any]:
    """Model-free search over apply_rule / select_crop compositions of the library's typed entries."""
    from .solve import _expand
    seg = [n for n in order if lib.entries[n]["kind"] == "objects"][:6]
    pred = [n for n in order if lib.entries[n]["kind"] == "predicate"][:max_pred]
    act = [n for n in order if lib.entries[n]["kind"] == "action"][:max_act]
    if not seg or not pred:
        return {"found": False, "sols": [], "wall": 0.0}
    colours = sorted({c for p in pairs for g in p for r in g for c in r} | {c for t in tests for r in t for c in r})
    dom = lambda n: _expand(lib.entries[n].get("domain") or {}, colours)[:60]  # noqa: E731
    segd, predd, actd = [dom(n) for n in seg], [dom(n) for n in pred], [dom(n) for n in act]
    src = (lib.source(seg + pred + act) + "\n\n" + COMBINATORS + "\n\n" +
           RULE_SEARCH.replace("__EX__", json.dumps(pairs)).replace("__SEG__", ", ".join(seg))
           .replace("__SEGD__", json.dumps(segd)).replace("__PRED__", ", ".join(pred))
           .replace("__PREDD__", json.dumps(predd)).replace("__ACT__", ", ".join(act) if act else "")
           .replace("__ACTD__", json.dumps(actd)))
    args = []
    for k in range(3):
        args.append({"k": k, "path": 1})
        args += [{"k": k, "grid": t} for t in tests] + [{"k": k, "grid": x} for x, _ in pairs]
    t0 = time.time()
    res = run_programs([src], args, wall_s=time_s * 2 + 15, call_s=time_s, mem_mb=256)[0]
    per = 1 + len(tests) + len(pairs)
    sols = []
    for k in range(3):
        chunk = res[k * per:(k + 1) * per]
        if any(e is not None for _, e in chunk):
            continue
        v = chunk[0][0][0]
        kind = "rule" if v[0] == 1 else "crop"
        si, spi, pi = v[1], v[2] * 10 + v[3], v[4] * 10 + v[5]
        ppi, ai, api, neg = v[6] * 100 + v[7] * 10 + v[8], v[9] * 10 + v[10], v[11] * 100 + v[12] * 10 + v[13], bool(v[14])
        outs = [g for g, _ in chunk[1:]]
        if outs[len(tests):] != [y for _, y in pairs]:
            continue
        step = {"kind": kind, "seg": seg[si], "sp": segd[si][spi], "pred": pred[pi], "pp": predd[pi][ppi], "neg": neg}
        if kind == "rule":
            step.update(act=act[ai], ap=actd[ai][api])
        sols.append({"rule": step, "test": outs[:len(tests)]})
    return {"found": bool(sols), "sols": sols, "wall": round(time.time() - t0, 1),
            "n": {"seg": len(seg), "pred": len(pred), "act": len(act)}}


def rule_program(step: dict[str, Any]) -> str:
    if step["kind"] == "rule":
        call = (f"apply_rule(grid, {step['seg']}, {step['pred']}, {step['act']}, {json.dumps(step['sp'])}, "
                f"{json.dumps(step['pp'])}, {json.dumps(step['ap'])}, {step['neg']})")
    else:
        call = f"select_crop(grid, {step['seg']}, {step['pred']}, {json.dumps(step['sp'])}, {json.dumps(step['pp'])}, {step['neg']})"
    return f"def transform(grid):\n    return {call}\n"


__all__ = ["COMBINATORS", "BASE_OBJECTS", "base_library", "rule_search", "rule_program"]
