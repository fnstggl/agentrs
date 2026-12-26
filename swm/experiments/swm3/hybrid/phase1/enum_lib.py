"""Uncapped, sandboxed enumeration of a part library on one task ($0).

For a task's MAIN demonstrations and a library subset (segmenters, predicates with parameter domains, actions with
parameter domains) it returns, without the caps of decompose.PROBE (6 matches) and ACT (first action):
  - every (segmenter, predicate, params, negation) whose selection equals the changed-object set on every demo
    (exactly PROBE's test, decompose.py:31-57), with its selection result on each ALTERNATIVE demo set;
  - optionally every (match, action, params) whose apply_rule reproduces every demo output (ACT's test), with its
    result on each alternative set and a hash of its output on each TEST INPUT (test outputs never enter the
    sandbox: correctness is decided on the host by comparing hashes);
  - optionally every (segmenter, action, params) that reproduces every output when applied to EXACTLY the changed
    objects (an oracle selection: isolates the action from the predicate).
All generated code (library parts) runs only inside swm2.carc.sandbox.run_programs.
"""
from __future__ import annotations

import ast
import json
import time

from p1common import run_programs

from swm2.cl.library import Library
from swm2.cl.objrule import COMBINATORS
from swm2.cl.solve import _expand

DRV = r'''
_EX = __EX__
_ALTS = __ALTS__
_TESTS = __TESTS__
_SEG = [__SEG__]
_PRED = [__PRED__]
_PD = __PD__
_ACT = [__ACT__]
_AD = __AD__
_MODE = __MODE__
_MAXM, _MAXR = __MAXM__, __MAXR__

def _h(v):
    s = str(v)
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % 1000000007
    return [int(d) for d in str(h).zfill(10)]

def _changed(x, y, objs):
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        return None
    return frozenset(i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o))

def _tg(seg, ex):
    OB = [seg([r[:] for r in x]) for x, _ in ex]
    return OB, [_changed(x, y, o) for (x, y), o in zip(ex, OB)]

def _selok(seg, pred, pp, neg, ex):
    try:
        OB, tgt = _tg(seg, ex)
        if any(t is None for t in tgt):
            return 0
        sel = [frozenset(i for i, ob in enumerate(o) if bool(pred(ob, o, x, **pp)) != neg) for (x, _), o in zip(ex, OB)]
        return 1 if sel == tgt else 0
    except Exception:
        return 0

def _ruleok(seg, pred, pp, neg, act, ap, ex):
    try:
        return 1 if all(apply_rule([r[:] for r in x], seg, pred, act, {}, pp, ap, neg) == y for x, y in ex) else 0
    except Exception:
        return 0

def _apply_sel(x, objs, sel, act, ap):
    out = [r[:] for r in x]
    for i, o in enumerate(objs):
        if i in sel:
            out = act(out, o, objs, **ap)
    return out

def _oracleok(seg, act, ap, ex):
    try:
        OB, tgt = _tg(seg, ex)
        if any(t is None for t in tgt):
            return 0
        return 1 if all(_apply_sel(x, o, t, act, ap) == y for (x, y), o, t in zip(ex, OB, tgt)) else 0
    except Exception:
        return 0

def _d3(n):
    return [n // 100 % 10, n // 10 % 10, n % 10]

def _d4(n):
    return [n // 1000 % 10, n // 100 % 10, n // 10 % 10, n % 10]

def _run():
    R = []
    nm = nr = no = 0
    trunc = 0
    for si, seg in enumerate(_SEG):
        try:
            OB, tgt = _tg(seg, _EX)
        except Exception:
            continue
        if any(t is None for t in tgt) or not any(tgt) or all(len(t) == len(o) for t, o in zip(tgt, OB)):
            continue
        if "oracle" in _MODE:
            for ai, act in enumerate(_ACT):
                for api, ap in enumerate(_AD[ai]):
                    try:
                        ok = all(_apply_sel(x, o, t, act, ap) == y for (x, y), o, t in zip(_EX, OB, tgt))
                    except Exception:
                        ok = False
                    if ok:
                        no += 1
                        R.append([2, si // 10, si % 10] + _d3(ai) + _d3(api) + [_oracleok(seg, act, ap, a) for a in _ALTS])
        if "match" not in _MODE and "rule" not in _MODE:
            continue
        for pi, pred in enumerate(_PRED):
            for ppi, pp in enumerate(_PD[pi]):
                try:
                    sel = [frozenset(i for i, ob in enumerate(o) if pred(ob, o, x, **pp)) for (x, _), o in zip(_EX, OB)]
                except Exception:
                    continue
                if sel == tgt:
                    neg = False
                elif [frozenset(range(len(o))) - s for s, o in zip(sel, OB)] == tgt:
                    neg = True
                else:
                    continue
                nm += 1
                if nm > _MAXM:
                    trunc = 1
                    continue
                R.append([0, si // 10, si % 10] + _d3(pi) + _d3(ppi) + [1 if neg else 0] + [_selok(seg, pred, pp, neg, a) for a in _ALTS])
                if "rule" not in _MODE:
                    continue
                for ai, act in enumerate(_ACT):
                    for api, ap in enumerate(_AD[ai]):
                        try:
                            ok = all(apply_rule([r[:] for r in x], seg, pred, act, {}, pp, ap, neg) == y for x, y in _EX)
                        except Exception:
                            ok = False
                        if not ok:
                            continue
                        nr += 1
                        if nr > _MAXR:
                            trunc = 1
                            continue
                        hs = []
                        for t in _TESTS:
                            try:
                                hs += _h(apply_rule([r[:] for r in t], seg, pred, act, {}, pp, ap, neg))
                            except Exception as e:
                                hs += _h("E" + type(e).__name__)
                        R.append([1, si // 10, si % 10] + _d3(pi) + _d3(ppi) + [1 if neg else 0] + _d3(ai) + _d3(api)
                                 + [_ruleok(seg, pred, pp, neg, act, ap, a) for a in _ALTS])
                        for k in range(0, len(hs), 29):
                            ch = hs[k:k + 29]
                            R.append([5] + ch + [8] * (29 - len(ch)))
    head = [3] + _d4(nm) + _d4(nr) + _d4(no) + [trunc]
    return [head] + R

_R = _run()

def transform(arg):
    p = arg["p"]
    rows = _R[p * 30:(p + 1) * 30]
    if not rows:
        return [[9] * 30]
    return [r + [8] * (30 - len(r)) for r in rows]
'''


def lift_literals(code: str, name: str, max_params: int = 2) -> tuple[str, dict] | None:
    """Anti-unification by literal lifting: int literals 1..9 inside comparisons, or written into a grid cell
    (``g[r][c] = 3``), become keyword parameters (one per distinct value, default = the original value).
    -> (new code, domain) or None if nothing to lift."""
    t = ast.parse(code)
    fn = next((n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if fn is None:
        return None
    vals: dict[int, str] = {}

    class L(ast.NodeTransformer):
        def visit_Compare(self, node):
            self.generic_visit(node)
            node.left = self._lift(node.left)
            node.comparators = [self._lift(c) for c in node.comparators]
            return node

        def visit_Assign(self, node):
            self.generic_visit(node)
            if any(isinstance(t_, ast.Subscript) for t_ in node.targets):
                node.value = self._lift(node.value)
            return node

        def _lift(self, n):
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and 1 <= n.value <= 9:
                if n.value not in vals and len(vals) >= max_params:
                    return n
                vals.setdefault(n.value, f"_k{n.value}")
                return ast.copy_location(ast.Name(id=vals[n.value], ctx=ast.Load()), n)
            if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
                n.elts = [self._lift(e) for e in n.elts]
            return n
    fn2 = L().visit(fn)
    if not vals:
        return None
    for v, p in sorted(vals.items()):
        fn2.args.kwonlyargs.append(ast.arg(arg=p))
        fn2.args.kw_defaults.append(ast.Constant(value=v))
    ast.fix_missing_locations(t)
    return ast.unparse(t), {p: "colour" for p in vals.values()}


def lifted_library(entries: list[dict], max_params: int = 2) -> tuple[list[dict], dict]:
    out, rep = [], {"lifted": 0, "unlifted": 0}
    for e in entries:
        e = dict(e)
        if e["kind"] in ("predicate", "action"):
            lt = lift_literals(e["code"], e["name"], max_params)
            if lt:
                e["code"], e["domain"] = lt
                rep["lifted"] += 1
            else:
                rep["unlifted"] += 1
        out.append(e)
    return out, rep


def enumerate_task(entries: list[dict], pairs: list, *, alts: list | None = None, tests: list | None = None,
                   mode: str = "match", preds: list[str] | None = None, acts: list[str] | None = None,
                   maxm: int = 400, maxr: int = 400, pdom: int = 40, adom: int = 60, call_s: float = 240.0,
                   max_pages: int = 200, segs: list[str] | None = None) -> dict:
    lib = Library([dict(e) for e in entries])
    segs = segs if segs is not None else [n for n, e in lib.entries.items() if e["kind"] == "objects"]
    preds = preds if preds is not None else [n for n, e in lib.entries.items() if e["kind"] == "predicate"]
    acts = acts if acts is not None else [n for n, e in lib.entries.items() if e["kind"] == "action"]
    colours = sorted({c for p in pairs for g in p for r in g for c in r})
    pd = [_expand(lib.entries[n].get("domain") or {}, colours)[:pdom] for n in preds]
    ad = [_expand(lib.entries[n].get("domain") or {}, colours)[:adom] for n in acts]
    src = (lib.source(segs + preds + acts) + "\n\n" + COMBINATORS + "\n\n" +
           DRV.replace("__EX__", json.dumps(pairs)).replace("__ALTS__", json.dumps(alts or []))
           .replace("__TESTS__", json.dumps(tests or [])).replace("__SEG__", ", ".join(segs))
           .replace("__PRED__", ", ".join(preds)).replace("__PD__", json.dumps(pd))
           .replace("__ACT__", ", ".join(acts)).replace("__AD__", json.dumps(ad))
           .replace("__MODE__", json.dumps(mode)).replace("__MAXM__", str(maxm)).replace("__MAXR__", str(maxr)))
    t0 = time.time()
    res = run_programs([src], [{"p": p} for p in range(max_pages)], wall_s=call_s + 60, call_s=call_s, mem_mb=384)[0]
    wall = time.time() - t0
    err = res[0][1] if res and res[0][1] is not None else None
    if err is not None:
        return {"error": err, "wall": wall}
    rows = []
    for g, e in res:
        if e is not None:
            return {"error": "page: " + str(e)[:200], "wall": wall}
        if g == [[9] * 30]:
            break
        rows += g
    else:
        return {"error": f"more than {max_pages} pages", "wall": wall}
    head = rows[0]
    out = {"n_match": int("".join(map(str, head[1:5]))), "n_rule": int("".join(map(str, head[5:9]))),
           "n_oracle": int("".join(map(str, head[9:13]))), "truncated": head[13], "matches": [], "rules": [],
           "oracle": [], "wall": round(wall, 1), "segs": segs, "preds": preds, "acts": acts, "pd": pd, "ad": ad}
    na = len(alts or [])
    nt = len(tests or [])
    i = 1
    d3 = lambda r, k: r[k] * 100 + r[k + 1] * 10 + r[k + 2]  # noqa: E731
    while i < len(rows):
        r = rows[i]
        if r[0] == 0:
            out["matches"].append({"seg": segs[r[1] * 10 + r[2]], "pred": preds[d3(r, 3)], "pp": pd[d3(r, 3)][d3(r, 6)],
                                   "ppi": d3(r, 6), "neg": bool(r[9]), "alt": r[10:10 + na]})
            i += 1
        elif r[0] == 1:
            rec = {"seg": segs[r[1] * 10 + r[2]], "pred": preds[d3(r, 3)], "pp": pd[d3(r, 3)][d3(r, 6)], "ppi": d3(r, 6),
                   "neg": bool(r[9]), "act": acts[d3(r, 10)], "ap": ad[d3(r, 10)][d3(r, 13)], "api": d3(r, 13),
                   "alt": r[16:16 + na]}
            i += 1
            digs = []
            while len(digs) < 10 * nt:
                rr = rows[i]
                digs += rr[1:][: 10 * nt - len(digs)]
                i += 1
            rec["test_hash"] = ["".join(map(str, digs[k * 10:(k + 1) * 10])) for k in range(nt)]
            out["rules"].append(rec)
        elif r[0] == 2:
            out["oracle"].append({"seg": segs[r[1] * 10 + r[2]], "act": acts[d3(r, 3)], "ap": ad[d3(r, 3)][d3(r, 6)], "alt": r[9:9 + na]})
            i += 1
        else:
            i += 1
    return out


def py_hash(v) -> str:
    s = str(v)
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % 1000000007
    return str(h).zfill(10)
