"""Program templates: every verified program the agent wrote becomes a reusable PARAMETERISED program.

Hypothesis (T1): within-concept and cross-concept tasks often share a program's structure and differ in constants
(colours). Lifting a stored program's colour literals into parameters, and re-fitting them on a new task's
demonstrations by search (sandboxed, no model call), turns past solutions into zero-call answers for new tasks.

Precision (T2): a fitted template is accepted only if it passes leave-one-demo-out: refitted on every subset that
leaves one demonstration out, the learner's choice predicts the held-out demonstration. A chance fit of a large
hypothesis set to 2-4 demonstrations rarely survives this; it needs no trust history and no labels.
"""
from __future__ import annotations

import ast
import json
import time
from typing import Any

from swm2.carc.sandbox import run_programs


def lift(program: str, colours: set[int]) -> tuple[str, list[int]] | None:
    """Replace int literals that are colours of the program's own task (1-9) by parameters __p0, __p1, ...
    Returns (factory source body, original values) or None if the program does not parse."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return None
    vals: list[int] = []

    class T(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> Any:
            v = node.value
            if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 9 and v in colours:
                if v not in vals:
                    vals.append(v)
                return ast.copy_location(ast.Name(id=f"__p{vals.index(v)}", ctx=ast.Load()), node)
            return node
    tree = T().visit(tree)
    ast.fix_missing_locations(tree)
    try:
        src = ast.unparse(tree)
    except Exception:
        return None
    return src, vals


SEARCH = r'''
import itertools, signal, json
_EX = __EX__
_TESTS = __TESTS__
_TPL = __TPL__
_CAND = __CAND__
class _Slow(Exception):
    pass
def _alarm(*a):
    raise _Slow()
signal.signal(signal.SIGALRM, _alarm)

def _make(src, nparams):
    ns = {}
    args = ", ".join(f"__p{i}" for i in range(nparams))
    body = "\n".join("    " + ln for ln in src.splitlines())
    code = f"def _factory({args}):\n{body}\n    return transform\n"
    exec(code, ns)
    return ns["_factory"]

def _run(f, g):
    signal.setitimer(signal.ITIMER_REAL, 0.25)
    try:
        r = f([row[:] for row in g])
        if hasattr(r, "tolist"):
            r = r.tolist()
        return [list(map(int, row)) for row in r]
    except BaseException:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

def _search():
    out = []
    for ti, (src, orig) in enumerate(_TPL):
        try:
            fac = _make(src, len(orig))
        except BaseException:
            continue
        doms = [sorted(set(_CAND) | {v}) for v in orig]
        combos = list(itertools.product(*doms))[:300]
        fits = []
        for vals in combos:
            try:
                f = fac(*vals)
            except BaseException:
                continue
            if all(_run(f, x) == y for x, y in _EX):
                fits.append(list(vals))
                if len(fits) >= 6:
                    break
        if not fits:
            continue
        # leave-one-demo-out: refit on the other demos (first fit in the fixed order = the learner's choice)
        loo_ok = len(_EX) >= 2
        for j in range(len(_EX)):
            if not loo_ok:
                break
            rest = [p for k, p in enumerate(_EX) if k != j]
            choice = None
            for vals in combos:
                try:
                    f = fac(*vals)
                except BaseException:
                    continue
                if all(_run(f, x) == y for x, y in rest):
                    choice = f
                    break
            if choice is None or _run(choice, _EX[j][0]) != _EX[j][1]:
                loo_ok = False
        f = fac(*fits[0])
        test = [_run(f, t) for t in _TESTS]
        alts = []
        for v in fits[1:3]:
            g = fac(*v)
            alts.append([_run(g, t) for t in _TESTS])
        out.append({"t": ti, "vals": fits[0], "loo": loo_ok, "test": test, "alts": alts, "nfit": len(fits)})
    return out

_OUT = _search()
'''


def match(templates: list[dict[str, Any]], pairs: list[list[Any]], tests: list[Any], time_s: float = 90.0) -> list[dict[str, Any]]:
    """Fit every template to the task. -> one record per fitting template: values, leave-one-out pass, test outputs.
    Runs in the sandbox; results come back through a side channel (the module prints nothing)."""
    if not templates:
        return []
    cand = sorted({c for p in pairs for g in p for r in g for c in r if c != 0})
    tpl = [[t["src"], t["vals"]] for t in templates]
    src = (SEARCH.replace("__EX__", json.dumps(pairs)).replace("__TESTS__", json.dumps(tests))
           .replace("__TPL__", json.dumps(tpl)).replace("__CAND__", json.dumps(cand)))
    # the result comes back in chunks encoded as valid grids (<= 30 x 30 cells of digits)
    src += r"""
_S = json.dumps(_OUT).encode()
def transform(arg):
    part = _S[arg["chunk"] * 290:(arg["chunk"] + 1) * 290]
    cells = [1 if part else 0] + [int(d) for d in f"{len(part):03d}"] + [int(d) for b in part for d in f"{b:03d}"]
    cells += [0] * (900 - len(cells))
    return [cells[r * 30:(r + 1) * 30] for r in range(30)]
"""
    t0 = time.time()
    res = run_programs([src], [{"chunk": i} for i in range(60)], wall_s=time_s + 30, call_s=time_s, mem_mb=384)[0]
    data = bytearray()
    for g, e in res:
        if e is not None or not g or g[0][0] == 0:
            break
        cells = [c for row in g for c in row]
        n = int("".join(map(str, cells[1:4])))
        digs = cells[4:4 + 3 * n]
        data += bytes(int("".join(map(str, digs[k:k + 3]))) for k in range(0, len(digs), 3))
    try:
        out = json.loads(data.decode()) if data else []
    except ValueError:
        out = []
    for o in out:
        o["src_key"] = templates[o["t"]]["key"]
    return out


def build(programs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """programs: [{key, program, colours}] -> templates [{key, src, vals}] (one per distinct lifted source)."""
    seen, out = set(), []
    for p in programs:
        lt = lift(p["program"], set(p["colours"]))
        if lt is None:
            continue
        src, vals = lt
        if src in seen or len(vals) > 4:
            continue
        seen.add(src)
        out.append({"key": p["key"], "src": src, "vals": vals})
    return out


__all__ = ["lift", "build", "match"]


# ------------------------------------------------------------------------------------------- typed structural templates
def lift_typed(program: str, lib: Any) -> tuple[str, list[dict[str, Any]]] | None:
    """Lift the SLOTS of a program written in the library's vocabulary: integer literals, string literals that are
    values of a keyword some library entry declares a domain for, and references to typed library entries
    (objects / predicate / action / stage). -> (source with slots __p<i>, slot descriptions)."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return None
    doms: dict[str, set] = {}
    for e in lib.entries.values():
        for k, v in (e.get("domain") or {}).items():
            if isinstance(v, list):
                doms.setdefault(k, set()).update(x for x in v if isinstance(x, (str, int)) and not isinstance(x, bool))
    slots: list[dict[str, Any]] = []
    typed = {n for n, e in lib.entries.items() if e["kind"] in ("objects", "predicate", "action", "stage") and not e.get("retired")}

    class T(ast.NodeTransformer):
        key_stack: list[str | None] = [None]

        def visit_keyword(self, node: ast.keyword) -> Any:
            self.key_stack.append(node.arg)
            node.value = self.visit(node.value)
            self.key_stack.pop()
            return node

        def visit_Dict(self, node: ast.Dict) -> Any:
            vals = []
            for k, v in zip(node.keys, node.values):
                kk = k.value if isinstance(k, ast.Constant) and isinstance(k.value, str) else None
                self.key_stack.append(kk)
                vals.append(self.visit(v))
                self.key_stack.pop()
            node.values = vals
            return node

        def _slot(self, node: ast.AST, desc: dict[str, Any]) -> ast.AST:
            slots.append(desc)
            return ast.copy_location(ast.Name(id=f"__p{len(slots) - 1}", ctx=ast.Load()), node)

        def visit_Constant(self, node: ast.Constant) -> Any:
            v, key = node.value, self.key_stack[-1]
            if isinstance(v, int) and not isinstance(v, bool) and -1 <= v <= 9:
                return self._slot(node, {"type": "int", "orig": v, "key": key})
            if isinstance(v, str) and key and key in doms and v in doms[key]:
                return self._slot(node, {"type": "str", "orig": v, "key": key, "cands": sorted(map(str, doms[key]))})
            return node

        def visit_Name(self, node: ast.Name) -> Any:
            if node.id in typed and isinstance(node.ctx, ast.Load):
                kind = lib.entries[node.id]["kind"]
                slots.append({"type": "fn", "orig": node.id, "kind": kind})
                return ast.copy_location(ast.parse(f"_LIB[__p{len(slots) - 1}]", mode="eval").body, node)
            return node
    tree = T().visit(tree)
    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree), slots
    except Exception:
        return None


def combos_for(slots: list[dict[str, Any]], colours: list[int], fn_rank: dict[str, list[str]], max_changes: int = 2,
               cap: int = 400) -> list[list[Any]]:
    """Assignments that change at most `max_changes` slots from the original, fewest changes first."""
    import itertools
    cands = []
    for s in slots:
        if s["type"] == "int":
            c = [s["orig"]] + [x for x in sorted(set(colours) | {-1, 0, 1, 2, 3}) if x != s["orig"]]
        elif s["type"] == "str":
            c = [s["orig"]] + [x for x in s["cands"] if x != s["orig"]]
        else:
            c = [s["orig"]] + [x for x in fn_rank.get(s["kind"], []) if x != s["orig"]][:6]
        cands.append(c)
    orig = [c[0] for c in cands]
    out = [orig]
    for k in range(1, max_changes + 1):
        for idx in itertools.combinations(range(len(cands)), k):
            for alt in itertools.product(*[cands[i][1:] for i in idx]):
                a = orig[:]
                for i, v in zip(idx, alt):
                    a[i] = v
                out.append(a)
                if len(out) >= cap:
                    return out
    return out


TSEARCH = r'''
import json, signal
_EX = __EX__
_TESTS = __TESTS__
_TPL = __TPL__
_LIB = globals()
class _Slow(Exception):
    pass
def _alarm(*a):
    raise _Slow()
signal.signal(signal.SIGALRM, _alarm)
def _run(f, g):
    signal.setitimer(signal.ITIMER_REAL, 0.3)
    try:
        r = f([row[:] for row in g])
        return [list(map(int, row)) for row in r]
    except BaseException:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
def _make(src, n):
    args = ", ".join(f"__p{i}" for i in range(n))
    body = "\n".join("    " + ln for ln in src.splitlines())
    ns = dict(globals())
    exec(f"def _factory({args}):\n{body}\n    return transform\n", ns)
    return ns["_factory"]
def _search():
    out = []
    for ti, (src, n, combos) in enumerate(_TPL):
        try:
            fac = _make(src, n)
        except BaseException:
            continue
        fits = []
        for vals in combos:
            try:
                f = fac(*vals)
            except BaseException:
                continue
            if all(_run(f, x) == y for x, y in _EX):
                fits.append(vals)
                break
        if not fits:
            continue
        loo = len(_EX) >= 2
        for j in range(len(_EX)):
            rest = [p for k, p in enumerate(_EX) if k != j]
            ch = None
            for vals in combos:
                try:
                    f = fac(*vals)
                except BaseException:
                    continue
                if all(_run(f, x) == y for x, y in rest):
                    ch = f
                    break
            if ch is None or _run(ch, _EX[j][0]) != _EX[j][1]:
                loo = False
                break
        f = fac(*fits[0])
        out.append({"t": ti, "vals": fits[0], "loo": loo, "test": [_run(f, t) for t in _TESTS],
                    "changes": sum(a != b for a, b in zip(fits[0], combos[0]))})
    return out
_OUT = _search()
_S = json.dumps(_OUT).encode()
def transform(arg):
    part = _S[arg["chunk"] * 290:(arg["chunk"] + 1) * 290]
    cells = [1 if part else 0] + [int(d) for d in f"{len(part):03d}"] + [int(d) for b in part for d in f"{b:03d}"]
    cells += [0] * (900 - len(cells))
    return [cells[r * 30:(r + 1) * 30] for r in range(30)]
'''


def match_typed(lib: Any, templates: list[dict[str, Any]], pairs: list[list[Any]], tests: list[Any],
                fn_rank: dict[str, list[str]], time_s: float = 120.0) -> list[dict[str, Any]]:
    """Re-instantiate typed structural templates on a new task (sandbox, no model call)."""
    if not templates:
        return []
    colours = sorted({c for p in pairs for g in p for r in g for c in r})
    tpl = []
    for t in templates:
        combos = combos_for(t["slots"], colours, fn_rank)
        tpl.append([t["src"], len(t["slots"]), combos])
    names = sorted({n for t in templates for n in t["uses"]})
    src = lib.source(names) + "\n\n" + (TSEARCH.replace("__EX__", json.dumps(pairs)).replace("__TESTS__", json.dumps(tests))
                                         .replace("__TPL__", json.dumps(tpl)))
    res = run_programs([src], [{"chunk": i} for i in range(80)], wall_s=time_s + 30, call_s=time_s, mem_mb=384)[0]
    data = bytearray()
    for g, e in res:
        if e is not None or not g or g[0][0] == 0:
            break
        cells = [c for row in g for c in row]
        n = int("".join(map(str, cells[1:4])))
        digs = cells[4:4 + 3 * n]
        data += bytes(int("".join(map(str, digs[k:k + 3]))) for k in range(0, len(digs), 3))
    try:
        out = json.loads(data.decode()) if data else []
    except ValueError:
        out = []
    for o in out:
        o["src_key"] = templates[o["t"]]["key"]
    return out


__all__ = ["lift", "build", "match", "lift_typed", "combos_for", "match_typed"]
