"""Closing the loop: credit assignment, abstraction discovery (refactoring a verified program into general library
functions, verified by recomposition), and the recognition prior (which entries to try, given a task's structure).

Learning is LABEL-FREE: it uses a task's demonstration pairs and the agent's own demo-verified program only, never
the test outputs (so the same agent can run on a benchmark's official protocol without feedback)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from swm2.carc.sandbox import run_programs

from .library import DEF, NAME, Library, norm_code
from .solve import render, shape

PROBES = [
    [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 2], [0, 0, 0, 0, 0], [3, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 4, 4, 4, 0, 0], [0, 4, 0, 4, 0, 5], [0, 4, 4, 4, 0, 0], [0, 0, 0, 0, 0, 0]],
    [[2, 0, 0, 0], [0, 0, 7, 0], [0, 7, 7, 0], [0, 0, 0, 0], [0, 0, 0, 6]],
    [[5, 5, 0, 0, 0, 0, 0], [5, 0, 0, 3, 3, 3, 0], [0, 0, 0, 3, 8, 3, 0], [0, 0, 0, 3, 3, 3, 0], [0, 1, 0, 0, 0, 0, 0]],
]

SYSTEM_ABSTRACT = """You maintain a LIBRARY of reusable functions for grid puzzles (a grid is a list of rows of \
integers 0-9; 0 is usually the background). You get one puzzle's examples, a VERIFIED program that solves it, and \
the current library. Rewrite the solution as a short `transform(grid)` that calls library functions, and add NEW \
library functions only for concepts the library lacks.

A good library function:
- names a GENERAL concept that many DIFFERENT puzzles could use (for example: the connected objects of a grid, a \
bounding box, cropping, flood fill from the border, drawing a line from a cell in a direction until something \
stops it, recolouring objects by a property, mirroring, counting, comparing two grids cell by cell);
- hard-codes NOTHING specific to this puzzle: colours, sizes, directions, counts and positions are PARAMETERS;
- does one thing; bigger ideas are built by calling smaller library functions.
Two kinds:
- "stage": def name(grid, **params) -> grid. EVERY parameter must appear in "domain" with a small finite list of \
allowed values, or the string "colour" (any colour 0-9). An automatic search chains stages, so stages that are \
meaningful on their own and in combination are the most valuable.
- "helper": def name(grid, ...) -> any value (queries such as bounding boxes, background colour).
OBJECT RULES. Many rules are "for each object with some property, do something" or "output the object with some \
property". Express those with the SHARED object interface, so that properties and actions learned from different \
puzzles can be recombined:
- an object is a list of (row, col, colour) tuples;
- "objects": def name(grid, **params) -> list of objects (segmentation; the library already has \
objects_by_colour_4, objects_by_colour_8, objects_multicolour: use them when they fit);
- "predicate": def name(obj, objs, grid, **params) -> bool (ONE property of one object, possibly relative to the \
other objects or the grid, e.g. is the largest, touches the border, is enclosed by another object, has a hole, is \
above a line, is horizontal);
- "action": def name(grid, obj, objs, **params) -> NEW grid (do ONE thing to that object: recolour it, delete it, \
move it until it touches something, extend it to the border, fill its holes, ...);
- these are already defined: apply_rule(grid, objects_fn, predicate_fn, action_fn, op={}, pp={}, ap={}, \
negate=False) applies action_fn to every object for which predicate_fn holds (or does not, if negate) and returns \
the new grid; select_crop(grid, objects_fn, predicate_fn, op={}, pp={}, negate=False) returns the bounding-box \
crop of the single object for which the predicate holds.
Keep predicates and actions SEPARATE and general (a predicate never acts; an action never decides which object). \
Every parameter of a stage, objects, predicate or action function must appear in "domain".
Functions may call existing library functions and each other; put private sub-functions inside the function. \
Standard library only, no printing, never modify the input grid. Do not redefine existing library functions.

Reply with ONE JSON object and nothing else:
{"functions": [{"name": "snake_case_name", "kind": "stage|helper|objects|predicate|action", "doc": "one line",
                "code": "def snake_case_name(grid, ...):\\n    ...", "domain": {"param": [values] or "colour"}}],
 "transform": "def transform(grid):\\n    ..."}
Use "functions": [] when the library already suffices."""


# ------------------------------------------------------------------------------------------------ recognition prior
class Prior:
    """Naive-Bayes usefulness of each entry given the task's structural tokens, learned from which entries the
    agent's verified programs actually used (credit assignment)."""

    def __init__(self, obj: dict[str, Any] | None = None) -> None:
        o = obj or {}
        self.n = int(o.get("n", 0))
        self.tok = dict(o.get("tok", {}))
        self.use = dict(o.get("use", {}))
        self.co = {k: dict(v) for k, v in o.get("co", {}).items()}

    def export(self) -> dict[str, Any]:
        return {"n": self.n, "tok": self.tok, "use": self.use, "co": self.co}

    def observe(self, toks: list[str], used: list[str]) -> None:
        self.n += 1
        for t in toks:
            self.tok[t] = self.tok.get(t, 0) + 1
        for e in set(used):
            self.use[e] = self.use.get(e, 0) + 1
            c = self.co.setdefault(e, {})
            for t in toks:
                c[t] = c.get(t, 0) + 1

    def score(self, e: str, toks: list[str], age_bonus: float = 0.0) -> float:
        u = self.use.get(e, 0)
        s = math.log((u + 1.0) / (self.n + 2.0)) + age_bonus
        c = self.co.get(e, {})
        for t in toks:
            p_t_given_e = (c.get(t, 0) + 0.5) / (u + 1.0)
            p_t = (self.tok.get(t, 0) + 0.5) / (self.n + 1.0)
            s += max(-2.0, min(2.0, math.log(p_t_given_e / p_t)))
        return s

    def order(self, lib: Library, toks: list[str]) -> list[str]:
        # an entry not yet used anywhere gets the score of one use, so new abstractions are tried
        return sorted(lib.entries, key=lambda n: (-self.score(n, toks, 0.7 if self.use.get(n, 0) == 0 else 0.0),
                                                  lib.entries[n]["step"]))


# ------------------------------------------------------------------------------------------------ credit assignment
def used_names(lib: Library, program: str) -> list[str]:
    # references, not only calls: predicates/actions/segmenters are passed as values to apply_rule / select_crop
    direct = [n for n in lib.entries if re.search(rf"\b{n}\b", program or "")]
    return lib.closure(direct)


def credit(lib: Library, prior: Prior, key: str, toks: list[str], shown: list[str], used: list[str],
           search_used: bool) -> None:
    for n in shown:
        if n in lib.entries:
            lib.entries[n]["stats"]["shown"] += 1
    for n in used:
        st = lib.entries[n]["stats"]
        st["used"] += 1
        if key not in st["used_tasks"]:
            st["used_tasks"].append(key)
        if search_used:
            st["search_hits"] += 1
    prior.observe(toks, used)


# ------------------------------------------------------------------------------------------------ abstraction
def _parse(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    if not isinstance(obj, dict) or "def transform" not in str(obj.get("transform", "")):
        return None
    fns = []
    for f in obj.get("functions") or []:
        if not isinstance(f, dict):
            return None
        code = str(f.get("code", "")).rstrip()
        m2 = DEF.search(code)
        kind = f.get("kind")
        dom = f.get("domain") or {}
        if not m2 or kind not in ("stage", "helper", "objects", "predicate", "action") or not isinstance(dom, dict):
            return None
        if not all(v == "colour" or isinstance(v, list) for v in dom.values()):
            return None
        fns.append({"name": m2.group(1), "kind": kind, "doc": str(f.get("doc", ""))[:200], "code": code,
                    "domain": dom if kind != "helper" else {}})
    return {"functions": fns, "transform": str(obj["transform"]).rstrip()}


CONTRACT = r'''
def _seg(grid):
    h, w = len(grid), len(grid[0])
    seen, out = set(), []
    for i in range(h):
        for j in range(w):
            if grid[i][j] and (i, j) not in seen:
                st, cells = [(i, j)], []
                seen.add((i, j))
                while st:
                    a, b = st.pop()
                    cells.append((a, b, grid[a][b]))
                    for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= x < h and 0 <= y < w and (x, y) not in seen and grid[x][y] == grid[a][b]:
                            seen.add((x, y))
                            st.append((x, y))
                out.append(sorted(cells))
    return out

def transform(grid):
    ok = 0
    for p in _P:
        try:
            if _KIND == "objects":
                objs = _F([r[:] for r in grid], **p)
                assert isinstance(objs, list) and all(all(len(c) == 3 for c in o) for o in objs)
            elif _KIND == "predicate":
                objs = _seg(grid)
                [bool(_F(o, objs, grid, **p)) for o in objs]
            else:
                objs = _seg(grid)
                g = _F([r[:] for r in grid], objs[0], objs, **p)
                assert isinstance(g, list) and len(g) > 0 and isinstance(g[0], list)
            ok += 1
        except Exception:
            pass
    return [[1 if ok else 0]]
'''


def _contract_ok(e: dict[str, Any], lib_src: str) -> bool:
    """Typed entries must work under the shared object interface (objects = lists of (row, col, colour))."""
    vals: list[dict[str, Any]] = [{}]
    for k, vs in (e.get("domain") or {}).items():
        vs = list(range(1, 10)) if vs == "colour" else list(vs)[:6]
        vals = [{**o, k: v} for o in vals for v in vs]
    src = (lib_src + "\n\n" + e["code"] + f"\n_F = {e['name']}\n_KIND = {json.dumps(e['kind'])}\n_P = {json.dumps(vals[:40])}\n"
           + CONTRACT)
    res = run_programs([src], PROBES, call_s=8.0)[0]
    return sum(1 for g, err in res if err is None and g == [[1]]) >= 2


def _sig(e: dict[str, Any], lib_src: str) -> str:
    """Behaviour signature: a stage on the probes over its whole domain (colours 1-9); a helper by its code."""
    if e["kind"] in ("objects", "predicate", "action"):
        if not _contract_ok(e, lib_src):
            return ""
        return e["kind"][0] + hashlib.sha256(norm_code(e["code"]).encode()).hexdigest()[:12]
    if e["kind"] != "stage":
        return e["kind"][0] + hashlib.sha256(norm_code(e["code"]).encode()).hexdigest()[:12]
    vals: list[dict[str, Any]] = [{}]
    for k, vs in (e.get("domain") or {}).items():
        vs = list(range(1, 10)) if vs == "colour" else list(vs)[:12]
        vals = [{**o, k: v} for o in vals for v in vs]
    vals = vals[:120]
    src = (lib_src + "\n\n" + e["code"] + f"\n_P = {json.dumps(vals)}\n\ndef transform(grid):\n    out = []\n"
           f"    for p in _P:\n        try:\n            out.append({e['name']}([r[:] for r in grid], **p))\n"
           "        except Exception:\n            out.append(None)\n    s = str(out)\n    h = 0\n"
           "    for ch in s:\n        h = (h * 131 + ord(ch)) % 1000000007\n    return [[int(d) for d in str(h).zfill(10)]]\n")
    res = run_programs([src], PROBES, call_s=8.0)[0]
    if all(e2 is not None for _, e2 in res):
        return ""
    return "s" + hashlib.sha256(json.dumps([str(g) + str(err) for g, err in res]).encode()).hexdigest()[:12]


def abstract(chat: Any, lib: Library, prior: Prior, *, key: str, step: int, pairs: list[list[Any]], tests: list[Any],
             program: str, test_outs: list[Any], toks: list[str], repairs: int = 1, max_api: int = 40,
             max_tokens: int = 12000) -> dict[str, Any]:
    """Refactor a verified program into library calls + new general functions; admit the new functions only if the
    refactored program reproduces every demo output and the original program's test outputs."""
    order = prior.order(lib, toks)[:max_api]
    api = lib.api(order) if order else "(empty)"
    user = ("EXAMPLES:\n\n" + "\n\n".join(f"Example {i + 1} input ({shape(x)}):\n{render(x)}\nExample {i + 1} output "
                                          f"({shape(y)}):\n{render(y)}" for i, (x, y) in enumerate(pairs[:3]))
            + f"\n\nVERIFIED PROGRAM:\n```python\n{program}\n```\n\nCURRENT LIBRARY:\n{api}")
    msgs = [{"role": "system", "content": SYSTEM_ABSTRACT}, {"role": "user", "content": user}]
    log: list[dict[str, Any]] = []
    calls = 0
    usd = 0.0
    for attempt in range(1 + repairs):
        try:
            res = chat(msgs, max_tokens=max_tokens)
        except RuntimeError as e:
            if type(e).__name__ in ("BudgetExceeded", "ModelMismatch") or "model mismatch" in str(e):
                raise
            log.append({"attempt": attempt, "error": str(e)[:200]})
            calls += 1
            break
        calls += 1
        usd += float(getattr(getattr(res, "usage", None), "cost_usd", 0.0) or 0.0)
        text = getattr(res, "text", "") or ""
        obj = _parse(text)
        if obj is None:
            log.append({"attempt": attempt, "parse": False})
            msgs = msgs + [{"role": "assistant", "content": text or "(empty)"},
                           {"role": "user", "content": "Reply with ONE JSON object as specified."}]
            continue
        fns = [f for f in obj["functions"] if f["name"] not in lib.entries and NAME.match(f["name"])]
        names_used = used_names(lib, obj["transform"] + "\n" + "\n".join(f["code"] for f in fns))
        src = "\n\n".join([lib.source(names_used)] + [f["code"] for f in fns] + [obj["transform"]])
        out = run_programs([src], [x for x, _ in pairs] + list(tests))[0]
        demo_ok = all(e is None and g == y for (g, e), (_, y) in zip(out[:len(pairs)], pairs))
        test_ok = [g for g, _ in out[len(pairs):]] == list(test_outs)
        log.append({"attempt": attempt, "parse": True, "demo_ok": demo_ok, "test_same": test_ok, "new": len(fns)})
        if demo_ok and test_ok:
            admitted = []
            base_src = lib.source(names_used)
            for f in fns:
                sig = _sig(f, base_src + "\n\n" + "\n\n".join(g["code"] for g in fns if g is not f))
                if not sig:
                    log.append({"rejected": f["name"], "why": "crashes on every probe"})
                    continue
                name, new = lib.admit({**f, "sig": sig}, origin=key, step=step)
                admitted.append({"name": name, "new": new, "kind": f["kind"]})
            for f in fns:  # dependencies among the new entries
                if f["name"] in lib.entries:
                    lib.entries[f["name"]]["deps"] = lib.deps_of(lib.entries[f["name"]]["code"], f["name"])
            return {"ok": True, "transform": obj["transform"], "admitted": admitted, "uses": names_used,
                    "log": log, "calls": calls, "usd": usd}
        bad = next((i for i, ((g, e), (_, y)) in enumerate(zip(out[:len(pairs)], pairs)) if not (e is None and g == y)), None)
        if bad is not None:
            g, e = out[bad]
            fb = f"The rewritten program fails example {bad + 1}: " + (f"error {e}" if e else f"got\n{render(g)}")
        else:
            fb = "The rewritten program changes the result on a test input; it must behave exactly like the original."
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": fb + "\nCorrect it and reply with the whole JSON object again."}]
    return {"ok": False, "log": log, "calls": calls, "usd": usd}


SYSTEM_COMPRESS = SYSTEM_ABSTRACT.split("Reply with ONE JSON object")[0] + """You now get SEVERAL verified programs from \
DIFFERENT puzzles at once. Find what they SHARE: the same way of selecting objects or cells, the same action, the \
same layout handling, possibly with different parameters. Write ONE set of library functions (new ones only where \
the current library lacks the concept) such that EVERY program becomes a SHORT composition of library calls \
(apply_rule / select_crop / stages / helpers). The goal is the smallest total library + programs that still \
reproduces every puzzle exactly: a function used by several programs is worth far more than one used once.

Reply with ONE JSON object and nothing else:
{"functions": [{"name": "snake_case_name", "kind": "stage|helper|objects|predicate|action", "doc": "one line",
                "code": "def snake_case_name(grid, ...):\\n    ...", "domain": {"param": [values] or "colour"}}],
 "programs": {"<puzzle id>": "def transform(grid):\\n    ..."}}"""


def compress(chat: Any, lib: Library, items: list[dict[str, Any]], *, step: int, max_api: int = 60,
             max_tokens: int = 32000) -> dict[str, Any]:
    """JOINT refactoring of several tasks' verified programs into shared library functions (fitting a shared
    vocabulary instead of appending per-task abstractions). items: [{key, pairs, tests, program, test_outs}].
    A new function is admitted only if some program that uses it reproduces its own task exactly."""
    api = lib.api(list(lib.entries)[:max_api]) if len(lib) else "(empty)"
    parts = []
    for it in items:
        x, y = it["pairs"][0]
        parts.append(f"PUZZLE {it['key']}: one example\ninput ({shape(x)}):\n{render(x)}\noutput ({shape(y)}):\n{render(y)}\n"
                     f"verified program:\n```python\n{it['program']}\n```")
    user = "\n\n".join(parts) + f"\n\nCURRENT LIBRARY:\n{api}"
    res = chat([{"role": "system", "content": SYSTEM_COMPRESS}, {"role": "user", "content": user}], max_tokens=max_tokens)
    usd = float(getattr(getattr(res, "usage", None), "cost_usd", 0.0) or 0.0)
    m = re.search(r"\{.*\}", getattr(res, "text", "") or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("programs"), dict):
        return {"ok": False, "usd": usd, "parse": False}
    fake = _parse(json.dumps({"functions": obj.get("functions") or [], "transform": "def transform(grid):\n    return grid"}))
    fns = [f for f in (fake or {}).get("functions", []) if f["name"] not in lib.entries and NAME.match(f["name"])]
    ok_keys, used_new = [], set()
    progs = {}
    for it in items:
        prog = str(obj["programs"].get(it["key"], ""))
        if "def transform" not in prog:
            continue
        names = used_names(lib, prog + "\n" + "\n".join(f["code"] for f in fns))
        src = "\n\n".join([lib.source(names)] + [f["code"] for f in fns] + [prog])
        out = run_programs([src], [x for x, _ in it["pairs"]] + list(it["tests"]))[0]
        demo_ok = all(e is None and g == y for (g, e), (_, y) in zip(out[:len(it["pairs"])], it["pairs"]))
        test_ok = [g for g, _ in out[len(it["pairs"]):]] == list(it["test_outs"])
        if demo_ok and test_ok:
            ok_keys.append(it["key"])
            progs[it["key"]] = prog
            used_new |= {f["name"] for f in fns if re.search(rf"\b{f['name']}\s*\(", prog + "".join(g["code"] for g in fns if g is not f))}
    admitted = []
    keep = [f for f in fns if f["name"] in used_new]
    base_src = lib.source()
    for f in keep:
        sig = _sig(f, base_src + "\n\n" + "\n\n".join(g["code"] for g in keep if g is not f))
        if not sig:
            continue
        name, new = lib.admit({**f, "sig": sig}, origin="joint:" + ",".join(ok_keys), step=step)
        admitted.append(name)
        for k in ok_keys:
            if re.search(rf"\b{f['name']}\s*\(", progs[k]) and k not in lib.entries[name]["stats"]["used_tasks"]:
                lib.entries[name]["stats"]["used_tasks"].append(k)
    for n in admitted:
        lib.entries[n]["deps"] = lib.deps_of(lib.entries[n]["code"], n)
    return {"ok": bool(ok_keys), "usd": usd, "verified": ok_keys, "admitted": admitted, "proposed": len(fns), "programs": progs}


__all__ = ["Prior", "credit", "abstract", "compress", "used_names", "PROBES"]
