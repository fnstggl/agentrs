"""Compounding through usable information (`results/swm3/transfer/COMPOUNDING.md`): experience-grown ANALYZERS turned
into verified FACTS about each new task's own examples.

* An analyzer is ``def feat(grid) -> value`` (int, bool, or a tuple / sorted list of ints): a PROPERTY of one grid.
  Analyzers are model-written code: they run ONLY in the namespace sandbox (``run_features``).
* ``mine(values, pairs)``: task-agnostic relation search over the analyzers' values on every example input and output:
  output property == input property (same or different analyzer), == constant, == k x input property, == input + c,
  set inclusion. A relation survives if it holds in EVERY example pair and in at most ``max_base`` of the tasks of a
  background corpus (a relation that holds for most tasks says nothing about this one).
* ``render(facts)``: the facts as observations for the generator, with what they predict for the test output.
* ``predict_violations``: whether a candidate output for the test input contradicts a fact (verification power).
* ``extract_analyzers``: the model reads a stream's verified programs and writes the perception functions their
  decisions rest on (verified to run; deduplicated by behaviour).
* ``FactsCarcLearner``: the unchanged ensemble learner with the facts prepended to every first message.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

MARK = "@@FACTS@@"
_CHILD = r'''
import sys, json, signal, copy, io
job = json.loads(sys.stdin.read())
real = sys.stdout
sys.stdout = io.StringIO()
class _T(BaseException):
    pass
def _alarm(*_a):
    raise _T()
signal.signal(signal.SIGALRM, _alarm)
def _norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    if isinstance(v, (list, tuple, set, frozenset)):
        items = [_norm(x) for x in v]
        if any(x is None for x in items):
            return None
        return sorted(items, key=lambda x: json.dumps(x)) if isinstance(v, (set, frozenset)) else items
    return None
out = []
for src in job["sources"]:
    vals = []
    try:
        ns = {"__name__": "feat"}
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        exec(compile(src, "<feat>", "exec"), ns)
        signal.setitimer(signal.ITIMER_REAL, 0)
        f = ns["feat"]
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append([None] * len(job["grids"])); continue
    for g in job["grids"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            v = _norm(f(copy.deepcopy(g)))
            signal.setitimer(signal.ITIMER_REAL, 0)
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
            v = None
        vals.append(v)
    out.append(vals)
sys.stdout = real
print("\n" + job["mark"] + json.dumps(out))
'''


def run_features(sources: list[str], grids: list[Any], wall_s: float = 110.0) -> list[list[Any]]:
    """-> per source, per grid: the analyzer's (normalised) value or None. Sandbox only, no fallback."""
    from swm2.sandbox.runner import Limits, SandboxSpec, run
    if not sources or not grids:
        return [[None] * len(grids) for _ in sources]
    spec = SandboxSpec(
        argv=["/usr/bin/python3", "-I", "-S", "-B", "-c", _CHILD], proc=False, network=False, seccomp="skill",
        env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
        limits=Limits(wall_s=wall_s, cpu_s=int(wall_s) + 1, mem_mb=256, as_mb=768, nproc=1, pids=16, fsize_mb=8,
                      nofile=32, tmp_mb=8))
    res = run(spec, input=json.dumps({"sources": sources, "grids": grids, "mark": MARK}))
    out = res.stdout or ""
    at = out.rfind(MARK)
    if at < 0:
        return [[None] * len(grids) for _ in sources]
    try:
        return json.loads(out[at + len(MARK):])
    except ValueError:
        return [[None] * len(grids) for _ in sources]


# ---------------------------------------------------------------------------------------------- relation mining
def _num(v):
    return isinstance(v, int) and not isinstance(v, bool)


def relations(fx: list[list[Any]], fy: list[list[Any]]) -> list[tuple]:
    """fx[a][i], fy[b][i]: analyzer a on input i, analyzer b on output i. -> relations holding in every pair:
    ("eq", b, a), ("const", b, value), ("mul", b, a, k), ("div", b, a, k), ("add", b, a, c), ("sub", b, a)
    (set inclusion: output values of b are a subset of input values of a, both list-valued)."""
    n = len(fx[0]) if fx else 0
    out = []
    for b, ys in enumerate(fy):
        if n == 0 or any(v is None for v in ys):
            continue
        if all(json.dumps(v) == json.dumps(ys[0]) for v in ys) and n >= 2:
            out.append(("const", b, json.dumps(ys[0])))     # canonical JSON: relations must be hashable
        for a, xs in enumerate(fx):
            if any(v is None for v in xs):
                continue
            if all(json.dumps(x) == json.dumps(y) for x, y in zip(xs, ys)):
                out.append(("eq", b, a))
                continue
            if all(_num(x) and _num(y) for x, y in zip(xs, ys)):
                for k in (2, 3, 4):
                    if all(y == k * x for x, y in zip(xs, ys)) and any(x for x in xs):
                        out.append(("mul", b, a, k))
                    if all(x == k * y for x, y in zip(xs, ys)) and any(y for y in ys):
                        out.append(("div", b, a, k))
                c = ys[0] - xs[0]
                if c and all(y - x == c for x, y in zip(xs, ys)):
                    out.append(("add", b, a, c))
            elif all(isinstance(x, list) and isinstance(y, list) for x, y in zip(xs, ys)):
                sx = [set(json.dumps(e) for e in x) for x in xs]
                sy = [set(json.dumps(e) for e in y) for y in ys]
                if all(y < x for x, y in zip(sx, sy)):
                    out.append(("sub", b, a))
    return out


def expand(names: list[str], vals: list[list[Any]]) -> tuple[list[str], list[list[Any]], list[tuple]]:
    """Add derived numeric features, decided from ``vals`` (analyzer x grid): the length of list-valued analyzers and
    the components of list-valued analyzers whose lists have the same short length on every grid (e.g. a bounding
    box (h, w) -> name[0], name[1]). -> (names, values, spec); ``derive(spec, values)`` applies the SAME derivation
    to the analyzer values of any other grid, so indices always line up."""
    spec = [("raw", k, None) for k in range(len(names))]
    names2 = list(names)
    for k, (name, v) in enumerate(zip(names, vals)):
        if v and all(isinstance(x, list) for x in v):
            spec.append(("len", k, None))
            names2.append(f"len({name})")
            lens = {len(x) for x in v}
            if len(lens) == 1 and 1 < next(iter(lens)) <= 4 and all(all(_num(e) for e in x) for x in v):
                for i in range(len(v[0])):
                    spec.append(("idx", k, i))
                    names2.append(f"{name}[{i}]")
    return names2, [derive(spec, [vals[k][g] for k in range(len(names))]) for g in range(len(vals[0]) if vals else 0)] and \
        [[derive(spec, [vals[k][g] for k in range(len(names))])[j] for g in range(len(vals[0]))] for j in range(len(spec))], spec


def derive(spec: list[tuple], one: list[Any]) -> list[Any]:
    """Analyzer values of ONE grid -> its values for every feature of ``spec`` (None where not applicable)."""
    out = []
    for kind, k, i in spec:
        v = one[k]
        if kind == "raw":
            out.append(v)
        elif kind == "len":
            out.append(len(v) if isinstance(v, list) else None)
        else:
            out.append(v[i] if isinstance(v, list) and len(v) > i else None)
    return out


def mine(names: list[str], vin: list[list[Any]], vout: list[list[Any]], background: list[tuple[list, list]],
         max_base: float = 0.3, top: int = 8) -> list[dict[str, Any]]:
    """names[k]: analyzer k; vin[k][i] / vout[k][i]: its value on input / output of example i; background: list of
    (vin_t, vout_t) of other tasks. -> the top facts, most specific first."""
    rel = relations(vin, vout)
    if not rel:
        return []
    bg = [set(relations(bx, by)) for bx, by in background]
    facts = []
    for r in rel:
        base = (sum(1 for s in bg if r in s) / len(bg)) if bg else 0.0
        if base > max_base:
            continue
        if r[0] == "eq" and r[1] == r[2] and base > max_base / 2:
            continue                          # an unchanged property that most tasks keep: weak
        facts.append({"rel": r, "base": round(base, 3),
                      "link": r[0] in ("eq", "mul", "div", "add", "sub") and not (r[0] == "eq" and r[1] == r[2])})
    facts.sort(key=lambda f: (not f["link"], f["base"]))
    seen, out = set(), []
    for f in facts:
        key = (f["rel"][0], f["rel"][1])
        if key in seen:
            continue                          # one fact per output property
        seen.add(key)
        out.append({**f, "text": _text(f["rel"], names)})
        if len(out) >= top:
            break
    return out


def _text(r: tuple, names: list[str]) -> str:
    b = names[r[1]]
    if r[0] == "const":
        return f"output.{b} is always {r[2]}"
    a = names[r[2]]
    return {"eq": f"output.{b} == input.{a}", "mul": f"output.{b} == {r[3]} * input.{a}" if r[0] == "mul" else "",
            "div": f"input.{a} == {r[3] if len(r) > 3 else ''} * output.{b}",
            "add": f"output.{b} == input.{a} + ({r[3] if len(r) > 3 else ''})",
            "sub": f"set output.{b} is a strict subset of set input.{a}"}[r[0]]


def predict(fact: dict[str, Any], test_in_vals: list[Any]) -> Any:
    """What a fact implies for the test OUTPUT's analyzer value (None: no point prediction)."""
    r = fact["rel"]
    if r[0] == "const":
        return json.loads(r[2])
    x = test_in_vals[r[2]]
    if x is None:
        return None
    if r[0] == "eq":
        return x
    if r[0] == "mul" and _num(x):
        return r[3] * x
    if r[0] == "div" and _num(x) and x % r[3] == 0:
        return x // r[3]
    if r[0] == "add" and _num(x):
        return x + r[3]
    return None


def violations(facts: list[dict[str, Any]], test_in_vals: list[Any], out_vals: list[Any]) -> int:
    """How many facts a candidate test output (its analyzer values ``out_vals``) contradicts."""
    n = 0
    for f in facts:
        p = predict(f, test_in_vals)
        if p is not None and out_vals[f["rel"][1]] is not None and json.dumps(p) != json.dumps(out_vals[f["rel"][1]]):
            n += 1
    return n


def render(facts: list[dict[str, Any]], docs: dict[str, str], test_in_vals: list[Any], names: list[str]) -> str:
    if not facts:
        return ""
    used = sorted({names[f["rel"][1]] for f in facts} | {names[f["rel"][2]] for f in facts if len(f["rel"]) > 2
                                                         and f["rel"][0] != "const"})
    lines = ["FACTS computed from the example pairs (each holds in EVERY example shown; a fact may or may not be part "
             "of the rule, but the rule must be consistent with all of them):"]
    for f in facts:
        p = predict(f, test_in_vals)
        lines.append(f"- {f['text']}" + (f"  (so for the further input: output.{names[f['rel'][1]]} = {json.dumps(p)})"
                                         if p is not None else ""))
    lines.append("where: " + "; ".join(f"{n} = {docs.get(n, n)}" for n in used))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- analyzer libraries
PROBES = [
    [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 2], [0, 0, 0, 0, 0], [3, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 4, 4, 4, 0, 0], [0, 4, 0, 4, 0, 5], [0, 4, 4, 4, 0, 0], [0, 0, 0, 0, 0, 0]],
    [[2, 0, 0, 0], [0, 0, 7, 0], [0, 7, 7, 0], [0, 0, 0, 0], [0, 0, 0, 6]],
    [[5, 5, 5], [5, 1, 5], [5, 5, 5]],
]

BASE = [  # the minimal, generic set (what the generator sees in the raw grid anyway)
    {"name": "height", "doc": "number of rows", "code": "def feat(grid):\n    return len(grid)"},
    {"name": "width", "doc": "number of columns", "code": "def feat(grid):\n    return len(grid[0])"},
    {"name": "colours", "doc": "sorted list of colours present", "code": "def feat(grid):\n    return sorted({v for r in grid for v in r})"},
    {"name": "n_nonzero", "doc": "number of non-zero cells", "code": "def feat(grid):\n    return sum(1 for r in grid for v in r if v)"},
]


def behaviour_key(code: str) -> str:
    vals = run_features([code], PROBES)[0]
    return hashlib.sha256(json.dumps(vals).encode()).hexdigest()[:12]


SYSTEM_EXTRACT = """You read a VERIFIED program that solves one grid task (a grid is a list of rows of integers 0-9; \
0 is usually the background). Write the PERCEPTION functions its decisions rest on: properties of ONE grid that the \
program computes or relies on (e.g. number of objects, size or bounding box of the largest object, colours of single \
cells, whether the grid is symmetric, number of distinct shapes, position of a marker, number of enclosed regions). \
Each is a standalone function (standard library only; helpers nested inside):

    def feat(grid): -> an int, a bool, or a list of ints (sorted when it is a set)

General: no task-specific constants (a colour that matters must be found from the grid, e.g. "the most common \
non-zero colour"). Write 3 to 6 of them. Reply with ONE JSON object and nothing else:
{"analyzers": [{"name": "<snake_case>", "doc": "<what it returns>", "code": "<def feat(grid): ...>"}]}"""

SYSTEM_GENERIC = """Grid puzzles map an input grid (a list of rows of integers 0-9; 0 is usually the background) to an \
output grid by a hidden rule. Write about 30 general PERCEPTION functions that measure properties of ONE grid which \
are often relevant to such rules (objects / connected components, sizes, bounding boxes, colours, counts, symmetry, \
shapes, lines, enclosed regions, positions ...). Each is a standalone function (standard library only; helpers nested \
inside):

    def feat(grid): -> an int, a bool, or a list of ints (sorted when it is a set)

Reply with ONE JSON object and nothing else:
{"analyzers": [{"name": "<snake_case>", "doc": "<what it returns>", "code": "<def feat(grid): ...>"}]}"""


def _parse(text: str) -> list[dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        return []
    return [{"name": re.sub(r"[^a-z0-9_]", "_", str(a.get("name", "f")).lower())[:40], "doc": str(a.get("doc", ""))[:160],
             "code": str(a.get("code", ""))} for a in (obj.get("analyzers") or [])
            if isinstance(a, dict) and "def feat" in str(a.get("code", ""))]


def admit(cands: list[dict[str, Any]], existing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep analyzers that run on every probe and behave differently from every analyzer already kept."""
    keys = {behaviour_key(a["code"]) for a in existing}
    out = list(existing)
    names = {a["name"] for a in existing}
    vals = run_features([a["code"] for a in cands], PROBES)
    for a, v in zip(cands, vals):
        if any(x is None for x in v):
            continue
        k = hashlib.sha256(json.dumps(v).encode()).hexdigest()[:12]
        if k in keys or len({json.dumps(x) for x in v}) < 2:
            continue                           # duplicate behaviour, or constant on the probes (uninformative)
        keys.add(k)
        name = a["name"] if a["name"] not in names else f"{a['name']}_{len(out)}"
        names.add(name)
        out.append({**a, "name": name})
    return out


# ---------------------------------------------------------------------------------------------- learner arm
from swm2.carc.ensemble import EnsembleCarcLearner  # noqa: E402


class FactsCarcLearner(EnsembleCarcLearner):
    """The unchanged learner; on every first message of a task it has no stored program for, the facts mined from the
    examples held (with ``analyzers`` and a background of other tasks' analyzer values) are prepended."""

    def __init__(self, llm: Any, *, analyzers: list[dict[str, Any]] | None = None,
                 background: list[tuple[list, list]] | None = None, top: int = 8, **kw: Any) -> None:
        super().__init__(llm, **kw)
        self.analyzers = list(analyzers or [])
        self.background = background or []
        self.top = top
        self.c["facts_shown"] = 0

    def _facts(self, w: Any) -> str:
        if getattr(w, "facts_n", -1) == len(w.pos):
            return w.facts_txt
        names = [a["name"] for a in self.analyzers]
        grids = [p[0] for p in w.pos] + [p[1] for p in w.pos] + [w.input]
        vals = run_features([a["code"] for a in self.analyzers], grids)
        n = len(w.pos)
        vin = [v[:n] for v in vals]
        vout = [v[n:2 * n] for v in vals]
        tin = [v[2 * n] for v in vals]
        facts = mine(names, vin, vout, self.background, top=self.top)
        w.facts = facts
        w.facts_n = len(w.pos)
        w.facts_txt = render(facts, {a["name"]: a["doc"] for a in self.analyzers}, tin, names)
        return w.facts_txt

    def _first_message(self, w: Any, slot: int, old: dict[str, Any] | None) -> tuple[str, set[int]]:
        text, shown = super()._first_message(w, slot, old)
        if old is not None or not self.analyzers or not w.pos or w.stored_at_open:
            return text, shown
        f = self._facts(w)
        if not f:
            return text, shown
        self.c["facts_shown"] += 1
        return f + "\n\n" + text, shown

    def _emit(self, w: Any, info: dict[str, Any]) -> None:
        if getattr(w, "facts", None) is not None:
            info = {**info, "facts": [f["text"] for f in w.facts]}
        super()._emit(w, info)


__all__ = ["run_features", "mine", "relations", "render", "predict", "violations", "admit", "BASE",
           "SYSTEM_EXTRACT", "SYSTEM_GENERIC", "FactsCarcLearner"]


# ---------------------------------------------------------------------------------------------- evidence and reliability
import math  # noqa: E402


def collision(values: list[Any]) -> float:
    """Probability that two values drawn from this empirical distribution coincide (sum of p^2), floored."""
    if not values:
        return 0.5
    c: dict[str, int] = {}
    for v in values:
        k = json.dumps(v)
        c[k] = c.get(k, 0) + 1
    n = len(values)
    return max(0.02, sum((x / n) ** 2 for x in c.values()))


def evidence(fact: dict[str, Any], n_pairs: int, bg_out_values: list[list[Any]]) -> float:
    """Bits against coincidence: -log2 P(the relation holds in all n pairs by chance), where the per-pair chance is the
    collision probability of the output feature's values in the background corpus (0.5 for set inclusion)."""
    r = fact["rel"]
    p = 0.5 if r[0] == "sub" else collision(bg_out_values[r[1]] if r[1] < len(bg_out_values) else [])
    return -n_pairs * math.log2(p)


def fact_key(fact: dict[str, Any], names: list[str]) -> str:
    """A content-free TYPE of fact for the reliability prior: relation kind + the analyzers involved."""
    r = fact["rel"]
    return f"{r[0]}|{names[r[1]]}" + (f"|{names[r[2]]}" if r[0] not in ("const",) else "")


class Reliability:
    """P(a fact of this type, mined from k examples, also holds on a new pair), learned on EXPERIENCE (the stream's
    own tasks, whose extra examples serve as held-out pairs). Beta(1, 1) per type, backed off to the relation kind."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.by_type: dict[str, list[int]] = dict((state or {}).get("by_type", {}))
        self.by_kind: dict[str, list[int]] = dict((state or {}).get("by_kind", {}))

    def update(self, key: str, valid: bool) -> None:
        for d, k in ((self.by_type, key), (self.by_kind, key.split("|")[0])):
            s = d.setdefault(k, [0, 0])
            s[0 if valid else 1] += 1

    def p(self, key: str) -> float:
        kind = self.by_kind.get(key.split("|")[0], [0, 0])
        prior = (1 + kind[0]) / (2 + kind[0] + kind[1])
        t = self.by_type.get(key)
        if not t:
            return prior
        return (2 * prior + t[0]) / (2 + t[0] + t[1])

    def state(self) -> dict[str, Any]:
        return {"by_type": self.by_type, "by_kind": self.by_kind}
