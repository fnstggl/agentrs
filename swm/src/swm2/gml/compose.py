"""Compositional transfer from experience (GML, DreamCoder-style): learned PRIMITIVES + composition search.

Where whole-family mechanisms cannot transfer to a NEW combination of known operations, a library of the operations
themselves can, if the learner can find the combination. Two parts:

  extract  -- for each verified program of a learning stream, the model decomposes it into 1-4 STAGES, each a general
              operation ``def op(grid, **params)`` with an explicit finite parameter DOMAIN (literal value lists, or
              "colour" = any colour present in the task's examples) and the values this program uses. Admitted only if
              composing the stages with those values reproduces every stored example of the program's task (sandbox).
              Operations are deduplicated by behaviour on a fixed probe set, so the same operation learned from several
              tasks is one library entry with several provenances.
  search   -- on a new task, a beam search (inside the sandbox, no model call) over sequences of up to ``depth``
              library operations with parameters from their domains, checked against all examples; returns the found
              program's output on the test input (and the program as a member source).

Nothing about the environment's generator is used: the extractor sees verified programs and stored examples only.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from swm2.carc.learner import _clip, render, shape
from swm2.carc.sandbox import run_programs

SYSTEM = """You refactor a VERIFIED grid-transformation program into a pipeline of reusable STAGES. A grid is a list \
of rows of integers 0-9 (0 is usually the background). Each stage must be a GENERAL operation that other, different \
tasks could reuse in other combinations, written as a standalone Python function (standard library only, no printing, \
must not modify its input; helper functions must be nested inside it):

    def op(grid, **params): -> new grid

Every task-specific constant must be a PARAMETER with a small finite DOMAIN: a literal list of allowed values (e.g. \
"direction": ["up", "down", "left", "right"], "factor": [2, 3], "axis": ["h", "v"]) or the string "colour" (any colour \
0-9). Composing your stages in order, with the parameter VALUES you give, must reproduce the program's behaviour.

Reply with ONE JSON object and nothing else:
{"stages": [{"name": "<snake_case general name>", "doc": "<one line>", "code": "<def op(grid, ...): ...>",
             "domain": {"<param>": [..] or "colour"}, "value": {"<param>": <value used by this program>}}]}"""

PROBES = [
    [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 2], [0, 0, 0, 0, 0], [3, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 4, 4, 4, 0, 0], [0, 4, 0, 4, 0, 5], [0, 4, 4, 4, 0, 0], [0, 0, 0, 0, 0, 0]],
    [[2, 0, 0, 0], [0, 0, 7, 0], [0, 7, 7, 0], [0, 0, 0, 0], [0, 0, 0, 6]],
]


def _parse(text: str) -> list[dict[str, Any]] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    st = (obj or {}).get("stages")
    if not isinstance(st, list) or not st:
        return None
    out = []
    for s in st[:4]:
        if not isinstance(s, dict) or "def op" not in str(s.get("code", "")):
            return None
        dom = s.get("domain") or {}
        if not isinstance(dom, dict) or not all(v == "colour" or isinstance(v, list) for v in dom.values()):
            return None
        out.append({"name": str(s.get("name", "op"))[:40], "doc": str(s.get("doc", ""))[:200],
                    "code": str(s["code"]).rstrip(), "domain": dom, "value": dict(s.get("value") or {})})
    return out


def _wrap(i: int, code: str) -> str:
    body = "\n".join("    " + ln if ln.strip() else ln for ln in code.splitlines())
    return f"def _mk{i}():\n{body}\n    return op\n_OP{i} = _mk{i}()"


def pipeline_source(stages: list[dict[str, Any]]) -> str:
    defs = "\n\n".join(_wrap(i, s["code"]) for i, s in enumerate(stages))
    calls = "\n".join(f"    g = _OP{i}(g, **{json.dumps(s['value'])})" for i, s in enumerate(stages))
    return f"{defs}\n\ndef transform(grid):\n    g = [row[:] for row in grid]\n{calls}\n    return g\n"


def extract_one(chat: Any, program: str, desc: str, suite: list[list[Any]], repairs: int = 2) -> dict[str, Any]:
    user = (f"RULE: {desc or '(not stated)'}\n\nVERIFIED PROGRAM:\n```python\n{_clip(program, 120)}\n```\n\nSome example "
            "pairs:\n\n" + "\n\n".join(f"Example {i + 1} input ({shape(p[0])}):\n{render(p[0])}\nExample {i + 1} output "
                                       f"({shape(p[1])}):\n{render(p[1])}" for i, p in enumerate(suite[:3])))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    log = []
    for attempt in range(1 + repairs):
        text = chat(msgs)
        st = _parse(text)
        if st is None:
            log.append({"attempt": attempt, "parse": False})
            msgs = msgs + [{"role": "assistant", "content": text or "(empty)"},
                           {"role": "user", "content": "Reply with ONE JSON object {\"stages\": [...]} as specified."}]
            continue
        res = run_programs([pipeline_source(st)], [p[0] for p in suite])[0]
        ok = all(e is None and g == p[1] for (g, e), p in zip(res, suite))
        log.append({"attempt": attempt, "parse": True, "ok": ok, "stages": len(st)})
        if ok:
            return {"ok": True, "stages": st, "log": log}
        bad = next(i for i, ((g, e), p) in enumerate(zip(res, suite)) if not (e is None and g == p[1]))
        g, e = res[bad]
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": f"Composed with the values you gave, the stages do not reproduce "
                        f"example {bad + 1}: " + (f"error {e}" if e else f"got\n{render(g)}\nexpected\n{render(suite[bad][1])}")
                        + "\nCorrect the stages and reply with the whole JSON object again."}]
    return {"ok": False, "log": log}


def _expand_domain(dom: dict[str, Any], colours: list[int]) -> list[dict[str, Any]]:
    keys = list(dom)
    vals = [colours if dom[k] == "colour" else list(dom[k])[:10] for k in keys]
    out = [{}]
    for k, vs in zip(keys, vals):
        out = [{**o, k: v} for o in out for v in vs]
    return out[:200]


def signature(op: dict[str, Any]) -> str:
    """Behaviour of an operation on fixed probes over its whole domain (colours 1-9): equal signature = same op."""
    params = _expand_domain(op["domain"], list(range(0, 10)))
    src = (_wrap(0, op["code"]) + "\n_P = " + json.dumps(params) + "\n\ndef transform(grid):\n    out = []\n"
           "    for p in _P:\n        try:\n            out.append(_OP0([r[:] for r in grid], **p))\n"
           "        except Exception:\n            out.append(None)\n    s = str(out)\n    h = 0\n"
           "    for ch in s:\n        h = (h * 131 + ord(ch)) % 1000000007\n    return [[int(d) for d in str(h).zfill(10)]]\n")
    res = run_programs([src], PROBES)[0]
    return hashlib.sha256(json.dumps([str(g) + str(e) for g, e in res]).encode()).hexdigest()[:12]


def build_library(state: dict[str, Any], chat_factory: Any, parallel: int = 5) -> tuple[dict, dict]:
    """state: CARC stores of a stream. -> (library {"ops": [...]}, count-only report)."""
    jobs = [(t, state["ens"][t][0], [list(p) for p in state["demos"].get(t, [])]) for t in state.get("ens", {})
            if state["ens"][t] and len(state["demos"].get(t, [])) >= 2]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        outs = list(ex.map(lambda j: extract_one(chat_factory(), j[1]["program"], j[1].get("desc", ""), j[2]), jobs))
    ops: dict[str, dict[str, Any]] = {}
    for (t, _, _), o in zip(jobs, outs):
        if not o["ok"]:
            continue
        for s in o["stages"]:
            sig = signature(s)
            if sig in ops:
                ops[sig]["origins"].append(t)
            else:
                ops[sig] = {"name": s["name"], "doc": s["doc"], "code": s["code"], "domain": s["domain"],
                            "origins": [t], "sig": sig}
    rep = {"tasks": len(jobs), "decomposed": sum(o["ok"] for o in outs), "ops": len(ops),
           "ops_multi_origin": sum(1 for o in ops.values() if len(o["origins"]) > 1),
           "per_task": [{"ok": o["ok"], "attempts": len(o["log"]),
                         "stages": (len(o["stages"]) if o["ok"] else 0)} for o in outs]}
    return {"ops": list(ops.values())}, rep


SEARCH = r'''
import json
EX = __EX__
DOMS = __DOMS__
BEAM, DEPTH = __BEAM__, __DEPTH__
OPS = [__OPS__]

def _key(gs):
    return json.dumps(gs, separators=(",", ":"))

def _valid(g):
    return isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and 0 < len(r) <= 30 and len(r) == len(g[0]) and all(isinstance(c, int) and 0 <= c <= 9 for c in r) for r in g)

def _dist(gs):
    d = 0
    for g, (_, y) in zip(gs, EX):
        if len(g) != len(y) or len(g[0]) != len(y[0]):
            d += 1000 + abs(len(g) - len(y)) + abs(len(g[0]) - len(y[0]))
        else:
            d += sum(a != b for ra, rb in zip(g, y) for a, b in zip(ra, rb))
    return d

def _search():
    ys = [y for _, y in EX]
    level = [([x for x, _ in EX], [])]
    seen = {_key(level[0][0])}
    for depth in range(DEPTH):
        nxt = []
        for gs, path in level:
            for oi, op in enumerate(OPS):
                for p in DOMS[oi]:
                    try:
                        out = [op([r[:] for r in g], **p) for g in gs]
                    except Exception:
                        continue
                    if not all(_valid(o) for o in out):
                        continue
                    if out == ys:
                        return path + [(oi, p)]
                    k = _key(out)
                    if k in seen:
                        continue
                    seen.add(k)
                    nxt.append((out, path + [(oi, p)]))
        nxt.sort(key=lambda t: _dist(t[0]))
        level = nxt[:BEAM]
    return None

_FOUND = _search()

def transform(grid):
    if _FOUND is None:
        raise ValueError("no composition of library operations reproduces the examples")
    g = [r[:] for r in grid]
    for oi, p in _FOUND:
        g = OPS[oi](g, **p)
    return g
'''


def search_source(library: dict[str, Any], pairs: list[list[Any]], beam: int = 60, depth: int = 3) -> str:
    colours = sorted({c for p in pairs for g in p for r in g for c in r})
    ops = library["ops"]
    defs = "\n\n".join(_wrap(i, o["code"]) for i, o in enumerate(ops))
    doms = [_expand_domain(o["domain"], colours) for o in ops]
    body = (SEARCH.replace("__EX__", json.dumps(pairs)).replace("__DOMS__", json.dumps(doms))
            .replace("__BEAM__", str(beam)).replace("__DEPTH__", str(depth))
            .replace("__OPS__", ", ".join(f"_OP{i}" for i in range(len(ops)))))
    return defs + "\n\n" + body


def search(library: dict[str, Any], pairs: list[list[Any]], test_input: Any, beam: int = 60, depth: int = 3):
    """-> (output on test input or None, error)."""
    if not library.get("ops"):
        return None, "empty library"
    res = run_programs([search_source(library, pairs, beam, depth)], [test_input], wall_s=110.0)[0][0]
    return res


__all__ = ["build_library", "search", "search_source", "pipeline_source", "extract_one", "signature"]


# ---------------------------------------------------------------------------------------------- live learner arm
from swm2.carc.ensemble import EnsembleCarcLearner  # noqa: E402


class ComposeCarcLearner(EnsembleCarcLearner):
    """The unchanged ensemble learner, plus: on a task with no live stored program, once >= 2 examples are held,
    the learned-library composition search runs (sandbox, no model call); a program it finds is a member with
    origin "escalated" semantics for submission (submitted without waiting for agreement, as the strong proposer's
    are). Everything else, including derivation when the search finds nothing, is the baseline."""

    def __init__(self, llm: Any, *, library: dict[str, Any] | None = None, beam: int = 40, depth: int = 3,
                 **kw: Any) -> None:
        super().__init__(llm, **kw)
        self.library = library or {"ops": []}
        self.beam, self.depth = int(beam), int(depth)
        self.c["compose_runs"] = 0
        self.c["compose_found"] = 0

    def _try_transfer(self, w: Any) -> bool:
        hit = super()._try_transfer(w)
        if hit or not self.library.get("ops") or getattr(w, "compose_tried", False):
            return hit
        w.compose_tried = True
        self.c["compose_runs"] += 1
        self.c["sandbox_runs"] += 1
        src = search_source(self.library, [list(p) for p in w.pos], self.beam, self.depth)
        m = {"program": src, "lib": "", "desc": "composition of learned operations", "origin": "escalated",
             "compose": True, "slot": self.k, "messages": None, "rounds": 0, "shown": set()}
        self._eval(w, [m])
        if m.get("ok"):
            w.slots[self.k] = m
            w.path.append("compose")
            self.c["compose_found"] += 1
            return True
        return False
