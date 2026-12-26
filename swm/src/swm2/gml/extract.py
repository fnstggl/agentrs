"""Offline consolidation of a frozen CARC state into mechanism schemas (GML layer; no benchmark feedback is used).

For every task with a verified ensemble, the model is shown the verified program, the rule it states and a few of the
task's stored example pairs, and asked for the MECHANISM: a parameterised ``infer(pairs)`` / ``apply(grid, params)``
pair in terms of roles, with every task-specific value inferred from the pairs. The reply is admitted only if, in the
sandbox, on the task's whole stored suite:
  * contract: ``apply(x, infer(all pairs)) == y`` for every pair, and
  * leave-one-out generalisation: ``apply(x_i, infer(pairs without i)) == y_i`` for at least 3 of every 4 held-out
    pairs (at most ``LOO_MAX`` of them),
with up to ``repairs`` follow-up replies showing the failures. Then each admitted schema is run on every OTHER task's
suite (``cross_full``: the tasks it fully explains). Only stored, verified experience is used; never a reference
solution.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from swm2.carc.ensemble import cell_diff
from swm2.carc.learner import _clip, render, shape
from swm2.carc.sandbox import run_programs

from .mechanisms import NAME, MechanismStore, harness

LOO_MAX = 4
SYSTEM = """You turn a solution of ONE grid task into a reusable MECHANISM. A grid is a list of rows of integers 0-9 \
(digits run together, one row per line). You are given a program VERIFIED on every example of its task, the rule it \
implements and some of the task's example pairs. Other, DIFFERENT tasks may be built on the same mechanism with other \
colours, sizes, shapes, positions, counts or directions. Abstract it:

- Describe the mechanism with ROLES (e.g. background, objects = connected components, marker cell, frame, separator \
line, template, axis of symmetry) and RELATIONS between them, not with this task's particular values.
- Write Python (standard library only, no printing, no randomness) defining exactly two top-level functions (you may \
define nested helpers inside them):
    def infer(pairs):        # pairs: list of [input_grid, output_grid]
        ...                   # return a dict of parameters inferred FROM THE PAIRS (which colour plays which role, \
scale, direction, ...), or None when these pairs cannot be an instance of this mechanism
    def apply(grid, params):  # return the output grid for this input under the mechanism with these parameters
- NO task-specific constant in the code unless infer() derives it from the pairs (do not hard-code a colour, size or \
position: infer it). infer() must work from as few as 2 pairs.
- Keep it general but faithful: applied with the parameters inferred from this task's pairs it must reproduce every \
pair of this task.

Reply with ONE JSON object and nothing else:
{"name": "<3-6 general words>", "roles": "<the roles>", "relations": "<how the output follows from the roles>",
 "params": "<each parameter and how infer() determines it>", "invariants": "<what is preserved>",
 "applicability": "<observable signs that a new task is an instance>", "falsifiers": "<what in examples rules it out>",
 "code": "<the Python source with infer and apply>"}"""

_JSON = re.compile(r"\{.*\}", re.S)


def _parse(text: str) -> dict[str, Any] | None:
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict) or "def infer" not in str(obj.get("code", "")) or "def apply" not in str(obj.get("code", "")):
        return None
    return obj


def verify(code: str, suite: list[list[Any]]) -> dict[str, Any]:
    """Contract and leave-one-out on a task's suite (two sandbox runs)."""
    n = len(suite)
    res = run_programs([harness(code, suite)], [p[0] for p in suite])[0]
    contract = all(e is None and g == p[1] for (g, e), p in zip(res, suite))
    loo_idx = list(range(min(n, LOO_MAX))) if n >= 3 else []
    loo_ok = 0
    fails = [(i, g, e) for i, ((g, e), p) in enumerate(zip(res, suite)) if not (e is None and g == p[1])]
    if loo_idx:
        srcs = [harness(code, suite, loo=i) for i in loo_idx]
        per = run_programs(srcs, [p[0] for p in suite])
        for i, outs in zip(loo_idx, per):
            g, e = outs[i]
            if e is None and g == suite[i][1]:
                loo_ok += 1
            elif contract and len(fails) < 2:
                fails.append((i, g, e if e else "held out: parameters inferred from the OTHER pairs do not predict it"))
    need = (3 * len(loo_idx) + 3) // 4
    return {"contract": contract, "loo": [loo_ok, len(loo_idx)], "ok": contract and loo_ok >= need,
            "fails": fails[:3]}


def _feedback(v: dict[str, Any], suite: list[list[Any]]) -> str:
    out = []
    if not v["contract"]:
        out.append("With the parameters infer() returns for ALL pairs, apply() does not reproduce every pair:")
    else:
        out.append(f"It reproduces the pairs when fitted on all of them, but with one pair held out the parameters "
                   f"inferred from the others predict only {v['loo'][0]} of {v['loo'][1]} held-out pairs: some "
                   "parameter is not really inferred from the data, or infer() needs fewer assumptions:")
    for i, g, e in v["fails"]:
        p = suite[i]
        out.append(f"Example {i + 1} input ({shape(p[0])}):\n{render(p[0])}\n" + cell_diff(f"example {i + 1}", g, e, p[1])
                   + f"\nExpected output:\n{render(p[1])}")
    out.append("Correct the mechanism. Reply with the whole JSON object again.")
    return "\n\n".join(out)


def extract_one(llm: Any, chat: Any, task: str, ens: list[dict[str, Any]], suite: list[list[Any]],
                repairs: int = 2, show: int = 3) -> dict[str, Any]:
    prog = ens[0]
    lib = prog.get("lib") or ""
    called = [n for n in re.findall(r"^def (\w+)\(", lib, re.M) if re.search(rf"\b{n}\s*\(", prog["program"])]
    libtxt = ("\n\nIt calls these library functions (defined before it runs):\n```python\n" + _clip(lib, 80)
              + "\n```") if called else ""
    user = (f"RULE: {prog.get('desc') or '(not stated)'}\n\nVERIFIED PROGRAM:\n```python\n{_clip(prog['program'], 120)}"
            f"\n```{libtxt}\n\nSome example pairs of the task ({len(suite)} are known; the mechanism is checked on all):"
            "\n\n" + "\n\n".join(f"Example {i + 1} input ({shape(p[0])}):\n{render(p[0])}\nExample {i + 1} output "
                                 f"({shape(p[1])}):\n{render(p[1])}" for i, p in enumerate(suite[:show])))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    log: list[dict[str, Any]] = []
    for attempt in range(1 + repairs):
        text, _cut = chat(msgs)
        obj = _parse(text)
        if obj is None:
            log.append({"attempt": attempt, "parse": False})
            msgs = msgs + [{"role": "assistant", "content": text or "(empty)"},
                           {"role": "user", "content": "Reply with ONE JSON object holding all the keys, with infer "
                                                       "and apply defined in \"code\"."}]
            continue
        v = verify(str(obj["code"]), suite)
        log.append({"attempt": attempt, "parse": True, "contract": v["contract"], "loo": v["loo"], "ok": v["ok"]})
        if v["ok"]:
            name = " ".join(str(obj.get("name", "mechanism")).split())[:60]
            return {"ok": True, "log": log, "schema": {
                "name": name, "roles": str(obj.get("roles", ""))[:400], "relations": str(obj.get("relations", ""))[:500],
                "params": str(obj.get("params", ""))[:400], "invariants": str(obj.get("invariants", ""))[:300],
                "applicability": str(obj.get("applicability", ""))[:300],
                "falsifiers": str(obj.get("falsifiers", ""))[:300], "code": str(obj["code"]).rstrip(),
                "origin": task, "evidence": {"contract": True, "loo": v["loo"], "suite": len(suite)}}}
        msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": _feedback(v, suite)}]
    return {"ok": False, "log": log}


def extract(state: dict[str, Any], chat_factory: Any, *, parallel: int = 5, repairs: int = 2) -> tuple[dict, dict]:
    """``state``: CARC stores. ``chat_factory()`` -> ``chat(messages) -> (text, cut)``. -> (mechanism store state,
    report with counts only per task ordinal)."""
    tasks = [t for t in state.get("ens", {}) if state["ens"][t] and len(state["demos"].get(t, [])) >= 2]
    jobs = [(t, state["ens"][t], [list(p) for p in state["demos"][t]]) for t in tasks]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        outs = list(ex.map(lambda j: extract_one(None, chat_factory(), *j, repairs=repairs), jobs))
    store = MechanismStore()
    ids: dict[str, str] = {}
    for (t, _, _), o in zip(jobs, outs):
        if o["ok"]:
            ids[t] = store.add(o["schema"])
    # specificity: every admitted schema on every other task's suite (one sandbox run per schema)
    for t, mid in ids.items():
        m = store.state["mechs"][mid]
        others = [(u, [list(p) for p in state["demos"][u]]) for u in state["demos"] if u != t and state["demos"][u]]
        full = []
        for u, suite in others:
            res = run_programs([harness(m["code"], suite)], [p[0] for p in suite])[0]
            if all(e is None and g == p[1] for (g, e), p in zip(res, suite)):
                full.append(u)
        m["evidence"]["cross_full"] = full
    order = {t: i for i, t in enumerate(state.get("ens", {}))}
    report = {"tasks": len(jobs), "admitted": len(ids),
              "per_task": [{"task": order[t], "ok": o["ok"], "attempts": len(o["log"]),
                            "log": o["log"]} for (t, _, _), o in zip(jobs, outs)],
              "cross_full": {store.state["mechs"][mid]["alias"]: len(store.state["mechs"][mid]["evidence"]["cross_full"])
                             for mid in ids.values()}}
    return store.state, report


__all__ = ["extract", "extract_one", "verify", "SYSTEM"]
