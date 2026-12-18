"""Acquire one task under a fixed budget: model-free composition search over the library, then the model with the
library as callable API, with repair. Returns everything credit assignment needs (nothing is thrown away: the
chosen program, the other verified programs, the near-misses and their failing examples, the library entries shown
and used, and the exact cost)."""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from swm2.carc.sandbox import run_programs

from .library import Library

PY = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)

SYSTEM = """You solve grid puzzles by writing a Python program. A grid is a list of rows of integers 0-9 (colours; \
0 is usually the background). All example pairs of a puzzle follow ONE hidden rule. Find the rule and implement it as

    def transform(grid):
        ...
        return output_grid

It must reproduce every example output exactly and apply the same rule to the test inputs. Use only the Python \
standard library (no numpy); do not print. Think briefly, then give the program in ONE ```python block."""

LIB_NOTE = """

LIBRARY. These verified functions are ALREADY DEFINED in your program's namespace. Call them directly when they fit \
the rule (do not copy or redefine them); write your own code for anything they do not cover:
{api}"""


def render(g: Any) -> str:
    return "\n".join("".join(str(c) for c in r) for r in g)


def shape(g: Any) -> str:
    return f"{len(g)}x{len(g[0])}"


def task_text(pairs: list[list[Any]], tests: list[Any]) -> str:
    ex = "\n\n".join(f"Example {i + 1} input ({shape(x)}):\n{render(x)}\nExample {i + 1} output ({shape(y)}):\n{render(y)}"
                     for i, (x, y) in enumerate(pairs))
    te = "\n\n".join(f"Test input {i + 1} ({shape(x)}):\n{render(x)}" for i, x in enumerate(tests))
    return f"{ex}\n\n{te}"


def program_of(text: str) -> str | None:
    blocks = [b for b in PY.findall(text or "") if "def transform" in b]
    return blocks[-1].strip() if blocks else None


def check(lib_src: str, program: str, pairs: list[list[Any]], tests: list[Any]) -> dict[str, Any]:
    """Run program (with the library source prepended) on demos and tests. -> per-demo ok, errors, test outputs."""
    src = (lib_src + "\n\n" + program) if lib_src else program
    res = run_programs([src], [x for x, _ in pairs] + list(tests))[0]
    demo = res[:len(pairs)]
    oks = [e is None and g == y for (g, e), (_, y) in zip(demo, pairs)]
    dist = []
    for (g, e), (_, y) in zip(demo, pairs):
        if e is not None or g is None:
            dist.append(1.0)
        elif len(g) != len(y) or len(g[0]) != len(y[0]):
            dist.append(1.0)
        else:
            dist.append(sum(a != b for ra, rb in zip(g, y) for a, b in zip(ra, rb)) / (len(y) * len(y[0])))
    return {"ok": all(oks), "oks": oks, "score": sum(oks) + (1 - sum(dist) / len(dist)) / 2,
            "outs": [g for g, _ in demo], "errs": [e for _, e in demo], "test": [g for g, _ in res[len(pairs):]]}


SEARCH = r"""
import json as _json
_EX = __EX__
_DOMS = __DOMS__
_OPS = [__OPS__]
_BEAM, _DEPTH, _MAXSOL = __BEAM__, __DEPTH__, 3

def _valid(g):
    return isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and 0 < len(r) <= 30 and len(r) == len(g[0]) and all(isinstance(c, int) and 0 <= c <= 9 for c in r) for r in g)

def _dist(gs):
    d = 0
    for g, (_, y) in zip(gs, _EX):
        if len(g) != len(y) or len(g[0]) != len(y[0]):
            d += 1000 + abs(len(g) - len(y)) + abs(len(g[0]) - len(y[0]))
        else:
            d += sum(a != b for ra, rb in zip(g, y) for a, b in zip(ra, rb))
    return d

def _search():
    ys = [y for _, y in _EX]
    level = [([x for x, _ in _EX], [])]
    seen = {_json.dumps(level[0][0])}
    sols = []
    for depth in range(_DEPTH):
        nxt = []
        for gs, path in level:
            for oi, op in enumerate(_OPS):
                for pi, p in enumerate(_DOMS[oi]):
                    try:
                        out = [op([r[:] for r in g], **p) for g in gs]
                    except Exception:
                        continue
                    if not all(_valid(o) for o in out):
                        continue
                    if out == ys:
                        sols.append(path + [(oi, pi)])
                        if len(sols) >= _MAXSOL:
                            return sols
                        continue
                    k = _json.dumps(out)
                    if k in seen:
                        continue
                    seen.add(k)
                    nxt.append((out, path + [(oi, pi)]))
        if sols:
            return sols
        nxt.sort(key=lambda t: _dist(t[0]))
        level = nxt[:_BEAM]
    return sols

_SOLS = _search()

def transform(arg):
    k = arg["k"]
    if k >= len(_SOLS):
        raise ValueError("no solution")
    sol = _SOLS[k]
    if arg.get("path"):
        return [[oi // 10, oi % 10, pi // 100, pi // 10 % 10, pi % 10] for oi, pi in sol]
    g = [r[:] for r in arg["grid"]]
    for oi, pi in sol:
        g = _OPS[oi](g, **_DOMS[oi][pi])
    return g
"""


def _expand(dom: dict[str, Any], colours: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{}]
    for k, vs in dom.items():
        vals = colours if vs == "colour" else list(vs)[:12]
        out = [{**o, k: v} for o in out for v in vals]
    return out[:150]


def search(lib: Library, order: list[str], pairs: list[list[Any]], tests: list[Any], *, beam: int = 40,
           depth: int = 3, max_ops: int = 40, time_s: float = 25.0) -> dict[str, Any]:
    """Model-free composition search over the library's stage entries in prior ``order`` (sandboxed; no model
    call). Returns up to 3 solutions (shortest first): their steps (entry names and parameters) and test outputs."""
    names = [n for n in order if lib.entries[n]["kind"] == "stage"][:max_ops]
    if not names:
        return {"found": False, "sols": [], "names": [], "wall": 0.0}
    colours = sorted({c for p in pairs for g in p for r in g for c in r} | {c for t in tests for r in t for c in r})
    doms = [_expand(lib.entries[n].get("domain") or {}, colours) for n in names]
    src = lib.source(names) + "\n\n" + (SEARCH.replace("__EX__", json.dumps(pairs)).replace("__DOMS__", json.dumps(doms))
                                         .replace("__BEAM__", str(beam)).replace("__DEPTH__", str(depth))
                                         .replace("__OPS__", ", ".join(names)))
    args = []
    for k in range(3):
        args.append({"k": k, "path": 1})
        args += [{"k": k, "grid": t} for t in tests] + [{"k": k, "grid": x} for x, _ in pairs]
    t0 = time.time()
    res = run_programs([src], args, wall_s=time_s * 2 + 15, call_s=time_s)[0]
    per = 1 + len(tests) + len(pairs)
    sols = []
    for k in range(3):
        chunk = res[k * per:(k + 1) * per]
        if any(e is not None for _, e in chunk):
            continue
        path = [(names[r[0] * 10 + r[1]], doms[r[0] * 10 + r[1]][r[2] * 100 + r[3] * 10 + r[4]]) for r in chunk[0][0]]
        outs = [g for g, _ in chunk[1:]]
        if outs[len(tests):] == [y for _, y in pairs]:
            sols.append({"steps": path, "test": outs[:len(tests)]})
    return {"found": bool(sols), "sols": sols, "names": names, "wall": round(time.time() - t0, 1)}


class Budget:
    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.calls = 0
        self.usd = 0.0
        self.tin = 0
        self.tout = 0

    def add(self, res: Any) -> None:
        u = getattr(res, "usage", None)
        self.calls += 1
        if u is not None:
            self.usd += float(getattr(u, "cost_usd", 0.0) or 0.0)
            self.tin += int(getattr(u, "prompt_tokens", 0) or 0)
            self.tout += int(getattr(u, "completion_tokens", 0) or 0)


def llm_stage(chat: Any, lib: Library, shown: list[str], pairs: list[list[Any]], tests: list[Any], budget: Budget,
              *, k: int = 2, rounds: int = 5, max_tokens: int = 12000, context: str = "") -> dict[str, Any]:
    """Rounds of k parallel samples; from round 2 one slot repairs the best near-miss so far. Stops after the first
    round that yields a demo-verified program."""
    lib_src = lib.source(shown) if shown else ""
    system = SYSTEM + (LIB_NOTE.format(api=lib.api(shown)) if shown else "")
    user = task_text(pairs, tests)
    if context:
        user = context + "\n\nTHE PUZZLE TO SOLVE NOW:\n\n" + user
    base = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tried: list[dict[str, Any]] = []
    for r in range(rounds):
        if budget.calls >= budget.max_calls:
            break
        n = min(k, budget.max_calls - budget.calls)
        convs = []
        best = max((t for t in tried if t.get("res")), key=lambda t: t["res"]["score"], default=None)
        for i in range(n):
            if i == 0 and best is not None and r > 0:
                bad = next(j for j, ok in enumerate(best["res"]["oks"]) if not ok)
                e = best["res"]["errs"][bad]
                g = best["res"]["outs"][bad]
                fb = (f"Your program is wrong on example {bad + 1}: " +
                      (f"error {e}" if e else f"it returned\n{render(g)}\nbut the expected output is\n{render(pairs[bad][1])}")
                      + "\nRethink the rule if needed and give the corrected program in one ```python block.")
                convs.append(best["msgs"] + [{"role": "assistant", "content": best["text"]}, {"role": "user", "content": fb}])
            else:
                convs.append(list(base))

        def one(msgs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Any]:
            try:
                return msgs, chat(msgs, max_tokens=max_tokens)
            except RuntimeError as e:  # e.g. a refused request: a failed sample, never a silent retry elsewhere
                if type(e).__name__ in ("BudgetExceeded", "ModelMismatch") or "model mismatch" in str(e):
                    raise
                from types import SimpleNamespace as NS
                return msgs, NS(text="", usage=None, error=str(e)[:200])
        with ThreadPoolExecutor(max_workers=n) as ex:
            outs = list(ex.map(one, convs))
        got = []
        for msgs, res in outs:
            budget.add(res)
            text = getattr(res, "text", "") or ""
            prog = program_of(text)
            item = {"round": r, "msgs": msgs, "text": text, "program": prog, "repair": msgs is not base and len(msgs) > 2}
            if prog:
                item["res"] = check(lib_src, prog, pairs, tests)
            tried.append(item)
            got.append(item)
        if any(t.get("res", {}).get("ok") for t in got):
            break
    for t in tried:
        t.pop("msgs", None)
    return {"tried": tried, "lib_src_names": shown}


def vote(cands: list[list[Any]], n_tests: int) -> list[list[Any]]:
    """cands: list of per-test output lists (one per verified program, best first). -> per test input, up to 3
    distinct predictions ordered by vote count then rank."""
    preds = []
    for i in range(n_tests):
        tally: dict[str, list[Any]] = {}
        for rank, c in enumerate(cands):
            g = c[i] if i < len(c) else None
            if g is None:
                continue
            key = json.dumps(g)
            if key not in tally:
                tally[key] = [0, rank, g]
            tally[key][0] += 1
        preds.append([v[2] for v in sorted(tally.values(), key=lambda v: (-v[0], v[1]))][:3])
    return preds


__all__ = ["search", "llm_stage", "check", "vote", "Budget", "task_text", "SYSTEM"]


GROUND = r"""
_EX = __EX__
_DOMS = __DOMS__
_OPS = [__OPS__]

def _d(g, y):
    if not (isinstance(g, list) and g and isinstance(g[0], list)):
        return None
    if len(g) != len(y) or len(g[0]) != len(y[0]):
        return 1.0
    return sum(a != b for ra, rb in zip(g, y) for a, b in zip(ra, rb)) / (len(y) * len(y[0]))

def transform(arg):
    i = arg["op"]
    best = 0
    for p in _DOMS[i]:
        gains = []
        for x, y in _EX:
            try:
                o = _OPS[i]([r[:] for r in x], **p)
            except Exception:
                gains = None
                break
            d0, d1 = _d(x, y), _d(o, y)
            if d1 is None:
                gains = None
                break
            # constructive: some cell becomes a correct NON-background value it did not have (or the demo is exact);
            # merely erasing cells does not count as evidence of relevance
            if o != y:
                bg = max(range(10), key=lambda c: sum(r.count(c) for r in y))
                oy = len(o) == len(y) and len(o[0]) == len(y[0])
                xy = len(x) == len(y) and len(x[0]) == len(y[0])
                if not oy or not any(o[r][c] == y[r][c] != bg and (not xy or x[r][c] != y[r][c])
                                     for r in range(len(y)) for c in range(len(y[0]))):
                    gains = None
                    break
            gains.append((d0 - d1) / d0 if d0 > 0 else (0.0 if d1 == 0 else -1.0))
        if gains and min(gains) > 0:
            best = max(best, min(9, 1 + int(8 * sum(gains) / len(gains))))
    return [[best]]
"""


def ground(lib: Library, names: list[str], pairs: list[list[Any]], tests: list[Any], time_s: float = 20.0) -> dict[str, int]:
    """Behavioural relevance of each stage to THIS task: 0 = for no parameter value does it move every demo input
    closer to its output; 1-9 = it does (higher = more of the way). Retrieval in solution space, not by look."""
    stages = [n for n in names if lib.entries[n]["kind"] == "stage"]
    if not stages:
        return {}
    colours = sorted({c for p in pairs for g in p for r in g for c in r} | {c for t in tests for r in t for c in r})
    doms = [_expand(lib.entries[n].get("domain") or {}, colours) for n in stages]
    src = lib.source(stages) + "\n\n" + (GROUND.replace("__EX__", json.dumps(pairs)).replace("__DOMS__", json.dumps(doms))
                                          .replace("__OPS__", ", ".join(stages)))
    res = run_programs([src], [{"op": i} for i in range(len(stages))], wall_s=time_s + 10, call_s=time_s)[0]
    return {n: (g[0][0] if e is None and g else 0) for n, (g, e) in zip(stages, res)}
