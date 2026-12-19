"""Part-based acquisition: the system's OWN way of solving changes with experience.

A task is decomposed against its demonstrations, PART BY PART, each part verified on its own:
  selection  which objects change          -> a (segmenter, predicate[, negation]) that reproduces exactly the
                                                changed objects on every demonstration
  action     what happens to them           -> an action that, applied to the selected objects (apply_rule),
                                                reproduces every output
Known parts are reused with NO model call. The model is asked only for the MISSING part, as a narrow question at low
effort ("write the predicate that is true exactly for these objects" / "write the action that turns these selected
objects into these"); its answer is verified as that part and immediately becomes a library part that composes with
every earlier part. Full program generation is only the fallback. Learning is part-level: every admitted part was
verified on data; every reuse on another task is counted (evidence of generality).
"""
from __future__ import annotations

import json
from typing import Any

from swm2.carc.sandbox import run_programs

from .learn import _sig
from .library import Library
from .objrule import COMBINATORS, rule_program
from .solve import _expand, render, shape

PROBE = r'''
_EX = __EX__
_SEG = [__SEG__]
_PRED = [__PRED__]
_PD = __PD__
def _changed(x, y, objs):
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        return None
    return frozenset(i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o))
def transform(arg):
    out = []
    for si, seg in enumerate(_SEG):
        try:
            OB = [seg([r[:] for r in x]) for x, _ in _EX]
        except Exception:
            continue
        tgt = [_changed(x, y, o) for (x, y), o in zip(_EX, OB)]
        if any(t is None for t in tgt) or not any(tgt) or all(len(t) == len(o) for t, o in zip(tgt, OB)):
            continue
        if arg.get("targets"):
            out.append([si, 0, 0, 0])
            continue
        for pi, pred in enumerate(_PRED):
            for ppi, pp in enumerate(_PD[pi]):
                try:
                    sel = [frozenset(i for i, ob in enumerate(o) if pred(ob, o, x, **pp)) for (x, _), o in zip(_EX, OB)]
                except Exception:
                    continue
                if sel == tgt:
                    out.append([si, pi, ppi, 0])
                elif [frozenset(range(len(o))) - s for s, o in zip(sel, OB)] == tgt:
                    out.append([si, pi, ppi, 1])
                if len(out) >= 6:
                    break
            if len(out) >= 6:
                break
    rows = [[a // 10, a % 10, b // 10, b % 10, c // 10, c % 10, d] for a, b, c, d in out[:8]] or [[0] * 7]
    return rows if out else [[9] * 7]
'''

ACT = r'''
_EX = __EX__
_ACT = [__ACT__]
_AD = __AD__
def transform(arg):
    for ai, act in enumerate(_ACT):
        for api, ap in enumerate(_AD[ai]):
            try:
                if all(apply_rule([r[:] for r in x], __SEG__, __PRED__, act, __SP__, __PP__, ap, __NEG__) == y for x, y in _EX):
                    return [[ai // 10, ai % 10, api // 10, api % 10]]
            except Exception:
                continue
    return [[9, 9, 9, 9]]
'''

ASK_PRED = """A grid puzzle (rows of digits 0-9). Segment each input with {seg}(grid) (objects = lists of (row, col, colour)). \
In every example, the objects that CHANGE between input and output are listed below. Write ONE function

    def {name}(obj, objs, grid):   # -> bool

that is True exactly for the changing objects and False for all others, in EVERY example, for a reason that would also \
hold for new inputs of the same puzzle (a property of the object, possibly relative to the other objects or the grid). \
Standard library only. Reply with ONE ```python block.

{body}"""

ASK_ACT = """A grid puzzle (rows of digits 0-9). Segment each input with {seg}(grid) (objects = lists of (row, col, colour)); \
the objects for which {pred}(obj, objs, grid{pp}) is {truth} are SELECTED (listed below) -- this selection is verified \
on every example. Every output is produced by applying ONE action to each selected object in turn:

    out = copy of input; for each selected obj: out = {name}(out, obj, objs)

Write that action

    def {name}(grid, obj, objs):   # -> a NEW grid (do not modify the input)

so that this reproduces EVERY output exactly. It may use the object's cells, the other objects and the grid (e.g. \
recolour, delete, move or extend until something stops it, fill). Standard library only. Reply with ONE ```python block.

{body}"""


def _dec(row: list[int]) -> tuple[int, int, int, int]:
    """[flag, r1 tens, r1 ones, r2 tens, r2 ones, c1 tens, c1 ones, c2 tens, c2 ones] -> (r1, r2, c1, c2): numbers
    travel as digit pairs because the sandbox only returns grids of digits 0-9."""
    d = row[1:9]
    return d[0] * 10 + d[1], d[2] * 10 + d[3], d[4] * 10 + d[5], d[6] * 10 + d[7]


class PartEngine:
    """Decompose -> reuse known parts -> ask narrowly for the missing part -> fall back to full generation."""

    def __init__(self, lib: Library, chat_low: Any, chat_full: Any, *, full_calls: int = 10, fallback: Any = None) -> None:
        """Every verified part is admitted into `lib`. For a FROZEN evaluation give each task its own copy of the
        library (parts invented for one held-out task are then never carried to the next)."""
        self.lib, self.low, self.full, self.full_calls = lib, chat_low, chat_full, full_calls
        self.fallback = fallback  # optional: callable(key) -> cached memoryless record for the same task
        self.require_record = False  # True: reuse only parts whose generalisation record is good (part_reliability)
        self.agree = False           # True: a narrow answer is accepted only if two independent answers agree on tests

    # ------------------------------------------------------------------ sandbox helpers
    def _segs(self) -> list[str]:
        return [n for n, e in self.lib.entries.items() if e["kind"] == "objects" and not e.get("retired")]

    def _preds(self) -> list[str]:
        ps = [n for n, e in self.lib.entries.items() if e["kind"] == "predicate" and not e.get("retired")]
        if self.require_record:
            ps = sorted((n for n in ps if reliable(self.lib, n) > 0), key=lambda n: -reliable(self.lib, n))
        return ps

    def _acts(self) -> list[str]:
        acs = [n for n, e in self.lib.entries.items() if e["kind"] == "action" and not e.get("retired")]
        if self.require_record:
            acs = sorted((n for n in acs if reliable(self.lib, n) > 0), key=lambda n: -reliable(self.lib, n))
        return acs

    def selections(self, pairs: list, colours: list[int], targets_only: bool = False) -> list[dict[str, Any]]:
        segs, preds = self._segs(), self._preds()
        if not segs or (not preds and not targets_only):
            return []
        pd = [_expand(self.lib.entries[n].get("domain") or {}, colours)[:40] for n in preds]
        src = self.lib.source(segs + preds) + "\n\n" + (PROBE.replace("__EX__", json.dumps(pairs)).replace("__SEG__", ", ".join(segs))
                                                       .replace("__PRED__", ", ".join(preds) if preds else "")
                                                       .replace("__PD__", json.dumps(pd)))
        g, e = run_programs([src], [{"targets": targets_only}], wall_s=120, call_s=90)[0][0]
        if e is not None or not g or g[0][0] == 9:
            return []
        out = []
        for a1, a0, b1, b0, c1, c0, neg in g:
            si, pi, ppi = a1 * 10 + a0, b1 * 10 + b0, c1 * 10 + c0
            if si >= len(segs):
                continue
            if targets_only:
                out.append({"seg": segs[si]})
            elif pi < len(preds) and ppi < len(pd[pi]):
                out.append({"seg": segs[si], "pred": preds[pi], "pp": pd[pi][ppi], "neg": bool(neg)})
        return out

    def find_action(self, pairs: list, m: dict[str, Any], colours: list[int]) -> dict[str, Any] | None:
        acts = self._acts()
        if not acts:
            return None
        ad = [_expand(self.lib.entries[n].get("domain") or {}, colours)[:60] for n in acts]
        src = (self.lib.source(acts + [m["seg"], m["pred"]]) + "\n\n" + COMBINATORS + "\n\n" +
               ACT.replace("__EX__", json.dumps(pairs)).replace("__ACT__", ", ".join(acts)).replace("__AD__", json.dumps(ad))
               .replace("__SEG__", m["seg"]).replace("__PRED__", m["pred"]).replace("__SP__", "{}")
               .replace("__PP__", json.dumps(m["pp"])).replace("__NEG__", str(m["neg"])))
        g, e = run_programs([src], [{}], wall_s=120, call_s=90)[0][0]
        if e is not None or not g or g[0][0] == 9:
            return None
        ai, api = g[0][0] * 10 + g[0][1], g[0][2] * 10 + g[0][3]
        return {"act": acts[ai], "ap": ad[ai][api]}

    # ------------------------------------------------------------------ narrow questions
    def _admit(self, name: str, kind: str, code: str, key: str) -> str | None:
        f = {"name": name, "kind": kind, "doc": f"learned on {key}", "code": code, "domain": {}}
        sig = _sig(f, self.lib.source())
        if not sig:
            return None
        n, _ = self.lib.admit({**f, "sig": sig}, origin=key, step=0)
        self.lib.entries[n]["deps"] = self.lib.deps_of(code, n)
        return n

    def ask(self, prompt: str, name: str, check, cost: dict[str, float], tries: int = 2) -> str | None:
        msgs = [{"role": "user", "content": prompt}]
        for _ in range(tries):
            try:
                r = self.low(msgs, max_tokens=12000)
            except RuntimeError as e:
                if type(e).__name__ in ("BudgetExceeded", "ModelMismatch"):
                    raise
                cost["calls"] += 1
                return None
            cost["calls"] += 1
            cost["usd"] += float(getattr(getattr(r, "usage", None), "cost_usd", 0.0) or 0.0)
            cost["tout"] += int(getattr(getattr(r, "usage", None), "completion_tokens", 0) or 0)
            import re
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", getattr(r, "text", "") or "", re.S)
            code = next((b for b in blocks if f"def {name}" in b), None)
            if code is None:
                msgs += [{"role": "assistant", "content": getattr(r, "text", "") or ""},
                         {"role": "user", "content": f"Reply with ONE ```python block defining {name}."}]
                continue
            ok, fb = check(code)
            if ok:
                return code
            msgs += [{"role": "assistant", "content": getattr(r, "text", "") or ""},
                     {"role": "user", "content": fb + " Fix it; reply with ONE ```python block."}]
        return None

    # ------------------------------------------------------------------ acquisition
    def acquire(self, key: str, pairs: list, tests: list) -> dict[str, Any]:
        self._tests = tests
        colours = sorted({c for p in pairs for g in p for r in g for c in r})
        cost = {"calls": 0, "usd": 0.0, "tout": 0}
        rec: dict[str, Any] = {"key": key, "path": "full", "verified": False}
        same_shape = all(len(x) == len(y) and len(x[0]) == len(y[0]) for x, y in pairs)
        matches = self.selections(pairs, colours) if same_shape else []
        rec["selection_matched"] = bool(matches)
        # 1. known selection + known action: zero model calls
        for m in matches[:4]:
            a = self.find_action(pairs, m, colours)
            if a:
                return self._finish(rec, {**m, **a, "kind": "rule"}, tests, cost, "parts")
        # 2. known selection, missing action: one narrow question
        if matches and same_shape:
            m = matches[0]
            res = self._narrow_action(key, pairs, m, cost)
            if res:
                return self._finish(rec, {**m, **res, "kind": "rule"}, tests, cost, "narrow_action")
        # 3. no known selection: narrow question for the predicate, then the action
        if same_shape and not matches:
            for t in self.selections(pairs, colours, targets_only=True)[:1]:
                pred = self._narrow_pred(key, pairs, t["seg"], cost)
                if pred:
                    m = {"seg": t["seg"], "pred": pred, "pp": {}, "neg": False}
                    a = self.find_action(pairs, m, colours)
                    if a:
                        return self._finish(rec, {**m, **a, "kind": "rule"}, tests, cost, "narrow_pred")
                    res = self._narrow_action(key, pairs, m, cost)
                    if res:
                        return self._finish(rec, {**m, **res, "kind": "rule"}, tests, cost, "narrow_pred_action")
        # 4. fallback: full generation at full effort (the memoryless procedure)
        if self.fallback is not None:
            cached = self.fallback(key)
            if cached is not None:
                rec.update(cost, path="full", verified=cached["verified"], program=cached["program"],
                           test_outs=cached["test_outs"], cached_fallback=True,
                           calls=cost["calls"] + cached["calls"], usd=cost["usd"] + cached["usd"], tout=cost["tout"] + cached["tout"])
                return rec
        from .solve import Budget, llm_stage
        b = Budget(self.full_calls)
        st = llm_stage(self.full, Library(), [], pairs, tests, b, k=2, rounds=5)
        cost["calls"] += b.calls
        cost["usd"] += b.usd
        cost["tout"] += b.tout
        ver = sorted([t for t in st["tried"] if t.get("res", {}).get("ok")], key=lambda t: len(t["program"]))
        rec.update(cost, path="full", verified=bool(ver), program=ver[0]["program"] if ver else None,
                   test_outs=ver[0]["res"]["test"] if ver else None)
        return rec

    def _narrow_action(self, key: str, pairs: list, m: dict[str, Any], cost: dict[str, float]) -> dict[str, Any] | None:
        name = f"act_{len(self.lib.entries)}_{abs(hash(key)) % 997}"
        pp = "".join(f", {k}={json.dumps(v)}" for k, v in m["pp"].items())
        sel_desc = self._sel_desc(pairs, m)
        prompt = ASK_ACT.format(seg=m["seg"], pred=m["pred"], pp=pp, truth="False" if m["neg"] else "True", name=name,
                                body=sel_desc)
        base = self.lib.source([m["seg"], m["pred"]]) + "\n\n" + COMBINATORS

        def check(code: str):
            src = base + "\n\n" + code + (f"\n\ndef transform(grid):\n    return apply_rule(grid, {m['seg']}, {m['pred']}, {name}, {{}}, "
                                          f"{json.dumps(m['pp'])}, {{}}, {m['neg']})")
            res = run_programs([src], [x for x, _ in pairs])[0]
            bad = next((i for i, ((g, e), (_, y)) in enumerate(zip(res, pairs)) if not (e is None and g == y)), None)
            if bad is None:
                return True, ""
            g, e = res[bad]
            return False, f"Applied to the selected objects, it does not reproduce example {bad + 1}: " + (f"error {e}" if e else f"got\n{render(g)}")
        code = self.ask(prompt, name, check, cost)
        if not code:
            return None
        if self.agree:
            code2 = self.ask(prompt, name, check, cost)
            if not code2 or not self._same_on(base, code, code2, name, m, getattr(self, "_tests", [])):
                return None
        n = self._admit(name, "action", code, key)
        return {"act": n or name, "ap": {}, "_code": code}

    def _same_on(self, base: str, c1: str, c2: str, name: str, m: dict[str, Any], tests: list) -> bool:
        call = (f"\n\ndef transform(grid):\n    return apply_rule(grid, {m['seg']}, {m['pred']}, {name}, {{}}, "
                f"{json.dumps(m['pp'])}, {{}}, {m['neg']})")
        r1 = run_programs([base + "\n\n" + c1 + call], list(tests))[0]
        r2 = run_programs([base + "\n\n" + c2 + call], list(tests))[0]
        return all(e1 is None and e2 is None and g1 == g2 for (g1, e1), (g2, e2) in zip(r1, r2))

    def _narrow_pred(self, key: str, pairs: list, seg: str, cost: dict[str, float]) -> str | None:
        name = f"pred_{len(self.lib.entries)}_{abs(hash(key)) % 997}"
        desc = self._changed_desc(pairs, seg)
        if not desc:
            return None
        prompt = ASK_PRED.format(seg=seg, name=name, body=desc)
        base = self.lib.source([seg])

        def check(code: str):
            src = base + "\n\n" + code + (
                f"\n\ndef transform(grid_pair):\n    x, y = grid_pair\n    objs = {seg}(x)\n"
                f"    ch = [i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o)]\n"
                f"    sel = [i for i, o in enumerate(objs) if {name}(o, objs, x)]\n    return [[1 if sel == ch else 0]]")
            res = run_programs([src], [[x, y] for x, y in pairs])[0]
            if all(e is None and g == [[1]] for g, e in res):
                return True, ""
            return False, "It does not select exactly the changing objects in every example."
        code = self.ask(prompt, name, check, cost)
        if not code:
            return None
        return self._admit(name, "predicate", code, key)

    def _sel_desc(self, pairs: list, m: dict[str, Any]) -> str:
        src = self.lib.source([m["seg"], m["pred"]]) + (
            f"\n\ndef transform(x):\n    objs = {m['seg']}(x)\n"
            f"    sel = [o for o in objs if bool({m['pred']}(o, objs, x, **{json.dumps(m['pp'])})) != {m['neg']}]\n"
            "    out = []\n    for o in sel[:30]:\n        rs = [r for r, _, _ in o]; cs = [c for _, c, _ in o]\n"
            "        v = [1, min(rs), max(rs), min(cs), max(cs)]\n"
            "        out.append([v[0]] + [d for n in v[1:] for d in divmod(n, 10)])\n    return out or [[0] * 9]")
        res = run_programs([src], [x for x, _ in pairs])[0]
        parts = []
        for k, ((x, y), (g, e)) in enumerate(zip(pairs, res)):
            part = f"Example {k + 1} input ({shape(x)}):\n{render(x)}\nExample {k + 1} output ({shape(y)}):\n{render(y)}"
            if e is None and g:
                boxes = [_dec(row) for row in g if row[0] == 1]
                part += f"\nSelected objects in example {k + 1} (row range, col range):\n" + "\n".join(
                    f"  rows {a}-{b}, cols {c}-{d}" for a, b, c, d in boxes)
            parts.append(part)
        return "\n\n".join(parts)

    def _changed_desc(self, pairs: list, seg: str) -> str:
        src = self.lib.source([seg]) + (
            f"\n\ndef transform(xy):\n    x, y = xy\n    objs = {seg}(x)\n    out = []\n"
            "    for o in objs[:30]:\n        rs = [r for r, _, _ in o]; cs = [c for _, c, _ in o]\n"
            "        ch = 1 if any(y[r][c] != v for r, c, v in o) else 0\n"
            "        v = [min(rs), max(rs), min(cs), max(cs)]\n"
            "        out.append([ch] + [d for n in v for d in divmod(n, 10)])\n    return out or [[9] * 9]")
        res = run_programs([src], [[x, y] for x, y in pairs])[0]
        if any(e is not None for _, e in res):
            return ""
        parts = []
        for k, ((x, y), (g, _)) in enumerate(zip(pairs, res)):
            ch = [f"rows {a}-{b}, cols {c}-{d}" for a, b, c, d in (_dec(r) for r in g if r[0] == 1)]
            un = [f"rows {a}-{b}, cols {c}-{d}" for a, b, c, d in (_dec(r) for r in g if r[0] == 0)]
            parts.append(f"Example {k + 1} input ({shape(x)}):\n{render(x)}\nExample {k + 1} output ({shape(y)}):\n{render(y)}\n"
                         f"CHANGING objects: {'; '.join(ch) or 'none'}\nUNCHANGED objects: {'; '.join(un) or 'none'}")
        return "\n\n".join(parts)

    def _finish(self, rec: dict[str, Any], rule: dict[str, Any], tests: list, cost: dict[str, float], path: str) -> dict[str, Any]:
        step = {"kind": "rule", "seg": rule["seg"], "pred": rule["pred"], "pp": rule["pp"], "neg": rule["neg"],
                "act": rule["act"], "ap": rule["ap"], "sp": {}}
        prog = rule_program(step)
        extra = rule.get("_code", "") if rule["act"] not in self.lib.entries else ""
        src = self.lib.source([rule["seg"], rule["pred"]] + ([rule["act"]] if rule["act"] in self.lib.entries else [])) \
            + "\n\n" + COMBINATORS + "\n\n" + extra + "\n\n" + prog
        outs = run_programs([src], list(tests))[0]
        rec.update(cost, path=path, verified=True, program=prog, test_outs=[g for g, _ in outs], rule=step,
                   parts=[rule["seg"], rule["pred"], rule["act"]])
        for n in (rule["pred"], rule["act"]):
            if n in self.lib.entries and rec["key"] not in self.lib.entries[n]["stats"]["used_tasks"]:
                self.lib.entries[n]["stats"]["used_tasks"].append(rec["key"])
        return rec


__all__ = ["PartEngine"]


# ------------------------------------------------------------------------------------------- part reliability
CHECK = r'''
_EX = __EX__
_M = __M__
def _changed(x, y, objs):
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        return None
    return frozenset(i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o))
def transform(arg):
    out = []
    for seg, pred, pp, neg, act, ap in _M:
        S, P = globals()[seg], globals()[pred]
        try:
            ok = True
            for x, y in _EX:
                objs = S([r[:] for r in x])
                sel = frozenset(i for i, o in enumerate(objs) if bool(P(o, objs, x, **pp)) != neg)
                if sel != _changed(x, y, objs):
                    ok = False
                    break
            sel_ok = 1 if ok else 0
            full_ok = 0
            if ok and act:
                full_ok = 1 if all(apply_rule([r[:] for r in x], S, P, globals()[act], {}, pp, ap, neg) == y for x, y in _EX) else 0
        except Exception:
            sel_ok, full_ok = 0, 0
        out.append([sel_ok, full_ok])
    return out or [[0, 0]]
'''


def part_reliability(eng: "PartEngine", tasks: dict[str, tuple[list, list[list]]], reset: bool = True) -> dict[str, Any]:
    """Label-free generalisation record of every stored part: for each experienced task, every (segmenter, predicate)
    [+ action] that fits its MAIN demonstrations is re-checked on the task's ALTERNATIVE demonstration sets
    (demonstrations only, never test answers). Records stats gen_ok / gen_n on the predicates and actions."""
    lib = eng.lib
    for n in lib.entries:  # reset=False: accumulate (incremental re-calibration on newly experienced tasks)
        if reset or "gen_n" not in lib.entries[n]["stats"]:
            lib.entries[n]["stats"]["gen_ok"] = 0
            lib.entries[n]["stats"]["gen_n"] = 0
    rep = {"tasks": 0, "matches": 0, "checks": 0}
    for key, (main, alts) in tasks.items():
        colours = sorted({c for p in main for g in p for r in g for c in r})
        ms = eng.selections(main, colours)
        if not ms:
            continue
        rep["tasks"] += 1
        rows = []
        for m in ms[:6]:
            a = eng.find_action(main, m, colours)
            rows.append([m["seg"], m["pred"], m["pp"], m["neg"], a["act"] if a else None, a["ap"] if a else {}])
        rep["matches"] += len(rows)
        names = sorted({r[0] for r in rows} | {r[1] for r in rows} | {r[4] for r in rows if r[4]})
        for alt in alts:
            src = lib.source(names) + "\n\n" + COMBINATORS + "\n\n" + CHECK.replace("__EX__", json.dumps(alt)).replace("__M__", repr(rows))
            g, e = run_programs([src], [{}], wall_s=60, call_s=40)[0][0]
            if e is not None or not g:
                continue
            for (seg, pred, pp, neg, act, ap), (sel_ok, full_ok) in zip(rows, g):
                st = lib.entries[pred]["stats"]
                st["gen_n"] += 1
                st["gen_ok"] += sel_ok
                if act:
                    sa = lib.entries[act]["stats"]
                    sa["gen_n"] += 1
                    sa["gen_ok"] += full_ok
                rep["checks"] += 1
    return rep


def reliable(lib: Library, name: str, min_n: int = 3, min_rate: float = 0.7) -> float:
    st = lib.entries[name]["stats"]
    n, ok = st.get("gen_n", 0), st.get("gen_ok", 0)
    if n < min_n:
        return -1.0
    rate = (ok + 1) / (n + 2)
    return rate if rate >= min_rate else -1.0
