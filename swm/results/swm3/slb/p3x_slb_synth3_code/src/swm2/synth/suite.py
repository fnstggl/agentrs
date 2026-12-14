"""Experience as a test suite for a policy program.

A suite case is one REQUEST (identified by its text): what the program is given (``request``: the text and the
lookups made before the first decision) and what the graded episodes say about decisions on it -- ``ok`` (canonical
decisions that scored 100) and ``bad`` (canonical decisions that scored below 100). A program is CONSISTENT with a
case when its output is in ``ok`` if ``ok`` is not empty, and otherwise is a decision that is not in ``bad``.
Several episodes of the same request (pooled streams) merge into one case; their lookups are united.

The category label of a case travels in ``meta`` for the analysis only; ``request`` and ``public`` never hold it.
"""
from __future__ import annotations

import json
from typing import Any

FREE_TEXT_ARGS = ("answer", "note", "notes", "comment", "message", "summary", "explanation")
DOC_TOOLS = ("read_docs",)


def _norm(x: Any) -> Any:
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, (int, float)):
        f = round(float(x), 2)
        return int(f) if f == int(f) else f
    if isinstance(x, str):
        s = x.strip()
        return s
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in sorted(x.items()) if v is not None and str(k) not in FREE_TEXT_ARGS}
    if isinstance(x, (list, tuple)):
        ys = [_norm(v) for v in x]
        if ys and all(isinstance(y, dict) for y in ys):
            for key in ("line", "leg", "item_id", "id"):
                if all(key in y for y in ys):
                    ys.sort(key=lambda y: str(y[key]))
                    break
        return ys
    return str(x)


def canon(calls: Any) -> str | None:
    """Canonical text of a decision: the write calls of an episode (``[[tool, args], ...]``), or what a program
    returned (``{"tool":..., "args":...}`` or a list of those). A closing ``finish`` next to a real write is not
    part of the decision; a ``finish`` alone is (a refusal), without its free text."""
    if calls is None:
        return None
    if isinstance(calls, dict):
        calls = [calls]
    out = []
    for c in calls:
        if isinstance(c, dict):
            tool, args = c.get("tool"), c.get("args") or {}
        elif isinstance(c, (list, tuple)) and len(c) == 2:
            tool, args = c
        else:
            return None
        if not isinstance(tool, str) or not isinstance(args, dict):
            return None
        out.append([tool, _norm(args)])
    real = [c for c in out if c[0] != "finish"]
    out = real or out[-1:]
    if not out:
        return None
    return json.dumps(out, sort_keys=True, ensure_ascii=False)


def lookups(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Reads before the first decision, documents excluded: ``{"tool", "args", "result"}`` (JSON parsed)."""
    return [{"tool": t, "args": a, "result": r} for t, a, r in case["reads"]]


def build(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by: dict[str, dict[str, Any]] = {}
    for e in episodes:
        k = e["text_full"]
        c = by.setdefault(k, {"id": f"c{len(by) + 1:03d}", "request": {"text": k, "lookups": []}, "ok": [],
                              "bad": [], "meta": {"cat": e.get("cat"), "multi": bool(e.get("parts")), "n": 0,
                                                  "t": e.get("t"), "refs": []}})
        have = {json.dumps([x["tool"], x["args"]], sort_keys=True) for x in c["request"]["lookups"]}
        for x in lookups(e):
            k2 = json.dumps([x["tool"], x["args"]], sort_keys=True)
            if k2 not in have:
                have.add(k2)
                c["request"]["lookups"].append(x)
        d = canon(e["calls_full"])
        c["meta"]["n"] += 1
        c["meta"]["refs"].append(e.get("ref"))
        if d is None:
            continue
        side = c["ok"] if e["score"] >= 100 else c["bad"]
        if d not in side:
            side.append(d)
    out = list(by.values())
    for c in out:
        c["meta"]["conflict"] = sorted(set(c["ok"]) & set(c["bad"]))
        c["bad"] = [d for d in c["bad"] if d not in c["ok"]]
    return out


def verdict(case: dict[str, Any], out: str | None) -> str:
    """'ok' (a known full-score decision), 'bad' (a known failing one), 'none' (no decision), 'open' (a decision
    nothing recorded speaks about), 'miss' (the case has a known full-score decision and the output is another)."""
    if out is None:
        return "none"
    if out in case["ok"]:
        return "ok"
    if out in case["bad"]:
        return "bad"
    return "miss" if case["ok"] else "open"


def consistent(case: dict[str, Any], out: str | None) -> bool:
    return verdict(case, out) in ("ok", "open")


def public(case: dict[str, Any]) -> dict[str, Any]:
    """What the proposer sees of a case: the request and the graded decisions. No category, no refs."""
    return {"id": case["id"], "request": case["request"],
            "scored_100": [json.loads(d) for d in case["ok"]], "scored_0": [json.loads(d) for d in case["bad"]]}


def shown(case: dict[str, Any]) -> dict[str, Any]:
    """``public`` for a prompt: members of a large id-keyed collection (product variants) that neither the request
    text nor another lookup of the case mentions are left out of the LISTING (the program still gets them)."""
    p = public(case)
    blob = case["request"]["text"]
    for x in case["request"]["lookups"]:
        r = x["result"]
        if isinstance(r, dict):
            blob += json.dumps({k: v for k, v in r.items() if not _collection(v)}, default=str)
    out = []
    for x in case["request"]["lookups"]:
        r = x["result"]
        if isinstance(r, dict):
            r2 = {}
            for k, v in r.items():
                if _collection(v) and len(v) > 3:
                    keep = {a: b for a, b in v.items() if str(a) in blob}
                    r2[k] = {**keep, "...": f"{len(v) - len(keep)} more"} if len(keep) < len(v) else keep
                else:
                    r2[k] = v
            r = r2
        out.append({"tool": x["tool"], "args": x["args"], "result": r})
    p["request"] = {"text": case["request"]["text"], "lookups": out}
    return p


def _collection(v: Any) -> bool:
    return isinstance(v, dict) and len(v) >= 1 and all(isinstance(m, dict) for m in v.values())
