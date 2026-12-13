"""Deterministic check of the block learner's rules against the table of ALL graded episodes (no LLM).

A rule carries, next to its prose, a machine-checkable situation ``when`` -- a list of conditions over the fields
the agent LOOKED UP in the episode (the scalar fields of the JSON answers of its read actions before its decision):

    [{"field": "kind", "op": "=", "value": "card_transaction"}, {"field": "amount", "op": "<=", "value": 616.19},
     {"field": "payee_id", "op": "in", "value": ["PAY-106", "PAY-186"]}]

and the decision it prescribes (``decision_action`` + ``decision_args``). For every graded episode whose looked-up
facts satisfy ``when`` (and whose stream position is not before the rule's ``valid_from``):

  * support        -- the episode took the rule's decision and scored 100;
  * contradiction  -- it took the rule's decision and scored below 100 ("same"), or took another decision and
                      scored 100 ("other");
  * anything else (another decision that scored below 100) says nothing about the rule.

Status (computed, never claimed): ``contradicted`` when any contradiction exists; otherwise ``settled`` with at
least ``MIN_SUPPORT`` supports, else ``tentative``. The check is repeated after every graded episode
(``swm2.learner.block.recheck``), so a rule that the policy has moved away from is demoted by the first episode
that follows it and scores 0.

Write-time requirements (``write_errors``; a write that fails one is refused with the reason):
  1. the situation matches at least one graded episode (a rule has evidence inside its own situation);
  2. no contradiction inside it;
  3. every value of an ``in`` / ``=`` list is covered by a matching episode, and when some listed values have a
     support and others have none, the unconfirmed ones do not ride along (they go into a rule of their own);
  4. a numeric bound is backed by a contrast: some graded episode that satisfies the other conditions but lies on
     the other side of the bound and shows a different outcome (the rule's decision below 100 there, or another
     decision at 100). A bound without one is not something the graded outcomes show.

Only what the agent saw (its own lookups and decision) and the scalar score enter; nothing here reads grader
internals, task categories or task ids.
"""
from __future__ import annotations

import json
from typing import Any

MIN_SUPPORT = 2
OPS = ("=", "!=", "in", "not_in", ">", ">=", "<", "<=")
_ALIASES = {"==": "=", "eq": "=", "is": "=", "ne": "!=", "<>": "!=", "not in": "not_in", "notin": "not_in",
            "nin": "not_in", "gt": ">", "ge": ">=", "gte": ">=", "lt": "<", "le": "<=", "lte": "<=", "≤": "<=",
            "≥": ">=", "≠": "!="}
_NUM_OPS = (">", ">=", "<", "<=")
MAX_CONDITIONS = 8
MAX_VALUES = 24
FACT_CHARS = 80
_OTHER_SIDE = {">": "<=", ">=": "<", "<": ">=", "<=": ">"}


# ================================================================================================ cases
def _scalar(v: Any) -> bool:
    return v is not None and not isinstance(v, (dict, list))


def case_of(rec: dict[str, Any]) -> dict[str, Any]:
    """The compact, checkable form of an episode record: the facts looked up BEFORE the first decision (first value
    of a field wins) and the decision calls (successful writes; a bare closing call next to a real one is dropped)."""
    facts: dict[str, Any] = {}
    writes = [s for s in rec["steps"] if not s["read"] and s["ok"]]
    first_write = next((i for i, s in enumerate(rec["steps"]) if not s["read"] and s["ok"]), len(rec["steps"]))
    for s in rec["steps"][:first_write]:
        if not (s["read"] and s["ok"]):
            continue
        try:
            o = json.loads(s["obs"])
        except (ValueError, TypeError):
            continue
        if isinstance(o, dict):
            for k, v in o.items():
                if _scalar(v) and str(k) not in facts:
                    facts[str(k)] = v if isinstance(v, (int, float, bool)) else str(v)[:FACT_CHARS]
    own = str(rec.get("instruction") or "")  # an argument the request itself names (the case's id) is no decision
    decs = [[s["action"], {k: v for k, v in s["args"].items() if _scalar(v) and str(v) not in own}] for s in writes
            if s["args"] or len(writes) == 1]
    return {"id": rec["id"], "t": int(rec["t"]), "score": float(rec["score"]), "facts": facts, "decisions": decs}


# ================================================================================================ conditions
def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def _same(a: Any, b: Any) -> bool:
    x, y = _num(a), _num(b)
    if x is not None and y is not None:
        return x == y
    return str(a).strip().lower() == str(b).strip().lower()


def normalize_when(when: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """-> (conditions in canonical form, errors). Accepts a list of {field, op, value} (or its JSON text)."""
    if isinstance(when, str):
        try:
            when = json.loads(when)
        except ValueError:
            return [], ["when must be a list of {field, op, value} conditions"]
    if isinstance(when, dict):
        when = [when]
    if not isinstance(when, list) or not when:
        return [], ["when is required: a non-empty list of {field, op, value} conditions over looked-up fields"]
    if len(when) > MAX_CONDITIONS:
        return [], [f"when has {len(when)} conditions; at most {MAX_CONDITIONS}"]
    out, errs = [], []
    for c in when:
        if not isinstance(c, dict) or not str(c.get("field", "")).strip():
            errs.append(f"bad condition {c!r}: needs field, op, value")
            continue
        op = str(c.get("op", "=")).strip().lower()
        op = _ALIASES.get(op, op)
        v = c.get("value")
        if op not in OPS:
            errs.append(f"condition on {c['field']}: unknown op {c.get('op')!r} (use one of {' '.join(OPS)})")
            continue
        if op in ("=", "!=") and isinstance(v, list):
            op = "in" if op == "=" else "not_in"
        if op in ("in", "not_in"):
            v = v if isinstance(v, list) else [v]
            v = [x for x in v if _scalar(x)][:MAX_VALUES]
            if not v:
                errs.append(f"condition on {c['field']}: '{op}' needs a list of values")
                continue
        elif op in _NUM_OPS:
            if _num(v) is None:
                errs.append(f"condition on {c['field']}: '{op}' needs a number, got {v!r}")
                continue
            v = _num(v)
        elif not _scalar(v):
            errs.append(f"condition on {c['field']}: value is required")
            continue
        out.append({"field": str(c["field"]).strip(), "op": op, "value": v})
    return out, errs


def holds(c: dict[str, Any], facts: dict[str, Any]) -> bool:
    """One condition on a case's facts; a field that was not looked up satisfies nothing."""
    if c["field"] not in facts:
        return False
    x, op, v = facts[c["field"]], c["op"], c["value"]
    if op == "=":
        return _same(x, v)
    if op == "!=":
        return not _same(x, v)
    if op == "in":
        return any(_same(x, y) for y in v)
    if op == "not_in":
        return not any(_same(x, y) for y in v)
    n = _num(x)
    if n is None:
        return False
    return {">": n > v, ">=": n >= v, "<": n < v, "<=": n <= v}[op]


def matches(when: list[dict[str, Any]], facts: dict[str, Any]) -> bool:
    return bool(when) and all(holds(c, facts) for c in when)


def when_text(when: list[dict[str, Any]]) -> str:
    def val(v: Any) -> str:
        if isinstance(v, list):
            return "[" + ", ".join(str(x) for x in v) + "]"
        return f"{v:g}" if isinstance(v, float) else str(v)
    return " & ".join(f"{c['field']} {c['op']} {val(c['value'])}" for c in when)


def agrees(case: dict[str, Any], action: str, dargs: dict[str, Any]) -> bool:
    """The case took the rule's decision: a decision call of that name whose arguments include the rule's."""
    return any(a == action and all(k in x and _same(x[k], v) for k, v in (dargs or {}).items())
               for a, x in case["decisions"])


def decision_text(case: dict[str, Any]) -> str:
    if not case["decisions"]:
        return "(no decision)"
    return " ; ".join(f"{a}({', '.join(f'{k}={v}' for k, v in x.items())})" for a, x in case["decisions"])


# ================================================================================================ the check
def check(rule: dict[str, Any], cases: list[dict[str, Any]], *, min_support: int = MIN_SUPPORT) -> dict[str, Any]:
    """Supports and contradictions of one rule over the graded cases, and the status they give."""
    when = rule.get("when") or []
    action, dargs = str(rule.get("decision_action") or ""), rule.get("decision_args") or {}
    vf = int(rule.get("valid_from") or 0)
    out: dict[str, Any] = {"matched": [], "support": [], "contra_same": [], "contra_other": [], "checkable":
                           bool(when and action)}
    if not out["checkable"]:
        return {**out, "status": "tentative"}
    for c in cases:
        if c["t"] < vf or not matches(when, c["facts"]):
            continue
        out["matched"].append(c["id"])
        full, ag = c["score"] >= 1.0, agrees(c, action, dargs)
        if ag and full:
            out["support"].append(c["id"])
        elif ag:
            out["contra_same"].append(c["id"])
        elif full:
            out["contra_other"].append(c["id"])
    out["status"] = ("contradicted" if out["contra_same"] or out["contra_other"] else
                     "settled" if len(out["support"]) >= min_support else "tentative")
    return out


def _case_brief(c: dict[str, Any], fields: list[str]) -> str:
    kv = ", ".join(f"{f}={c['facts'][f]}" for f in fields if f in c["facts"])
    return f"[{c['id']}] t={c['t']} {kv} -> {decision_text(c)} scored {round(100 * c['score'])}"


def relevant_fields(rules: Any, extra: list[dict[str, Any]] | None = None) -> list[str]:
    """The fields any rule of the book conditions on, in first-use order (what a contradiction is shown with)."""
    out: dict[str, None] = {}
    for r in list(rules) + ([{"when": extra}] if extra else []):
        for c in r.get("when") or []:
            out.setdefault(c["field"], None)
    return list(out)


def write_errors(rule: dict[str, Any], cases: list[dict[str, Any]], *, fields: list[str] | None = None,
                 min_support: int = MIN_SUPPORT) -> list[str]:
    """Why a rule may not be written ([] = it may). See the module text for the four requirements."""
    when = rule["when"]
    action, dargs = rule["decision_action"], rule.get("decision_args") or {}
    vf = int(rule.get("valid_from") or 0)
    by_id = {c["id"]: c for c in cases}
    live = [c for c in cases if c["t"] >= vf]
    res = check(rule, cases, min_support=min_support)
    fields = fields or relevant_fields([rule])
    if not res["matched"]:
        known = sorted({k for c in cases for k in c["facts"]})
        missing = [c["field"] for c in when if c["field"] not in known]
        return ["the conditions (when) match no graded request"
                + (f" at or after t={vf}" if vf else "")
                + (f"; unknown field(s) {missing} -- looked-up fields are: {', '.join(known)[:400]}" if missing else
                   "; a rule must cover at least one graded request -- check the values against the table")]
    errs: list[str] = []
    if res["contra_same"] or res["contra_other"]:
        same = [_case_brief(by_id[i], fields) for i in res["contra_same"][-3:]]
        other = [_case_brief(by_id[i], fields) for i in res["contra_other"][-3:]]
        last = max(by_id[i]["t"] for i in res["contra_same"] + res["contra_other"])
        errs.append(
            "contradicted by graded requests inside the conditions"
            + (f" -- took this decision and scored below 100: {'; '.join(same)}" if same else "")
            + (f" -- took another decision and scored 100: {'; '.join(other)}" if other else "")
            + ". Narrow `when` (add the condition that separates them) or change the decision; only if the policy "
              f"CHANGED over time, set since_t={last + 1} or later (requests before it then do not count)")
        return errs
    for c in when:  # 3. listed values: each covered; confirmed and unconfirmed values not in one rule
        if c["op"] not in ("in", "="):
            continue
        vals = c["value"] if c["op"] == "in" else [c["value"]]
        rest = [x for x in when if x is not c]
        pool = [k for k in live if matches(rest, k["facts"])] if rest else live
        seen = [v for v in vals if any(c["field"] in k["facts"] and _same(k["facts"][c["field"]], v) for k in pool)]
        unseen = [v for v in vals if v not in seen]
        if unseen:
            errs.append(f"{c['field']}: no graded request"
                        + (" with the other conditions" if rest else "") + f" has the value(s) {unseen} -- list only "
                        "values that graded requests cover")
            continue
        if c["op"] == "in" and len(vals) > 1:
            sup = [by_id[i] for i in res["support"]]
            conf = [v for v in vals if any(_same(k["facts"].get(c["field"]), v) for k in sup)]
            unconf = [v for v in vals if v not in conf]
            if conf and unconf:
                errs.append(f"{c['field']}: {unconf} have no request that took this decision and scored 100 (only "
                            f"{conf} have) -- remove them from this rule; a value without its own 100 belongs in a "
                            "separate (tentative) rule, or in none when the documented decision was never tried for it")
    for c in when:  # 4. numeric bounds need a contrast on the other side
        if c["op"] not in _NUM_OPS:
            continue
        rest = [x for x in when if x is not c]
        other_side = [k for k in live if (matches(rest, k["facts"]) if rest else True) and c["field"] in k["facts"]
                      and not holds(c, k["facts"])]
        contrast = [k for k in other_side
                    if (agrees(k, action, dargs) and k["score"] < 1.0) or (not agrees(k, action, dargs)
                                                                           and k["score"] >= 1.0)]
        if not contrast:
            errs.append(f"the bound {c['field']} {c['op']} {c['value']:g} is not shown by the graded requests: "
                        + ("no graded request with the other conditions has "
                           f"{c['field']} {_OTHER_SIDE[c['op']]} {c['value']:g}" if not other_side else
                           f"the {len(other_side)} graded request(s) with the other conditions and {c['field']} "
                           f"{_OTHER_SIDE[c['op']]} {c['value']:g} do not show a different outcome")
                        + " -- remove this condition (the rule then covers every such amount)")
    return errs


def contradictions(rule: dict[str, Any], res: dict[str, Any], cases: list[dict[str, Any]], fields: list[str],
                   limit: int = 2) -> list[dict[str, Any]]:
    """The newest contradicting cases of a rule, in the form stored with it and shown to executor and learner."""
    by_id = {c["id"]: c for c in cases}
    both = sorted([(by_id[i]["t"], "same", i) for i in res["contra_same"]]
                  + [(by_id[i]["t"], "other", i) for i in res["contra_other"]])[-limit:]
    out = []
    for t, kind, i in both:
        c = by_id[i]
        out.append({"id": i, "t": t, "kind": kind, "score": round(100 * c["score"]),
                    "facts": {f: c["facts"][f] for f in fields if f in c["facts"]},
                    "decision": decision_text(c)})
    return out


__all__ = ["MIN_SUPPORT", "OPS", "agrees", "case_of", "check", "contradictions", "decision_text", "holds", "matches",
           "normalize_when", "relevant_fields", "when_text", "write_errors"]
