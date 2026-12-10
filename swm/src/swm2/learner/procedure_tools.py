"""Learner tool for checkable procedural rules (ARCHITECTURE_V2 §14 R2.1).

``kn_write_procedure`` lets the post-task learner write a ``procedure`` entry: one-line rule text plus a trigger in
the ``swm2.runtime.procedures`` DSL over the running action trace, and optionally a compliance check. At run time
L0 evaluates the trigger with no LLM call and, when it fires, shows the learner's text to the agent.

This module is separate from ``learner/tools.py`` (owned by the knowledge-quality team since Round 2). It is joined
to the L2 tool list through ``PostTaskLearner(extra_tools=...)`` in ``swm2.core.system`` and uses the same writer
(provenance check, one transaction per call, author ``learner/<level>``). Nothing else in the system writes a
procedure.
"""
from __future__ import annotations

import re
from typing import Any

from swm2.knowledge import Entry
from swm2.runtime.loop import ToolResult, ToolSpec
from swm2.runtime.procedures import (PAYLOAD_TYPE, VARIABLES, WINDOW_VARIABLES, DSLError, Procedure,
                                     compile_expr)

from .tools import LearnContext, _ids, _obj, _one_line, _scope, _Writer

_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "procedure"


def procedure_tools(lc: LearnContext) -> list[ToolSpec]:
    repo = lc.repo

    def kn_write_procedure(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_write_procedure")
        text = _one_line(a.get("brief", ""))
        if not text:
            return ToolResult(False, "give the rule text in 'brief' (one line; it is shown to the agent verbatim)")
        ev = _ids(a.get("evidence"))
        msg = w.check_evidence(ev)
        if msg:
            return ToolResult(False, msg)
        payload: dict[str, Any] = {"trigger": a.get("trigger"), "k": a.get("k", 3)}
        if a.get("expect") not in (None, ""):
            payload["expect"] = a.get("expect")
        try:
            proc = Procedure.from_entry("check", text, payload)
            scope = _scope(lc, a)
        except (DSLError, ValueError) as e:
            return ToolResult(False, f"rejected: {e}")
        payload = {"trigger": proc.trigger.text, "k": proc.k, **({"expect": proc.expect.text} if proc.expect else {})}
        eid = str(a.get("id", "")).strip() or f"p-{_slug(text)}"
        if eid in repo.view:
            return ToolResult(False, f"entry {eid!r} exists; give another id")
        e = Entry(id=eid, kind="procedure", status="hypothesis", brief=text, body=str(a.get("why", ""))[:2000],
                  scope=scope, derived_from=ev, evidence_for=ev, payload=payload, payload_type=PAYLOAD_TYPE,
                  first_seen_t=lc.t, meta={"level": lc.level})
        try:
            _, sid = w.commit(f"procedure {eid}", lambda tx: tx.add(e))
        except ValueError as ex:
            return ToolResult(False, str(ex))
        return ToolResult(True, f"wrote procedure {eid} (trigger: {proc.trigger.text})")

    var_doc = "; ".join(f"{k}: {v}" for k, v in VARIABLES.items())
    win_doc = "; ".join(f"{k}: {v}" for k, v in WINDOW_VARIABLES.items())
    desc = ("Write a procedure: a rule the agent should follow at a moment you can recognise from its action trace. "
            "brief = the rule, one line, shown to the agent verbatim when the trigger fires. trigger = an expression "
            "over these variables (numbers, and/or/not, comparisons, + - * /; nothing else): " + var_doc + ". "
            "expect (optional) = an expression checked k actions after firing, to log compliance; it may also use: "
            + win_doc + ". Cite evidence ids from the material. Example: trigger \"budget_used >= 0.5 and "
            "writes == 0\", expect \"w_writes >= 1\", k 3.")
    return [ToolSpec("kn_write_procedure", desc,
                     _obj({"brief": _S, "trigger": _S, "expect": _S, "k": {"type": "integer"}, "evidence": _SL,
                           "scope_paths": _SL, "why": _S, "id": _S}, ["brief", "trigger", "evidence"]),
                     kn_write_procedure)]


def check_procedure(trigger: str, expect: str | None = None) -> list[str]:
    """Validation errors of a trigger / expect pair (empty when both compile)."""
    out = []
    for name, x, win in (("trigger", trigger, False), ("expect", expect, True)):
        if name == "expect" and x in (None, ""):
            continue
        try:
            compile_expr(x, window=win)
        except DSLError as e:
            out.append(f"{name}: {e}")
    return out


__all__ = ["check_procedure", "procedure_tools"]
