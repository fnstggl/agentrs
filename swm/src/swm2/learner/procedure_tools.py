"""Learner tool for checkable procedural rules (ARCHITECTURE_V2 §14 R2.1).

``kn_write_procedure`` lets the post-task learner write a ``procedure`` entry: one-line rule text plus a trigger in
the ``swm2.runtime.procedures`` DSL over the running action trace, and optionally a compliance check. At run time
L0 evaluates the trigger with no LLM call and, when it fires, shows the learner's text to the agent.

This module is separate from ``learner/tools.py`` (owned by the knowledge-quality team since Round 2). It is joined
to the L2 tool list through ``PostTaskLearner(extra_tools=...)`` in ``swm2.core.system`` and uses the same writer
(provenance check, one transaction per call, author ``learner/<level>``) and therefore the same Round-2 write
policy (``write_refusal``: identifiers, outcome gate, scope widening, restatements, promotions). ``distinct_from``
declares existing entries to be different rules. ``episode_scoped`` is refused: a procedure is for later episodes,
and retrieval serves an episode-scoped entry only in its own episode. Nothing else in the system writes a
procedure.
"""
from __future__ import annotations

import re
from typing import Any

from swm2.knowledge import Entry
from swm2.runtime.loop import ToolResult, ToolSpec
from swm2.runtime.procedures import (PAYLOAD_TYPE, VARIABLES, WINDOW_VARIABLES, DSLError, Procedure,
                                     compile_expr)

from .tools import LearnContext, Writer, ids_of, obj_schema, one_line, scope_of

_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "procedure"


def procedure_tools(lc: LearnContext) -> list[ToolSpec]:
    repo = lc.repo

    def kn_write_procedure(s: Any, a: dict[str, Any]) -> ToolResult:
        w = Writer(lc, s, "kn_write_procedure")
        text = one_line(a.get("brief", ""))
        if not text:
            return ToolResult(False, "give the rule text in 'brief' (one line; it is shown to the agent verbatim)")
        if a.get("episode_scoped"):
            return ToolResult(False, "a procedure is shown in later episodes; an episode-scoped one would never be "
                                     "shown. State the rule without record or episode ids instead")
        ev = ids_of(a.get("evidence"))
        msg = w.check_evidence(ev)
        if msg:
            return ToolResult(False, msg)
        distinct = ids_of(a.get("distinct_from"))
        w.acknowledge(distinct)  # R2.2: entries the learner declares to be different rules (write_refusal skips them)
        payload: dict[str, Any] = {"trigger": a.get("trigger"), "k": a.get("k", 3)}
        if a.get("expect") not in (None, ""):
            payload["expect"] = a.get("expect")
        try:
            proc = Procedure.from_entry("check", text, payload)
            scope = scope_of(lc, a)
        except (DSLError, ValueError) as e:
            return ToolResult(False, f"rejected: {e}")
        payload = {"trigger": proc.trigger.text, "k": proc.k, **({"expect": proc.expect.text} if proc.expect else {})}
        eid = str(a.get("id", "")).strip() or f"p-{_slug(text)}"
        if eid in repo.view:
            return ToolResult(False, f"entry {eid!r} exists; give another id")
        e = Entry(id=eid, kind="procedure", status="hypothesis", brief=text, body=str(a.get("why", ""))[:2000],
                  scope=scope, derived_from=ev, evidence_for=ev, payload=payload, payload_type=PAYLOAD_TYPE,
                  first_seen_t=lc.t, meta={"level": lc.level})
        def fn(tx: Any) -> None:
            tx.add(e)
            rel = [x for x in distinct if tx.exists(x)]
            if rel:
                tx.link(eid, "related", *rel)
                tx.note(dedup={"distinct_from": rel})

        try:
            _, sid = w.commit(f"procedure {eid}", fn)
        except ValueError as ex:  # includes WritePolicyError: "not written [<tag>]: <reason>"
            return ToolResult(False, str(ex))
        return ToolResult(True, f"wrote procedure {eid} (trigger: {proc.trigger.text})")

    var_doc = "; ".join(f"{k}: {v}" for k, v in VARIABLES.items())
    win_doc = "; ".join(f"{k}: {v}" for k, v in WINDOW_VARIABLES.items())
    desc = ("Write a procedure: a rule the agent should follow at a moment you can recognise from its action trace. "
            "brief = the rule, one line, shown to the agent verbatim when the trigger fires. trigger = an expression "
            "over these variables (numbers, and/or/not, comparisons, + - * /; nothing else): " + var_doc + ". "
            "expect (optional) = an expression checked k actions after firing, to log compliance; it may also use: "
            + win_doc + ". Cite evidence ids from the material. Example: trigger \"budget_used >= 0.5 and "
            "writes == 0\", expect \"w_writes >= 1\", k 3. If the write is refused as a restatement of an existing "
            "entry that is a different rule, retry with distinct_from = those ids.")
    return [ToolSpec("kn_write_procedure", desc,
                     obj_schema({"brief": _S, "trigger": _S, "expect": _S, "k": {"type": "integer"},
                                 "evidence": _SL, "scope_paths": _SL, "why": _S, "id": _S, "distinct_from": _SL},
                                ["brief", "trigger", "evidence"]),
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
