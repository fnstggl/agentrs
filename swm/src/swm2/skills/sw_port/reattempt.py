"""Re-attempts (evidence class ``reattempt_outcome``): a fresh copy of a learning-STREAM task, run again by the
executor with ONE candidate (or ``admitted_L1``) skill available, plus the outcome bit the online protocol already
provides for stream tasks. Diagnostic only; it feeds refine and never counts toward L2.

``CandidateSkillPlugin`` exposes that one skill as ``skill__<name>`` (``SkillsPlugin`` serves only admitted
execute-route skills, by design). The skill runs exactly as at admission: sandboxed (``run_sandboxed``), every action
brokered (``EffectBroker``: the record's declared capabilities, its runtime effect contract when it has one) and
executed through the episode's own context (``ctx.execute``, source ``skill:<name>``). Nothing is settled: no L3
use is recorded for a re-attempt.
"""
from __future__ import annotations

import json
from typing import Any

from swm2.runtime.loop import BasePlugin, RunContext, ToolResult, ToolSpec
from swm2.sandbox.skills import SkillLimits

from ..record import SkillRecord
from ..sandbox_exec import EffectBroker, run_sandboxed
from ..signature import ArgumentError, Signature, coerce_args, signature_from_source

TOOL_PREFIX = "skill__"


class CandidateSkillPlugin(BasePlugin):
    name = "sw_candidate"

    def __init__(self, library: Any, adapter: Any, rec: SkillRecord, *, limits: SkillLimits | None = None,
                 max_actions: int = 40):
        self.library, self.adapter, self.rec = library, adapter, rec
        self.limits = limits or SkillLimits(wall_s=30, cpu_s=10)
        self.max_actions = max_actions
        self.uses: list[dict[str, Any]] = []

    def _schema(self) -> tuple[dict[str, Any], Signature | None]:
        if self.rec.signature:
            sig = Signature.from_dict(self.rec.signature)
            return (self.rec.tool_schema or sig.json_schema()), sig
        try:
            sig = signature_from_source(self.rec.code, self.rec.name, require_annotations=False)
            return sig.json_schema(), sig
        except Exception:  # noqa: BLE001
            return {"type": "object", "properties": {}}, None

    def brief(self, task: Any) -> str:
        return (f"A CANDIDATE skill (not yet validated for production) is available as the tool "
                f"{TOOL_PREFIX}{self.rec.name}: {' '.join((self.rec.doc or '').split())[:300]}")

    def tools(self, task: Any) -> list[ToolSpec]:
        schema, _ = self._schema()
        return [ToolSpec(f"{TOOL_PREFIX}{self.rec.name}", (self.rec.doc or self.rec.name)[:500], schema,
                         lambda ctx, args: self.invoke(ctx, args), self.name)]

    def invoke(self, ctx: RunContext, args: dict[str, Any]) -> ToolResult:
        rec = self.rec
        _, sig = self._schema()
        try:
            a = coerce_args(sig, args) if sig is not None else dict(args)
        except ArgumentError as e:
            return ToolResult(False, f"bad arguments for {rec.name}: {e}")
        try:
            sources = self.library.sources_for(rec, admitted_only=False)
        except Exception as e:  # noqa: BLE001
            return ToolResult(False, f"skill {rec.name} is not runnable: {e}")
        src = f"skill:{rec.name}"
        contract = rec.meta.get("contract") if rec.writes() and isinstance(rec.meta.get("contract"), dict) else None
        broker = EffectBroker(lambda action, x: ctx.execute(action, x, source=src), [e.key for e in rec.effects],
                              key_fn=self.adapter.action_key, is_write=self.adapter.is_write,
                              max_actions=self.max_actions, contract=contract, skill_args=a,
                              normalize=self.adapter.normalize_request)
        run = run_sandboxed(sources, rec.name, a, broker, limits=self.limits)
        use = {"skill": rec.name, "record_id": rec.record_id, "ok": run.ok, "args": a, "error": run.error[:300],
               "violations": run.violations[:5], "actions": [x.get("key") for x in broker.log][:20],
               "contract_violations": list(getattr(broker, "contract_violations", []) or [])[:5]}
        self.uses.append(use)
        ctx.log(self.name, "candidate_skill_use", **use)
        obs = {"ok": run.ok, "result": run.result, "error": run.error[:500] or None,
               "violations": run.violations[:5] or None, "actions": use["actions"]}
        return ToolResult(bool(run.ok), json.dumps(obs, default=str)[:6000])


__all__ = ["CandidateSkillPlugin", "TOOL_PREFIX"]
