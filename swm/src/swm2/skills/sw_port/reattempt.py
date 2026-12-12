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
from ..signature import Signature, signature_from_source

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
        """Audit round 2 (SK-07): the run goes through ``enforce.guarded_run`` (policy "candidate"), the same entry
        point as the executor's tool path. A pending revalidation refuses; when the record carries a first-class
        contract its preconditions are checked before and its postconditions after the run, and a run whose
        postconditions are not TRUE is NOT reported ok, whatever the skill returned. A record without a contract (a
        candidate before its L1 rung) runs UNVERIFIED and the observation says so."""
        from .. import enforce
        rec = self.rec
        src = f"skill:{rec.name}"
        ex = enforce.guarded_run(self.library, self.adapter, rec, args,
                                 lambda action, x: ctx.execute(action, x, source=src), policy="candidate",
                                 probe_execute=lambda action, x: ctx.execute(action, x, source="probe:skills"),
                                 limits=self.limits, max_actions=self.max_actions)
        if ex.rejected is not None:
            code, reason = ex.rejected["code"], ex.rejected["reason"]
            use = {"skill": rec.name, "record_id": rec.record_id, "ok": False, "args": ex.args, "error": reason[:300],
                   "code": code, "violations": [], "actions": [], "contract_violations": []}
            self.uses.append(use)
            ctx.log(self.name, "candidate_skill_use", **use)
            if code == "ARGUMENT_TYPE":
                return ToolResult(False, reason)
            if code == "DEPENDENCY_CHANGED":
                return ToolResult(False, f"skill {rec.name} is not runnable: {reason}")
            return ToolResult(False, json.dumps({"ok": False, "code": code, "error": reason[:500],
                                                 "failed": (ex.pre.failed[:4] if ex.pre is not None else None)},
                                                default=str)[:6000])
        run, broker = ex.run, ex.broker
        post = ex.post.state if ex.post is not None else None
        verified = ex.verified
        ok = bool(run.ok and (ex.contract is None or verified))
        use = {"skill": rec.name, "record_id": rec.record_id, "ok": ok, "args": ex.args, "error": run.error[:300],
               "violations": run.violations[:5], "actions": [x.get("key") for x in broker.log][:20],
               "contract_violations": list(getattr(broker, "contract_violations", []) or [])[:5],
               "post": post, "verified": verified, "claimed_ok": bool(run.ok)}
        self.uses.append(use)
        ctx.log(self.name, "candidate_skill_use", **use)
        obs = {"ok": ok, "result": run.result if ok else None, "error": run.error[:500] or None,
               "violations": run.violations[:5] or None, "actions": use["actions"]}
        if ex.contract is not None:
            obs["postconditions"] = post
            if not ok and run.ok:
                obs["claimed_result"] = run.result         # what the skill returned; NOT confirmed by observation
                obs["failure"] = {"code": ex.post.code if ex.post is not None else "POSTCONDITION_UNKNOWN",
                                  "failed": ex.post.failed[:4] if ex.post is not None else []}
        else:
            obs["verified"] = False                        # no contract yet: the skill's own claim, nothing more
        return ToolResult(ok, json.dumps(obs, default=str)[:6000])


__all__ = ["CandidateSkillPlugin", "TOOL_PREFIX"]
