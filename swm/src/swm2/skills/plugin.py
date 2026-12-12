"""Runtime integration: ``SkillsPlugin`` for ``swm2.runtime.loop.run_task`` (diagnosis §4.0 rule 1, §4.5.5).

* Only ADMITTED skills are visible; candidates, suspects and retired versions never are (``library.admitted()`` is
  the only list read; hermit capabilities.py: only admitted tools are discoverable, invoke re-checks admission).
* Route ``execute`` (admitted_L2 without request-equivalence-only writes, or trusted) -> an executor tool
  ``skill__<name>`` whose JSON schema is the one generated from the skill's annotations, and whose description
  prints its evidence level. Route ``advise`` (admitted_L1, or L2 with request-equivalence-only writes) -> a
  suggestion in the brief (doc, signature, evidence), not a tool. Nothing says "tested" without evidence.
* A call runs the skill in swm2.sandbox behind an ``EffectBroker`` that grants exactly the skill's declared effects;
  every brokered primitive action goes through ``ctx.execute(action, args, source="skill:<name>")`` (so the
  transition log, the per-source accounting and other plugins' hooks see it). The plugin re-checks admission and
  the code digest at call time, optionally checks ``pre`` by a dry run first, and runs the adapter's read-back
  probes after the run (``source="probe:skills"``). Each use is kept for L3 bookkeeping (``settle``).
* Review 3 (ARCHITECTURE_V2 §14 R2.8b): the broker enforces the skill's runtime effect contract (recorded at
  admission from the broker logs of its passing validation cases; contract.py). A write outside it is refused
  before it reaches the environment, the call fails, and the skill is marked suspect. A skill that writes and has
  no contract is not executed. A pinned parameter (never validated with a non-default value) is not in the tool
  schema, and a call that gives it another value is refused. Whether a write was read back is judged from the
  broker log (readback.log_readback), not from the skill's own check; a write the log does not confirm gets the
  adapter's probes, run by the plugin.
"""
from __future__ import annotations

import json
from typing import Any

from swm2.runtime.loop import BasePlugin, RunContext, ToolResult, ToolSpec
from swm2.sandbox.skills import SkillLimits

from .record import SkillRecord
from .routing import pre_holds, route
from .sandbox_exec import EffectBroker, backend_family, run_sandboxed, select_backend
from .signature import ArgumentError, Signature, coerce_args

TOOL_PREFIX = "skill__"


class SkillsPlugin(BasePlugin):
    name = "skills"

    def __init__(self, library: Any, adapter: Any, *, limits: SkillLimits | None = None, max_actions: int = 40,
                 k: int = 8, precheck: bool = True, show_advice: bool = True, run_id: str = "",
                 context: dict[str, Any] | None = None, backend: str | None = None):
        self.backend = backend                   # skill executor (sandbox_exec.BACKENDS); None = process selection
        self.library = library
        self.adapter = adapter
        self.limits = limits or SkillLimits(wall_s=30, cpu_s=10)
        self.max_actions = max_actions
        self.k = k
        self.precheck = precheck
        self.show_advice = show_advice
        self.run_id = run_id
        self.context = dict(context or {})       # copied into every use record (e.g. episode id, instance ref)
        self.uses: list[dict[str, Any]] = []
        self._listed: dict[str, tuple[int, str]] = {}

    # -------------------------------------------------------------------------------------------- visibility
    def _visible(self, task: Any) -> list[SkillRecord]:
        recs = [r for r in self.library.admitted() if self._runnable(r)]
        if len(recs) > self.k:
            ranked = self.library.search(getattr(task, "instruction", "") or "", self.k)
            recs = [r for r in ranked if self._runnable(r)] or recs[: self.k]
        return recs

    def _runnable(self, rec: SkillRecord) -> bool:
        """A composite is shown only while every skill it calls is admitted."""
        try:
            self.library.sources_for(rec)
            return True
        except Exception:  # noqa: BLE001
            return False

    def brief(self, task: Any) -> str:
        recs = self._visible(task)
        tools = [r for r in recs if route(r).route == "execute"]
        advice = [r for r in recs if route(r).route == "advise"] if self.show_advice else []
        if not tools and not advice:
            return ""
        lines = ["LEARNED SKILLS (validated procedures; evidence is stated for each, nothing more is claimed):"]
        for r in tools:
            lines.append(f"- tool {TOOL_PREFIX}{r.name}: {r.brief()[len('skill ' + r.name + ': '):][:200]} "
                         f"[evidence: {r.evidence_summary()}]")
        for r in advice:
            sig = Signature.from_dict(r.signature).render(omit=r.meta.get("pinned_params") or ()) \
                if r.signature else r.name
            lines.append(f"- suggestion (not a tool; do the steps yourself if they fit): {sig} -- "
                         f"{' '.join(r.doc.split())[:300]} [evidence: {r.evidence_summary()}]")
        return "\n".join(lines)

    def backend_mismatch(self, rec: SkillRecord) -> str:
        """"" when the record was validated under the family of the active backend; else why it may not run. A
        skill admitted under one backend (nsbox = real Python; interp / interp-proc = the dialect interpreter) is
        NOT executed under the other until its regression cases have been re-run there
        (``admission.revalidate_backend``): the simplest safe rule -- refuse, never re-run cases inside an episode.
        A record without ``validated_backend`` predates the interpreter: it was validated under nsbox."""
        active = select_backend(self.backend)
        validated = str(rec.meta.get("validated_backend") or "nsbox")
        if backend_family(validated) == backend_family(active) and not validated.startswith("mixed:"):
            return ""
        return (f"validated under skill backend {validated!r}, but the active backend is {active!r}: it must be "
                "re-validated under this backend before it can run")

    def tools(self, task: Any) -> list[ToolSpec]:
        out = []
        self._listed = {}
        for r in self._visible(task):
            if route(r).route != "execute" or self.backend_mismatch(r):
                continue
            self._listed[r.name] = (r.version, r.digest)
            desc = (f"{' '.join(r.doc.split())[:600]}\nEvidence: {r.evidence_summary()}. Effects: "
                    + ", ".join(e.catalogue_id or e.key for e in r.effects)[:400])
            out.append(ToolSpec(TOOL_PREFIX + r.name, desc, r.tool_schema or {"type": "object", "properties": {}},
                                self._handler(r.name), self.name))
        return out

    # -------------------------------------------------------------------------------------------- execution
    def _handler(self, name: str):
        def handle(ctx: RunContext, args: dict[str, Any]) -> ToolResult:
            return self.invoke(ctx, name, args)
        return handle

    def invoke(self, ctx: RunContext, name: str, args: dict[str, Any]) -> ToolResult:
        rec = self.library.current(name)
        listed = self._listed.get(name)
        if rec is None or not rec.admitted or route(rec).route != "execute" or \
                (listed is not None and listed != (rec.version, rec.digest)):
            return ToolResult(False, f"skill {name} is not available for execution (not admitted at an execute "
                                     "level, or changed since it was listed)")
        mismatch = self.backend_mismatch(rec)
        if mismatch:
            return ToolResult(False, f"skill {name} is not available for execution: {mismatch}")
        try:
            a = coerce_args(Signature.from_dict(rec.signature), args) if rec.signature else dict(args)
        except ArgumentError as e:
            return ToolResult(False, f"bad arguments for {name}: {e}")
        pins = rec.meta.get("pinned_params") or {}
        from .equivalence import norm_value
        bad = [k for k, d in pins.items() if k in a and norm_value(a[k]) != norm_value(d)]
        if bad:
            return ToolResult(False, f"bad arguments for {name}: parameter(s) {bad} were never validated with a value "
                                     "other than their default; they are pinned to it")
        contract = rec.meta.get("contract")
        if rec.writes() and not isinstance(contract, dict):
            return ToolResult(False, f"skill {name} has no runtime effect contract (admitted before review 3); "
                                     "it must be re-validated before it can run")
        try:
            sources = self.library.sources_for(rec)
        except Exception as e:  # noqa: BLE001 -- a component stopped being admitted since the listing
            return ToolResult(False, f"skill {name} is not available: {e}")
        src = f"skill:{name}"

        def execute(action: str, x: dict) -> tuple[bool, Any]:
            return ctx.execute(action, x, source=src)

        if self.precheck and rec.pre:
            pc = pre_holds(rec, sources, a, self.adapter, execute, limits=self.limits, backend=self.backend)
            if not pc.holds:
                use = {"skill": name, "version": rec.version, "ok": False, "pre": False, "reason": pc.reason,
                       **self.context}
                self.uses.append(use)
                ctx.log(self.name, "skill_pre_failed", skill=name, reason=pc.reason)
                return ToolResult(False, f"skill {name} does not apply here (precondition): {pc.reason}. "
                                         "Nothing was written.")
        broker = EffectBroker(execute, [e.key for e in rec.effects], key_fn=self.adapter.action_key,
                              is_write=self.adapter.is_write, max_actions=self.max_actions,
                              contract=contract if rec.writes() else None, skill_args=a,
                              normalize=self.adapter.normalize_request)
        run = run_sandboxed(sources, name, a, broker, limits=self.limits, backend=self.backend)
        if run.ok and broker.checker is not None:
            # review 4: a run that reports success wrote every distinct element of a count list exactly once
            broker.contract_violations.extend(broker.checker.finish())
        suspect = ""
        if broker.contract_violations:
            suspect = "contract violation at use: " + broker.contract_violations[0]
            rec.meta = {**rec.meta, "contract_violation": {"args": a, "violations": broker.contract_violations[:5],
                                                           "run_id": self.run_id}}
            try:
                self.library.set_status(rec, "suspect", suspect[:300])
            except Exception as e:  # noqa: BLE001 -- recorded in the use either way
                suspect += f" (status not changed: {e})"
            ctx.log(self.name, "skill_contract_violation", skill=name, violations=broker.contract_violations[:5])
        from .readback import log_readback
        executed = [x for x in broker.log if x["verdict"] == "executed"]
        readbacks = []
        for r in log_readback(self.adapter, broker.log):
            x = executed[r["i"]]
            if r["confirmed"]:
                readbacks.append({"description": f"{x.get('key')}: read back in the skill's own logged reads "
                                                 f"({r['how']})", "holds": True})
                continue
            for p in self.adapter.readback_probes(x["action"], x["args"], x.get("obs", "")):
                readbacks.append(p.run(lambda act, y: ctx.execute(act, y, source="probe:skills")))
        rb_hold = None if not readbacks else all(r["holds"] for r in readbacks)
        use = {"skill": name, "version": rec.version, "ok": run.ok, "pre": True, "readbacks_hold": rb_hold,
               "error": run.error[:300], "violations": run.violations[:5], "n_actions": len(broker.log),
               "contract_violations": broker.contract_violations[:5], "args": a, "backend": run.backend,
               **self.context}
        self.uses.append(use)
        ctx.log(self.name, "skill_use", **use)
        obs = {"ok": run.ok, "result": run.result, "error": run.error[:500] or None,
               "violations": run.violations[:5] or None, "actions": [x.get("key") for x in broker.log][:40],
               "readbacks": [{"check": r["description"], "holds": r["holds"]} for r in readbacks] or None,
               "suspect": suspect or None}
        return ToolResult(bool(run.ok and rb_hold is not False and not suspect), json.dumps(obs, default=str)[:6000])

    # -------------------------------------------------------------------------------------------- L3
    def settle(self, *, episode_ok: bool | None) -> list[Any]:
        """Record this episode's uses as L3 evidence once the scalar feedback is known; returns the records."""
        from .maintain import record_use
        out = []
        for u in self.uses:
            if not u.get("pre", True):
                continue                       # did not apply: not a use
            rec = self.library.get(u["skill"], u["version"])
            if rec is not None:
                out.append(record_use(self.library, rec, ok=u["ok"], readbacks_hold=u.get("readbacks_hold"),
                                      episode_ok=episode_ok, run_id=self.run_id, detail=u))
        self.uses = []
        return out


__all__ = ["SkillsPlugin", "TOOL_PREFIX"]
