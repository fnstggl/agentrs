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
* SWM3 (enforce.py; ``enforce_contract``, on by default for records that carry a first-class contract): before a
  run the record's stored status is re-verified (``library.status_errors``), a record queued for revalidation or
  whose interface / dependencies changed is refused and queued (``library.queue_revalidation``), and the contract's
  preconditions are evaluated on observable state (the dry run's reads, then read probes): FALSE -> rejected with a
  structured reason (and the admitted skills that could establish the condition), UNKNOWN -> not auto-executed.
  After a run the postconditions, effect changes and invariants are evaluated on the run's broker log and read-back
  probes: anything FALSE makes the use a failure whatever the skill returned; UNKNOWN is never reported as success.
  A failed run is retried only when the contract says every write is idempotent (or nothing was written); a
  rollback is never claimed. With ``planner=True`` (default off) the plugin also offers ONE tool, ``skill_plan``
  (planner.py): automatic composition of admitted skills from their contracts.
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
                 context: dict[str, Any] | None = None, backend: str | None = None,
                 enforce_contract: bool = True, planner: bool = False, auto_establish: bool = False,
                 smap: Any = None, max_probes: int = 8, planner_limits: dict[str, int] | None = None):
        self.backend = backend                   # skill executor (sandbox_exec.BACKENDS); None = process selection
        self.enforce_contract = enforce_contract  # SWM3: pre / post / invariant checks of the first-class contract
        self.planner = planner                   # SWM3: offer the ``skill_plan`` tool (config flag, default off)
        self.auto_establish = auto_establish     # SWM3: on a FALSE precondition, run an establishing plan first
        self.smap = smap                         # task-local structural-map overlay: SMap, an object with .view, or
        self.max_probes = max_probes             # a callable returning one
        self.planner_limits = dict(planner_limits or {})
        self.decisions: list[dict[str, Any]] = []
        self.plans: list[dict[str, Any]] = []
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
            if route(r).route != "execute" or self.backend_mismatch(r) or r.meta.get("revalidate"):
                continue                         # SWM3: a record queued for revalidation is not auto-executable
            self._listed[r.name] = (r.version, r.full_digest)
            desc = (f"{' '.join(r.doc.split())[:600]}\nEvidence: {r.evidence_summary()}. Effects: "
                    + ", ".join(e.catalogue_id or e.key for e in r.effects)[:400])
            out.append(ToolSpec(TOOL_PREFIX + r.name, desc, r.tool_schema or {"type": "object", "properties": {}},
                                self._handler(r.name), self.name))
        if self.planner and out:
            from .planner import plan_tool
            out.append(plan_tool(self))
        return out

    def _map(self) -> Any:
        m = self.smap() if callable(self.smap) else self.smap
        return getattr(m, "view", m)

    def _reject(self, ctx: Any, name: str, code: str, text: str, **extra: Any) -> ToolResult:
        """A structured refusal: nothing was executed. The decision is kept (``decisions``), logged, and returned to
        the agent after the human-readable sentence."""
        d = {"skill": name, "executed": False, "code": code, "reason": text[:400], **extra}
        self.decisions.append(d)
        try:
            ctx.log(self.name, "skill_rejected", **d)
        except Exception:  # noqa: BLE001 -- a context without a log
            pass
        return ToolResult(False, f"{text}\nDECISION: {json.dumps(d, default=str)[:3000]}")

    # -------------------------------------------------------------------------------------------- execution
    def _handler(self, name: str):
        def handle(ctx: RunContext, args: dict[str, Any]) -> ToolResult:
            return self.invoke(ctx, name, args)
        return handle

    def invoke(self, ctx: RunContext, name: str, args: dict[str, Any], *, _establishing: bool = False) -> ToolResult:
        rec = self.library.current(name)
        listed = self._listed.get(name)
        if rec is None or not rec.admitted or route(rec).route != "execute" or \
                (listed is not None and listed != (rec.version, rec.full_digest)):
            return self._reject(ctx, name, "NOT_ADMITTED",
                                f"skill {name} is not available for execution (not admitted at an execute "
                                "level, or changed since it was listed)")
        errs = self.library.status_errors(rec) if hasattr(self.library, "status_errors") else []
        if errs:
            return self._reject(ctx, name, "STATUS_NOT_VERIFIED",
                                f"skill {name} is not available for execution: its stored status is not supported "
                                f"by its provenance, evidence and lifecycle history ({errs[0]})", errors=errs[:4])
        mismatch = self.backend_mismatch(rec)
        if mismatch:
            self._queue(rec, "BACKEND_CHANGED", mismatch)
            return self._reject(ctx, name, "BACKEND_CHANGED",
                                f"skill {name} is not available for execution: {mismatch}")
        try:
            a = coerce_args(Signature.from_dict(rec.signature), args) if rec.signature else dict(args)
        except ArgumentError as e:
            return self._reject(ctx, name, "ARGUMENT_TYPE", f"bad arguments for {name}: {e}")
        pins = rec.meta.get("pinned_params") or {}
        from .equivalence import norm_value
        bad = [k for k, d in pins.items() if k in a and norm_value(a[k]) != norm_value(d)]
        if bad:
            return self._reject(ctx, name, "ARGUMENT_TYPE",
                                f"bad arguments for {name}: parameter(s) {bad} were never validated with a value "
                                "other than their default; they are pinned to it")
        contract = rec.meta.get("contract")
        if rec.writes() and not isinstance(contract, dict):
            return self._reject(ctx, name, "NO_CONTRACT",
                                f"skill {name} has no runtime effect contract (admitted before review 3); "
                                "it must be re-validated before it can run")
        pending = rec.meta.get("revalidate")
        if pending:
            return self._reject(ctx, name, "REVALIDATION_PENDING",
                                f"skill {name} is queued for revalidation ({pending.get('code')}: "
                                f"{pending.get('reason')}); it is not executed until its cases pass again")
        fc = rec.contract if (self.enforce_contract and rec.contract) else None      # SWM3 first-class contract
        if fc is not None:
            from .skill_contract import staleness
            code, detail = staleness(rec, self.library, self.adapter, self._map())
            if code:
                self._queue(rec, code, detail)
                return self._reject(ctx, name, code, f"skill {name} is not executed: {detail}. It is queued for "
                                                     "revalidation. Nothing was written.")
        try:
            sources = self.library.sources_for(rec)
        except Exception as e:  # noqa: BLE001 -- a component stopped being admitted since the listing
            self._queue(rec, "DEPENDENCY_CHANGED", str(e))
            return self._reject(ctx, name, "DEPENDENCY_CHANGED", f"skill {name} is not available: {e}")
        src = f"skill:{name}"
        caps = [e.key for e in rec.effects]

        def execute(action: str, x: dict) -> tuple[bool, Any]:
            return ctx.execute(action, x, source=src)

        def probe_execute(action: str, x: dict) -> tuple[bool, Any]:
            return ctx.execute(action, x, source="probe:skills")

        dry_log: list[dict[str, Any]] = []
        dry_fail = ""
        if self.precheck and rec.pre:
            pc = pre_holds(rec, sources, a, self.adapter, execute, limits=self.limits, backend=self.backend,
                           log_out=dry_log)
            if not pc.holds:
                dry_fail = pc.reason
        before: dict[str, Any] = {}
        pre_info: dict[str, Any] | None = None
        pd = None
        if fc is not None:
            from . import enforce
            pd = enforce.check_pre(fc, a, log=dry_log, smap=self._map(), known=enforce.known_ops(self.adapter, caps),
                                   probe=enforce.probe_for(self.adapter, probe_execute, caps,
                                                           max_probes=self.max_probes))
        if dry_fail and (pd is None or pd.allow):
            # the skill's own require() stopped the dry run (a condition the contract has no predicate for)
            use = {"skill": name, "version": rec.version, "ok": False, "pre": False, "reason": dry_fail,
                   **self.context}
            self.uses.append(use)
            ctx.log(self.name, "skill_pre_failed", skill=name, reason=dry_fail)
            return self._reject(ctx, name, "PRECONDITION_FALSE",
                                f"skill {name} does not apply here (precondition): {dry_fail}. "
                                "Nothing was written.", source="dry_run")
        if pd is not None:
            if not pd.allow and pd.code == "PRECONDITION_FALSE" and not _establishing:
                establish = self._establishers(pd, a, name)
                if self.auto_establish and establish:
                    from .planner import achieve
                    from .predicates import substitute
                    goals = [substitute(f["pred"], a) for f in pd.failed]
                    res = achieve(self, ctx, {"pred": "And", "items": goals} if len(goals) > 1 else goals[0],
                                  given=a, exclude=(name,))
                    if res["ok"]:
                        return self.invoke(ctx, name, args, _establishing=True)
                    establish = establish + [{"attempted": True, "result": res.get("explanation")}]
                pd_extra = {"establish": establish}
            else:
                pd_extra = {}
            if not pd.allow:
                use = {"skill": name, "version": rec.version, "ok": False, "pre": False, "reason": pd.reason,
                       "code": pd.code, **self.context}
                self.uses.append(use)
                ctx.log(self.name, "skill_pre_failed", skill=name, reason=pd.reason, code=pd.code)
                what = "does not apply here (precondition is FALSE)" if pd.code == "PRECONDITION_FALSE" else \
                    "is not executed automatically (applicability UNKNOWN)"
                return self._reject(ctx, name, pd.code, f"skill {name} {what}: {pd.reason}. Nothing was written.",
                                    failed=pd.failed[:4], dry_run=dry_fail or None, **pd_extra)
            before, pre_info = pd.before, pd.to_dict()
        logs: list[dict[str, Any]] = []
        retried = False
        while True:
            broker = EffectBroker(execute, caps, key_fn=self.adapter.action_key,
                                  is_write=self.adapter.is_write, max_actions=self.max_actions,
                                  contract=contract if rec.writes() else None, skill_args=a,
                                  normalize=self.adapter.normalize_request)
            run = run_sandboxed(sources, name, a, broker, limits=self.limits, backend=self.backend)
            if run.ok and broker.checker is not None:
                # review 4: a run that reports success wrote every distinct element of a count list exactly once
                broker.contract_violations.extend(broker.checker.finish())
            logs += broker.log
            if fc is None or run.ok or retried or broker.contract_violations:
                break
            from . import enforce
            rc = enforce.recovery(fc, logs)
            if rc["policy"] != "retry_once" or not rc["writes_executed"]:
                break                                # never re-run after a non-idempotent write; and a run that
            retried = True                           # wrote nothing is handed back to the agent, not looped
        suspect = ""
        if broker.contract_violations:
            suspect = "contract violation at use: " + broker.contract_violations[0]
            rec.meta = {**rec.meta, "contract_violation": {"args": a, "violations": broker.contract_violations[:5],
                                                           "run_id": self.run_id}}
            try:
                if hasattr(self.library, "quarantine"):     # SWM3: machine-readable reason; previous version back
                    self.library.quarantine(rec, "CONTRACT_VIOLATION", suspect[:300],
                                            detail={"violations": broker.contract_violations[:5]})
                else:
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
        # ---- SWM3: postconditions, effect changes and invariants against what is actually observable now
        post_state, failure = None, None
        wrote = [x for x in logs if x["verdict"] == "executed" and x.get("write")]     # reached the environment
        if fc is not None:
            from . import enforce
            if run.ok or wrote:
                pr = enforce.check_post(fc, a, log=broker.log, before=before, smap=self._map(),
                                        probe=enforce.probe_for(self.adapter, probe_execute, caps,
                                                                max_probes=self.max_probes))
                post_state = pr.state
                if pr.state != "TRUE":
                    failure = {"code": pr.code if run.ok else "PARTIAL_EXECUTION", "failed": pr.failed[:4],
                               "actual_state": pr.actual, "claimed_success": bool(run.ok)}
            if failure is None and not run.ok:
                failure = {"code": "CONTRACT_VIOLATION" if suspect else "RUN_FAILED", "error": run.error[:300],
                           "claimed_success": False}
            if failure is None and rb_hold is False:
                failure = {"code": "READBACK_FAILED", "claimed_success": bool(run.ok)}
            if failure is not None:
                failure["recovery"] = enforce.recovery(fc, logs, retried=retried)
        ok = bool(run.ok and rb_hold is not False and not suspect
                  and (fc is None or post_state == "TRUE"))
        use = {"skill": name, "version": rec.version, "ok": bool(run.ok and (fc is None or post_state != "FALSE")),
               "pre": True, "readbacks_hold": rb_hold,
               "error": run.error[:300], "violations": run.violations[:5], "n_actions": len(logs),
               "contract_violations": broker.contract_violations[:5], "args": a, "backend": run.backend,
               **self.context}
        if fc is not None:
            use.update({"route": "execute", "contract_version": fc.get("version"), "pre_check": pre_info,
                        "post": post_state, "failure": failure, "retried": retried,
                        "unverified": bool(run.ok and post_state == "UNKNOWN")})
        self.uses.append(use)
        ctx.log(self.name, "skill_use", **use)
        obs = {"ok": ok, "result": run.result if ok or fc is None else None, "error": run.error[:500] or None,
               "violations": run.violations[:5] or None, "actions": [x.get("key") for x in logs][:40],
               "readbacks": [{"check": r["description"], "holds": r["holds"]} for r in readbacks] or None,
               "suspect": suspect or None}
        if fc is not None:
            obs.update({"postconditions": post_state, "failure": failure})
            if not ok and run.ok:
                obs["claimed_result"] = run.result       # what the skill returned; NOT confirmed by observation
        if fc is None:
            obs["ok"] = run.ok                           # pre-SWM3 records: the run's own flag, as before
        return ToolResult(ok, json.dumps(obs, default=str)[:6000])

    def _queue(self, rec: SkillRecord, code: str, reason: str) -> None:
        try:
            self.library.queue_revalidation(rec, code, reason)
        except Exception:  # noqa: BLE001 -- a library without the SWM3 queue: the refusal stands either way
            pass

    def _establishers(self, pd: Any, args: dict[str, Any], name: str) -> list[dict[str, Any]]:
        """Admitted skills whose contract says they establish a FALSE precondition (planner.establishers)."""
        try:
            from .planner import establishers
            from .predicates import substitute
            out = []
            for f in pd.failed[:3]:
                for op in establishers(self.library, substitute(f["pred"], args), exclude=(name,))[:3]:
                    out.append({"for": f["pred"], "skill": op["skill"], "args": op["binding"],
                                "missing_args": op["unbound"]})
            return out
        except Exception:  # noqa: BLE001 -- a proposal is a courtesy; the rejection stands without it
            return []

    # -------------------------------------------------------------------------------------------- L3
    def settle(self, *, episode_ok: bool | None) -> list[Any]:
        """Record this episode's uses as L3 evidence once the scalar feedback is known; returns the records."""
        from .maintain import record_use
        out = []
        for u in self.uses:
            if not u.get("pre", True):
                continue                       # did not apply: not a use
            if u.get("unverified"):
                continue                       # SWM3: postconditions UNKNOWN -- neither a success nor a failure
            rec = self.library.get(u["skill"], u["version"])
            if rec is not None:
                code = str((u.get("failure") or {}).get("code") or "")
                out.append(record_use(self.library, rec, ok=u["ok"], readbacks_hold=u.get("readbacks_hold"),
                                      episode_ok=episode_ok, run_id=self.run_id, detail=u,
                                      code={"POSTCONDITION_FALSE": "POSTCONDITION_FAILED",
                                            "INVARIANT_VIOLATED": "INVARIANT_FAILED",
                                            "PARTIAL_EXECUTION": "POSTCONDITION_FAILED"}.get(code, "")))
        self.uses = []
        return out


__all__ = ["SkillsPlugin", "TOOL_PREFIX"]
