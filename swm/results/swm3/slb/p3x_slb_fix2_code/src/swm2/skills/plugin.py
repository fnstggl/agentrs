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
from .routing import route
from .signature import Signature

TOOL_PREFIX = "skill__"


class SkillsPlugin(BasePlugin):
    name = "skills"

    def __init__(self, library: Any, adapter: Any, *, limits: SkillLimits | None = None, max_actions: int = 40,
                 k: int = 8, precheck: bool = True, show_advice: bool = True, run_id: str = "",
                 context: dict[str, Any] | None = None, backend: str | None = None,
                 enforce_contract: bool = True, planner: bool = False, auto_establish: bool = False,
                 smap: Any = None, max_probes: int = 8, planner_limits: dict[str, int] | None = None,
                 brief_skills: int = 5, brief_tokens: int = 200, thick: bool = False, max_tools: int = 4,
                 surface_tokens: int = 1500):
        # SWM3 thick skills: the bounded skill surface -- one tool per unit (always), and with ``thick`` at most
        # ``max_tools`` tools whose descriptions, schemas and task-start text together stay under ``surface_tokens``
        self.thick = bool(thick)
        self.max_tools = int(max_tools)
        self.surface_tokens = int(surface_tokens)
        self.max_gather = 1
        self.surface: dict[str, Any] = {}
        self.brief_skills = int(brief_skills)    # bounds of the task-start text (describe.brief_lines)
        self.brief_tokens = int(brief_tokens)
        self.offered: list[dict[str, Any]] = []  # the skills named in this task's brief, with their match score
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
        # SWM3 settled-rule precondition (swm2.learner.block.make_guard; None = off): called before a COMPILED ACT
        # skill runs, with the write it is about to make; a text back means "not executed" once (see invoke)
        self.decision_guard: Any = None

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

    def _executable(self, task: Any) -> list[SkillRecord]:
        """The visible records that are offered as tools: execute route, validated under the active backend, not
        queued for revalidation."""
        from .describe import (approx_tokens, kind_of, match_score, one_per_unit, thick_description, thick_schema)
        recs = [r for r in self._visible(task)
                if route(r).route == "execute" and not self.backend_mismatch(r) and not r.meta.get("revalidate")]
        recs = one_per_unit(recs)                # decision 4: only the best skill of a unit is offered
        if not self.thick:
            return recs
        instruction = getattr(task, "instruction", "") or ""
        ops = self._env_ops()
        scored = [(match_score(r, instruction, ops), r) for r in recs]
        scored = sorted([x for x in scored if x[0] > 0 or kind_of(x[1])],
                        key=lambda x: (kind_of(x[1]) != "gather", -x[0], -int(x[1].uses_ok), x[1].name))
        out, used, n_gather = [], 0, 0
        for _, r in scored:
            if len(out) >= self.max_tools:
                break
            if kind_of(r) == "gather":
                if n_gather >= self.max_gather:              # ONE gather skill is named first ("Start with ...")
                    continue
                n_gather += 1
            cost = approx_tokens(thick_description(r)) + approx_tokens(json.dumps(thick_schema(r))) + 30
            if out and used + cost > self.surface_tokens - 250:      # room for the task-start text
                break
            used += cost
            out.append(r)
        return out

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        """The measured size of this task's skill surface (tool descriptions + schemas + task-start text)."""
        try:
            if self.surface:
                ctx.log(self.name, "skill_surface", **self.surface)
        except Exception:  # noqa: BLE001 -- a context without a log
            pass

    def _env_ops(self) -> list[str] | None:
        try:
            return list(self.adapter.tool_names())
        except Exception:  # noqa: BLE001 -- an adapter without a tool list: no environment filter
            return None

    def brief(self, task: Any) -> str:
        """Task-start text (bounded: ``brief_skills`` skills, ``brief_tokens`` tokens): the admitted skills that
        match this task -- by the operations and entities their contracts name and the words of the instruction
        (describe.match_score) -- as ``skill__name(args) -- does ...; verifies ...``, with the request to prefer
        them over doing the same steps by hand; then, if room is left, advise-route skills as suggestions."""
        from .describe import approx_tokens, brief_lines, thick_brief
        if self.thick:
            recs = self._executable(task)
            text = thick_brief(recs, prefix=TOOL_PREFIX)
            self.offered = [{"skill": r.name, "score": 1.0} for r in recs]
            self.surface = {**self.surface, "brief_tokens": approx_tokens(text)}
            return text
        instruction = getattr(task, "instruction", "") or ""
        text, shown = brief_lines(self._executable(task), instruction, env_ops=self._env_ops(),
                                  max_skills=self.brief_skills, max_tokens=self.brief_tokens, prefix=TOOL_PREFIX)
        self.offered = shown
        lines = [text] if text else []
        room = self.brief_tokens * 4 - len(text)
        advice = [r for r in self._visible(task) if route(r).route == "advise"] if self.show_advice else []
        for r in advice[: max(0, self.brief_skills - len(shown))]:
            sig = Signature.from_dict(r.signature).render(omit=r.meta.get("pinned_params") or ()) \
                if r.signature else r.name
            line = (f"- suggestion (not a tool; do the steps yourself if they fit): {sig} -- "
                    f"{' '.join(r.doc.split())[:120]} [evidence: {r.status}]")
            if len(line) + 1 > room:
                break
            room -= len(line) + 1
            lines.append(line)
        return "\n".join(lines)

    def backend_mismatch(self, rec: SkillRecord) -> str:
        """"" when the record was validated under the family of the active backend; else why it may not run
        (enforce.backend_mismatch: refuse, never re-run cases inside an episode)."""
        from .enforce import backend_mismatch
        return backend_mismatch(rec, self.backend)

    def tools(self, task: Any) -> list[ToolSpec]:
        from .describe import approx_tokens, thick_description, thick_schema, tool_description
        out = []
        self._listed = {}
        n_tok = 0
        for r in self._executable(task):         # SWM3: a record queued for revalidation is not auto-executable
            self._listed[r.name] = (r.version, r.full_digest)
            desc = thick_description(r) if self.thick else tool_description(r)
            schema = thick_schema(r) if self.thick else (r.tool_schema or {"type": "object", "properties": {}})
            n_tok += approx_tokens(TOOL_PREFIX + r.name) + approx_tokens(desc) + approx_tokens(json.dumps(schema))
            out.append(ToolSpec(TOOL_PREFIX + r.name, desc, schema, self._handler(r.name), self.name))
        self.surface = {**self.surface, "tools": len(out), "tool_tokens": n_tok,
                        "skills": [t.name[len(TOOL_PREFIX):] for t in out]}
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
        from .describe import refusal_hint
        d = {"skill": name, "executed": False, "code": code, "reason": text[:400], **extra}
        d["next"] = refusal_hint(code, establish=extra.get("establish"))      # what the executor can do now
        self.decisions.append(d)
        try:
            ctx.log(self.name, "skill_rejected", **d)
        except Exception:  # noqa: BLE001 -- a context without a log
            pass
        return ToolResult(False, f"{text}\n{d['next']}\nDECISION: {json.dumps(d, default=str)[:3000]}")

    # -------------------------------------------------------------------------------------------- execution
    def _handler(self, name: str):
        def handle(ctx: RunContext, args: dict[str, Any]) -> ToolResult:
            return self.invoke(ctx, name, args)
        return handle

    def invoke(self, ctx: RunContext, name: str, args: dict[str, Any], *, _establishing: bool = False) -> ToolResult:
        """Run one admitted skill for the executor. Every check and the run itself happen in the ONE enforcement
        entry point, ``enforce.guarded_run`` (policy "admitted"); this method turns its outcome into the tool
        result, the use record (L3 bookkeeping) and the lifecycle consequences (queue, quarantine)."""
        from . import enforce
        from .anchor import digest as log_digest
        rec = self.library.current(name)
        if rec is None:
            return self._reject(ctx, name, "NOT_ADMITTED",
                                f"skill {name} is not available for execution (not admitted at an execute "
                                "level, or changed since it was listed)")
        src = f"skill:{name}"
        # >>> SWM3 settled rule as a checked precondition of a compiled act skill >>>
        # Only an ADDITIONAL refusal before anything runs: admission, sandbox, contract and evidence classes are
        # untouched. The guard sees the write the skill would make (operation + the agent's arguments) and answers
        # with a text only when a settled learned rule covers the facts looked up in this episode, prescribes
        # another decision, and no other live rule agrees with the call; the same call repeated is executed.
        if self.decision_guard is not None and not _establishing and rec.provenance.kind == "compiled":
            spec = (rec.meta or {}).get("compiled") or {}
            spec = spec.get("spec") if isinstance(spec.get("spec"), dict) else spec
            if spec.get("kind") == "act" and spec.get("op"):
                wargs = {k: args.get(v["param"]) for k, v in (spec.get("args") or {}).items()
                         if isinstance(v, dict) and "param" in v and v["param"] in args}
                try:
                    msg = self.decision_guard(ctx, str(spec["op"]), wargs)
                except Exception:  # noqa: BLE001 -- the guard is advisory machinery: it must never break a run
                    msg = None
                if msg:
                    d = {"skill": name, "executed": False, "code": "RULE_MISMATCH", "reason": msg[:400]}
                    self.decisions.append(d)
                    try:
                        ctx.log(self.name, "skill_rejected", **d)
                    except Exception:  # noqa: BLE001 -- a context without a log
                        pass
                    return ToolResult(False, msg)
        # <<< SWM3 settled rule as a checked precondition <<<

        def execute(action: str, x: dict) -> tuple[bool, Any]:
            return ctx.execute(action, x, source=src)

        def probe_execute(action: str, x: dict) -> tuple[bool, Any]:
            return ctx.execute(action, x, source="probe:skills")

        ex = enforce.guarded_run(self.library, self.adapter, rec, args, execute, policy="admitted",
                                 probe_execute=probe_execute, enforce_contract=self.enforce_contract,
                                 precheck=self.precheck, limits=self.limits, max_actions=self.max_actions,
                                 backend=self.backend, smap=self._map(), max_probes=self.max_probes,
                                 pinned=self._listed.get(name))
        a, fc, pd = ex.args, ex.contract, ex.pre
        rec = ex.rec if ex.rec is not None else rec
        if ex.rejected is not None:
            rj = dict(ex.rejected)
            code, reason = rj.pop("code"), rj.pop("reason")
            queue = rj.pop("queue", None)
            source = rj.pop("source", None)
            if queue:
                self._queue(rec, *queue)
            if code not in ("PRECONDITION_FALSE", "PRECONDITION_UNKNOWN"):
                return self._reject(ctx, name, code, reason, **rj)
            if source == "dry_run":
                # the skill's own require() stopped the dry run (a condition the contract has no predicate for)
                use = {"skill": name, "version": rec.version, "ok": False, "pre": False, "reason": reason,
                       **self.context}
                self.uses.append(use)
                ctx.log(self.name, "skill_pre_failed", skill=name, reason=reason)
                return self._reject(ctx, name, "PRECONDITION_FALSE",
                                    f"skill {name} does not apply here (precondition): {reason}. "
                                    "Nothing was written.", source="dry_run")
            pd_extra: dict[str, Any] = {}
            if pd.code == "PRECONDITION_FALSE" and not _establishing:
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
            use = {"skill": name, "version": rec.version, "ok": False, "pre": False, "reason": pd.reason,
                   "code": pd.code, **self.context}
            self.uses.append(use)
            ctx.log(self.name, "skill_pre_failed", skill=name, reason=pd.reason, code=pd.code)
            what = "does not apply here (precondition is FALSE)" if pd.code == "PRECONDITION_FALSE" else \
                "is not executed automatically (applicability UNKNOWN)"
            return self._reject(ctx, name, pd.code, f"skill {name} {what}: {pd.reason}. Nothing was written.",
                                failed=pd.failed[:4], dry_run=ex.dry_fail or None, **pd_extra)
        pre_info = pd.to_dict() if pd is not None else None
        run, broker, logs, retried = ex.run, ex.broker, ex.logs, ex.retried
        suspect = ""
        if broker.contract_violations:
            suspect = "contract violation at use: " + broker.contract_violations[0]
            rec.meta = {**rec.meta, "contract_violation": {"args": a, "violations": broker.contract_violations[:5],
                                                           "run_id": self.run_id}}
            try:
                if hasattr(self.library, "quarantine"):     # SWM3: machine-readable reason; previous version back
                    self.library.quarantine(rec, "CONTRACT_VIOLATION", suspect[:300],
                                            detail={"violations": broker.contract_violations[:5]},
                                            adapter=self.adapter, smap=self._map())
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
        if fc is not None:
            pr = ex.post
            if pr is not None:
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
               "log_digest": log_digest(logs), **self.context}
        if fc is not None:
            use.update({"route": "execute", "contract_version": fc.get("version"), "pre_check": pre_info,
                        "post": post_state, "failure": failure, "retried": retried,
                        "contract_digest": rec.contract_digest,
                        "unverified": bool(run.ok and post_state == "UNKNOWN"),
                        "deferred_component_checks": ex.deferred[:6] or None})
        self.uses.append(use)
        ctx.log(self.name, "skill_use", **use)
        # decision 3: what a LATER observation of the episode could contradict -- the writes this use made, and
        # where the episode stood when it returned (kept out of the logged / stored use)
        use["_writes"] = [{"action": x["action"], "args": x["args"], "obs": x.get("obs", "")}
                          for x in executed if x.get("write") and x.get("ok")]
        use["_after"] = len(getattr(ctx, "transitions", []) or [])
        if ok and fc is not None and rec.provenance.kind == "compiled":
            # SWM3 thick skills: a compact, structured result that REPLACES the raw observations (fields only)
            return ToolResult(True, json.dumps({"ok": True, "verified": True, "result": run.result},
                                               default=str)[:12000])
        obs = {"ok": ok, "result": run.result if ok or fc is None else None, "error": run.error[:500] or None,
               "violations": run.violations[:5] or None, "actions": [x.get("key") for x in logs][:40],
               "readbacks": [{"check": r["description"], "holds": r["holds"]} for r in readbacks] or None,
               "suspect": suspect or None}
        if fc is not None:
            obs.update({"postconditions": post_state, "failure": failure})
            if not ok and run.ok:
                obs["claimed_result"] = run.result       # what the skill returned; NOT confirmed by observation
            if failure is not None:
                from .describe import FAILED_HINT
                obs["next"] = FAILED_HINT
        if fc is None:
            obs["ok"] = run.ok                           # contract enforcement switched off: the run's own flag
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
    def contradiction(self, use: dict[str, Any], transitions: Any) -> str:
        """Decision 3: was the effect a writing skill claimed CONTRADICTED by a later observation of the same
        episode? A read the agent (or anyone) made after the use, of the object the adapter's read-back probe of
        that write names, on which the probe's predicate does not hold -- looked for only up to the next write of
        the episode (after it the state is someone else's doing). "" = no contradiction observed."""
        writes = use.get("_writes") or []
        later = list(transitions or [])[int(use.get("_after") or 0):]
        if not writes or not later:
            return ""
        for w in writes:
            try:
                probes = self.adapter.readback_probes(w["action"], w["args"], w.get("obs", ""))
            except Exception:  # noqa: BLE001
                probes = []
            for p in probes:
                for tr in later:
                    act, a = getattr(tr, "action", None), dict(getattr(tr, "args", {}) or {})
                    try:
                        if self.adapter.is_write(act, a):
                            break
                    except Exception:  # noqa: BLE001
                        break
                    if act == p.action and a == dict(p.args) and getattr(tr, "ok", False):
                        try:
                            holds = bool(p.predicate(True, str(getattr(tr, "observation", ""))))
                        except Exception:  # noqa: BLE001
                            holds = True
                        if not holds:
                            return f"{p.description}: a later read of the episode (step {getattr(tr, 'step', '?')}) " \
                                   "shows otherwise"
        return ""

    def settle(self, *, episode_ok: bool | None, transitions: Any = None) -> list[Any]:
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
                contra = self.contradiction(u, transitions) if u.get("ok") else ""
                u = {k: v for k, v in u.items() if not k.startswith("_")}
                if contra:                     # decision 3: a later observed contradiction of the claimed effect
                    u = {**u, "ok": False, "failure": {"code": "EFFECT_CONTRADICTED", "reason": contra[:300]}}
                    code = "EFFECT_CONTRADICTED"
                out.append(record_use(self.library, rec, ok=u["ok"], readbacks_hold=u.get("readbacks_hold"),
                                      episode_ok=episode_ok, run_id=self.run_id, detail=u,
                                      adapter=self.adapter, smap=self._map(),
                                      code={"POSTCONDITION_FALSE": "POSTCONDITION_FAILED",
                                            "INVARIANT_VIOLATED": "INVARIANT_FAILED",
                                            "PARTIAL_EXECUTION": "POSTCONDITION_FAILED",
                                            "EFFECT_CONTRADICTED": "EFFECT_CONTRADICTED"}.get(code, "")))
        self.uses = []
        return out


__all__ = ["SkillsPlugin", "TOOL_PREFIX"]
