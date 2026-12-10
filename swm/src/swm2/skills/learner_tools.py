"""Learner integration: the skills subsystem's learner tools for ``swm2.learner.engine`` (ARCHITECTURE_V2 §7).

``SkillsKit(...).tools()`` returns five ``ToolSpec``s whose handlers take the ``LearnSession``:

* ``skill_candidates {k?, key?}``  -- LLM-free discovery over the captured traces: ranked effect units (unit id,
  key, instance, family size, read-back available) and the library's current candidates;
* ``skill_synthesize {unit_id}``   -- one synthesis call for that unit (synthesis.py); the output is proposed to the
  library as a candidate with ``llm`` provenance and an L1 case built from the model's ``replay_args`` (whose
  literal provenance in the trace is checked);
* ``skill_admit {name, version?}`` -- the ladder S -> L1 -> L2 (admission.py); L2 cases come LLM-free from other
  traces holding the same unit key (``generalize`` bindings), plus an optional ``ArgProposer`` on practice dev
  instances;
* ``skill_repair {name}``          -- the repair loop for the current version (repair.py);
* ``skill_status {name?}``         -- status, evidence and holds.

Nothing here lets the learner write code into the library directly: the only code that can enter is the recorded
output of a ``skill_synthesize`` / ``skill_repair`` call (``SkillLibrary.verify_provenance``).
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from swm2.runtime.loop import ToolResult, ToolSpec

from .admission import (ArgProposer, Validator, admit, l1_case, l2_case_from_proposer, l2_case_from_unit,
                        trace_steps)
from .equivalence import generated_ids
from .capture import Trace, TraceStore
from .discovery import EffectUnit, discover, families, rank_units
from .generalize import anti_unify, apply_bindings, ground_args, infer_bindings
from .llmlog import LLMCallLog
from .record import RegressionCase, SkillRecord
from .synthesis import DEFAULT_BUDGET, RETRY_BUDGET, synthesize


class SkillsKit:
    def __init__(self, library: Any, adapter: Any, llm: Any, call_log: LLMCallLog, validator: Validator, *,
                 traces: TraceStore | Iterable[Trace], learner_run: str, proposer: ArgProposer | None = None,
                 practice_instances: Iterable[str] = (), mode: str = "swm2", max_l2: int = 3,
                 budget: int = DEFAULT_BUDGET, retry_budget: int = RETRY_BUDGET):
        self.library = library
        self.budget = budget                       # max_tokens of a synthesis / repair call, and of its one retry
        self.retry_budget = retry_budget
        self.adapter = adapter
        self.llm = llm
        self.log = call_log
        self.validator = validator
        self.traces = traces if isinstance(traces, TraceStore) else TraceStore(traces)
        self.learner_run = learner_run
        self.proposer = proposer
        self.practice = list(practice_instances)
        self.mode = mode
        self.max_l2 = max_l2
        self._units: list[EffectUnit] | None = None
        self.unit_of: dict[str, str] = {}          # skill name -> unit id
        self.synth_failures: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------------------------- discovery
    def units(self) -> list[EffectUnit]:
        if self._units is None:
            self._units = discover(self.traces.all(), self.adapter)
        return self._units

    def unit(self, unit_id: str) -> EffectUnit:
        for u in self.units():
            if u.unit_id == unit_id:
                return u
        raise KeyError(f"no unit {unit_id!r}")

    def same_key(self, key: str) -> list[EffectUnit]:
        return [u for u in self.units() if u.key == key]

    def candidates(self, k: int = 20, key: str | None = None) -> list[dict[str, Any]]:
        fam = {f.key: len(f.traces) for f in families(self.units(), min_traces=1)}
        out = []
        for u in rank_units(self.units()):
            if key and u.key != key:
                continue
            out.append({"unit_id": u.unit_id, "key": u.key, "instance": u.instance_ref, "traces_with_key": fam[u.key],
                        "readback": u.has_readback, "episode_success": u.episode_success,
                        "slice": u.slice_steps})
            if len(out) >= k:
                break
        return out

    # -------------------------------------------------------------------------------------------- synthesis
    def synthesize(self, unit_id: str) -> dict[str, Any]:
        u = self.unit(unit_id)
        tr = self.traces.get(u.trace_id)
        others = [x for x in self.same_key(u.key) if x.trace_id != u.trace_id]
        res = synthesize(self.llm, self.log, u, tr, self.adapter, learner_run=self.learner_run, other_units=others,
                         budget=self.budget, retry_budget=self.retry_budget)
        if res.status != "ok" or res.record is None:
            self.synth_failures.append({"unit": unit_id, "error": res.error, "calls": res.call_ids})
            return {"ok": False, "unit": unit_id, "error": res.error, "calls": res.call_ids, "cost": res.cost_usd}
        rec = res.record
        if self.library.versions(rec.name):
            rec.version = self.library.next_version(rec.name)
        prov, ungrounded = ground_args(res.replay_args, tr, skill_doc=rec.doc)
        for k, v in res.arg_provenance.items():
            if k in prov:
                prov[k] = f"{prov[k]} (model: {v[:80]})"
        rec.regression_cases.append(l1_case(rec, tr, self.adapter, res.replay_args,
                                            source=f"llm:{res.call_ids[-1]}", unit_steps=[u.write_step],
                                            require_all=True, arg_provenance=prov))
        if ungrounded:
            rec.meta["case_holds"] = [f"replay args not found in the source trace: {ungrounded}"]
            rec.holds = list(rec.meta["case_holds"])
        rec.meta["replay_args_ungrounded"] = ungrounded
        self.library.propose(rec)
        self.unit_of[rec.name] = unit_id
        return {"ok": True, "unit": unit_id, "record_id": rec.record_id, "name": rec.name, "calls": res.call_ids,
                "cost": res.cost_usd, "replay_args": res.replay_args, "ungrounded_args": ungrounded}

    # -------------------------------------------------------------------------------------------- admission
    def l2_cases(self, rec: SkillRecord) -> list[RegressionCase]:
        out: list[RegressionCase] = []
        l1 = [c for c in rec.regression_cases if c.level == "L1"]
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        if unit_id and l1:
            u = self.unit(unit_id)
            b = infer_bindings(l1[0].args, u.request)
            # review fix 6 (LT1): the signature first (a fresh candidate has not been through the gate yet), so the
            # declared defaults are the skill's own
            sig = rec.signature or {}
            if not sig:
                try:
                    from .signature import signature_from_source
                    sig = signature_from_source(rec.code, rec.name, require_annotations=False).to_dict()
                except Exception:  # noqa: BLE001 -- the gate will reject it
                    sig = {}
            defaults = {p["name"]: p.get("default") for p in sig.get("params") or [] if p.get("has_default")}
            src_instances = {c.instance_ref for c in l1}
            seen = set()
            for o in self.same_key(u.key):
                if o.instance_ref in src_instances or o.instance_ref in seen:
                    continue
                # Partial bindings. A BOUND parameter (its L1 value is a field of the compared request) takes the
                # other request's value, or its declared default when that request lacks the field -- the field is
                # compared, so a wrong default fails. An UNBOUND parameter (not expressed in the request) keeps an
                # empty L1 value ([], {}, None, "") or an L1 value equal to its declared default; anything else
                # cannot be derived LLM-free and the instance is skipped.
                args: dict[str, Any] | None = {}
                for k, v in l1[0].args.items():
                    if k in b:
                        got = apply_bindings({k: b[k]}, o.request)
                        if got is not None:
                            args[k] = got[k]
                        elif k in defaults:
                            args[k] = defaults[k]
                    elif v in ([], {}, None, "") and not isinstance(v, bool):
                        args[k] = v
                    elif k in defaults and json.dumps(defaults[k], sort_keys=True, default=str) == \
                            json.dumps(v, sort_keys=True, default=str):
                        args[k] = v
                if set(args) != set(l1[0].args):
                    missing = sorted(set(l1[0].args) - set(args or {}))
                    rec.meta.setdefault("l2_unbound", []).append(f"{o.unit_id}: unbound {missing}")
                    continue
                # an argument holding an id generated by an EARLIER write of that trace cannot be reproduced on a
                # fresh instance (the skill does not make that write): not an independent instance of the unit
                gen = generated_ids(trace_steps(self.traces.get(o.trace_id), self.adapter))
                txt = json.dumps(args, ensure_ascii=False)
                dep = sorted(g for g in gen if g in txt)
                if dep:
                    rec.meta.setdefault("l2_unbound", []).append(
                        f"{o.unit_id}: depends on id(s) generated by earlier writes {dep[:3]}")
                    continue
                seen.add(o.instance_ref)
                out.append(l2_case_from_unit(rec, self.traces.get(o.trace_id), o.write_step, args, self.adapter,
                                             prov={k: (f"bound from {o.unit_id} request at {b[k].path}" if k in b else
                                                       "empty / declared default equal to the L1 value (not in "
                                                       "the request)")
                                                   for k in args}))
                if len(out) >= self.max_l2:
                    break
        if self.proposer is not None and len(out) < 2:
            for inst in self.practice:
                if inst in {c.instance_ref for c in out + l1}:
                    continue
                try:
                    out.append(l2_case_from_proposer(rec, self.proposer, self.adapter, inst))
                except Exception as e:  # noqa: BLE001 -- no proposal for this instance
                    rec.meta.setdefault("l2_proposer_errors", []).append(f"{inst}: {e}"[:200])
                if len(out) >= self.max_l2:
                    break
        return out

    def varying(self, rec: SkillRecord) -> tuple[set[str], int]:
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        if not unit_id:
            return set(), 1
        u = self.unit(unit_id)
        same = self.same_key(u.key)
        _, varying = anti_unify([x.request for x in same])
        return varying, max(1, len({x.instance_ref for x in same}))

    def admit(self, name: str, version: int | None = None) -> dict[str, Any]:
        rec = self.library.get(name, version)
        if rec is None:
            return {"ok": False, "error": f"no skill {name}"}
        if rec.status != "candidate":
            return {"ok": False, "error": f"{rec.record_id} is {rec.status}, not a candidate"}
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        traces = [self.traces.get(self.unit(unit_id).trace_id)] if unit_id else []
        varying, n_inst = self.varying(rec)
        if n_inst > 1:
            traces += [self.traces.get(u.trace_id) for u in self.same_key(self.unit(unit_id).key)
                       if u.trace_id != traces[0].trace_id]
        res = admit(self.library, rec, self.validator, traces=traces, mode=self.mode, l2_cases=self.l2_cases(rec),
                    varying_values=varying)
        return {"ok": True, **res.summary()}

    def repair(self, name: str) -> dict[str, Any]:
        from .repair import repair
        rec = self.library.get(name)
        if rec is None:
            return {"ok": False, "error": f"no skill {name}"}
        failing = []
        for case in rec.regression_cases:
            r = self.validator.run_case(rec, case, self.library.sources_for(rec, admitted_only=False))
            if r.verdict != "pass":
                failing.append(r)
        if not failing and not rec.gate.get("rejections") and not rec.holds:
            return {"ok": False, "error": f"{rec.record_id} passes its cases; nothing to repair"}
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        traces = [self.traces.get(self.unit(unit_id).trace_id)] if unit_id else []
        out = repair(self.llm, self.log, self.library, rec, failing, self.validator, learner_run=self.learner_run,
                     traces=traces, mode=self.mode, l2_cases=self.l2_cases(rec), budget=self.budget,
                     retry_budget=self.retry_budget)
        if out.fixed is not None:
            self.unit_of[out.fixed.name] = unit_id or ""
        return {"ok": out.fixed is not None, "attempts": out.attempts, "retired": out.retired,
                "fixed": out.fixed.record_id if out.fixed else None, "cost": out.cost_usd}

    def status(self, name: str | None = None) -> list[dict[str, Any]]:
        recs = self.library.records() if name is None else self.library.versions(name)
        return [{"record_id": r.record_id, "status": r.status, "route": r.route_default, "evidence":
                 r.evidence_summary(), "holds": r.holds, "repairs": r.repairs} for r in recs]

    # -------------------------------------------------------------------------------------------- tools
    def tools(self) -> list[ToolSpec]:
        def j(x: Any) -> str:
            return json.dumps(x, default=str, ensure_ascii=False)[:8000]

        def t_candidates(session: Any, a: dict[str, Any]) -> ToolResult:
            return ToolResult(True, j({"units": self.candidates(int(a.get("k", 20)), a.get("key")),
                                       "library_candidates": [r.record_id for r in self.library.candidates()]}))

        def t_synth(session: Any, a: dict[str, Any]) -> ToolResult:
            r = self.synthesize(str(a["unit_id"]))
            return ToolResult(bool(r.get("ok")), j(r))

        def t_admit(session: Any, a: dict[str, Any]) -> ToolResult:
            r = self.admit(str(a["name"]), a.get("version"))
            return ToolResult(bool(r.get("ok")), j(r))

        def t_repair(session: Any, a: dict[str, Any]) -> ToolResult:
            r = self.repair(str(a["name"]))
            return ToolResult(bool(r.get("ok")), j(r))

        def t_status(session: Any, a: dict[str, Any]) -> ToolResult:
            return ToolResult(True, j(self.status(a.get("name"))))

        obj = {"type": "object", "additionalProperties": False}
        return [
            ToolSpec("skill_candidates", "List effect units discovered in the captured traces (LLM-free), ranked "
                     "for synthesis, and the library's current skill candidates.",
                     {**obj, "properties": {"k": {"type": "integer"}, "key": {"type": "string"}}}, t_candidates,
                     "skills"),
            ToolSpec("skill_synthesize", "Write a skill for one effect unit (one LLM call). The result is stored "
                     "as a candidate (never visible to the executor until admitted).",
                     {**obj, "properties": {"unit_id": {"type": "string"}}, "required": ["unit_id"]}, t_synth,
                     "skills"),
            ToolSpec("skill_admit", "Validate a candidate: static gate, replay on its source instance (L1), and on "
                     "other dev instances (L2). Moves it up the admission ladder as far as the evidence allows.",
                     {**obj, "properties": {"name": {"type": "string"}, "version": {"type": "integer"}},
                      "required": ["name"]}, t_admit, "skills"),
            ToolSpec("skill_repair", "Repair a skill that failed validation or use (at most 2 rounds x 2 draws; "
                     "the third repair retires it).",
                     {**obj, "properties": {"name": {"type": "string"}}, "required": ["name"]}, t_repair, "skills"),
            ToolSpec("skill_status", "Status, evidence and holds of the library's skills.",
                     {**obj, "properties": {"name": {"type": "string"}}}, t_status, "skills"),
        ]


__all__ = ["SkillsKit"]
