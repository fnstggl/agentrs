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
                        reference_writes, trace_steps)
from .equivalence import generated_ids
from .capture import Trace, TraceStore
from .discovery import EffectUnit, discover, families, rank_units, recurring_sequences
from .generalize import _get_generic, anti_unify, apply_bindings, ground_args, infer_bindings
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
        self.max_l2 = max_l2                       # caps PROPOSER-made L2 cases only; trace-derived cases are all run
        self._units: list[EffectUnit] | None = None
        self.unit_of: dict[str, str] = {}          # skill name -> unit id
        self.synth_failures: list[dict[str, Any]] = []
        self.last_ladder: Any = None               # admission.LadderResult of the last admit / lift call
        self.reuse_calls = False                   # auto pipeline: reuse an identical logged call after a restart
        self.default_unbound_optionals = False     # auto pipeline: see ``_default_unbound``
        self.subfamilies = False                   # SWM3 decision 1 (auto pipeline turns it on)
        self._subs: Any = None
        self.origin = "fake"                       # origin of the run's traces for COMPILED records (component)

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

    # ---- SWM3 decision 1: sub-families. A skill's unit is the SUB-FAMILY of its source unit: the units of the same
    # key whose categorical request fields (compile.subfamily) carry the same values. With ``subfamilies`` off, or
    # for a record that is not marked specialised, the family is the whole key (as before).
    def sub_of(self, u: EffectUnit) -> str:
        if not self.subfamilies:
            return ""
        if self._subs is None or self._subs[0] is not self._units:
            self._subs = (self._units, {})
        memo = self._subs[1]
        if u.unit_id not in memo:
            from .compile import subfamily
            memo[u.unit_id] = subfamily(u, self.units(), self.traces.traces)
        return memo[u.unit_id]

    def subkey(self, u: EffectUnit) -> str:
        sub = self.sub_of(u)
        return u.key + ("#" + sub if sub else "")

    def family(self, u: EffectUnit, rec: SkillRecord | None = None) -> list[EffectUnit]:
        """The units a skill made from ``u`` is validated on and stands for."""
        same = self.same_key(u.key)
        if rec is not None and "subfamily" not in rec.meta:
            return same                                   # a family-level skill (e.g. a compiled act skill)
        sub = rec.meta["subfamily"] if rec is not None else self.sub_of(u)
        if not sub:
            return same
        return [x for x in same if self.sub_of(x) == sub]

    def candidates(self, k: int = 20, key: str | None = None) -> list[dict[str, Any]]:
        fam = {f.key: len(f.traces) for f in families(self.units(), min_traces=1)}
        have = self._skills_by_key()
        out = []
        for u in rank_units(self.units()):
            if key and u.key != key:
                continue
            out.append({"unit_id": u.unit_id, "key": u.key, "instance": u.instance_ref, "traces_with_key": fam[u.key],
                        "readback": u.has_readback, "episode_success": u.episode_success,
                        "slice": u.slice_steps, "skills": have.get(u.key, [])})
            if len(out) >= k:
                break
        return out

    def _skills_by_key(self) -> dict[str, list[str]]:
        """unit key (" > "-joined for a sequence; ``<key>#<sub-family>`` for a specialised skill) -> {record_id,
        status, source unit} of the library's non-retired skills for it."""
        out: dict[str, list[dict[str, str]]] = {}
        for r in self.library.records():
            if r.status != "retired" and r.unit_key:
                sub = str(r.meta.get("subfamily") or "")
                out.setdefault(r.unit_key + ("#" + sub if sub else ""), []).append(
                    {"record_id": r.record_id, "status": r.status, "unit": str(r.meta.get("unit", "")),
                     "route": r.route_default, "family_level": "subfamily" not in r.meta})
        return out

    # -------------------------------------------------------------------------------------------- synthesis
    def synthesize(self, unit_id: str) -> dict[str, Any]:
        u = self.unit(unit_id)
        tr = self.traces.get(u.trace_id)
        others = [x for x in self.family(u) if x.trace_id != u.trace_id]
        res = synthesize(self.llm, self.log, u, tr, self.adapter, learner_run=self.learner_run, other_units=others,
                         budget=self.budget, retry_budget=self.retry_budget, reuse=self.reuse_calls)
        if res.status != "ok" or res.record is None:
            self.synth_failures.append({"unit": unit_id, "error": res.error, "calls": res.call_ids})
            return {"ok": False, "unit": unit_id, "error": res.error, "calls": res.call_ids, "cost": res.cost_usd}
        rec = res.record
        if self.library.versions(rec.name):
            rec.version = self.library.next_version(rec.name)
        if self.default_unbound_optionals:
            res.replay_args, dropped = self._default_unbound(rec, res.replay_args, u.request)
            if dropped:
                rec.meta["replay_args_defaulted"] = dropped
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
        if getattr(self, "_mined_meta", None):
            rec.meta.update(self._mined_meta)
        if isinstance(res.proposed_contract, dict):
            rec.meta["proposed_contract"] = res.proposed_contract     # SWM3: checked on the validation cases
        if self.subfamilies:
            rec.meta["subfamily"] = self.sub_of(u)                    # decision 1: its unit is this sub-family
        self.library.propose(rec)
        self.unit_of[rec.name] = unit_id
        return {"ok": True, "unit": unit_id, "record_id": rec.record_id, "name": rec.name, "calls": res.call_ids,
                "cost": res.cost_usd, "replay_args": res.replay_args, "ungrounded_args": ungrounded}

    @staticmethod
    def _default_unbound(rec: SkillRecord, replay: dict[str, Any], request: dict[str, Any]
                         ) -> tuple[dict[str, Any], list[str]]:
        """Replay arguments without the values the model gave for OPTIONAL parameters that are not fields of the
        unit's write request (so the declared default applies in the L1 case). Such a value can never be derived
        LLM-free for another instance (``_bind_args_prov``: an unbound parameter must be empty or at its default),
        which would leave the skill without any L2 case for ever; with the default the L1 replay must still pass
        and every L2 case runs with the same default. Nothing is dropped for a required parameter."""
        try:
            from .signature import signature_from_source
            sig = signature_from_source(rec.code, rec.name, require_annotations=False).to_dict()
        except Exception:  # noqa: BLE001 -- the gate will reject it
            return dict(replay), []
        defaults = {p["name"]: p.get("default") for p in sig.get("params") or [] if p.get("has_default")}
        bound = infer_bindings(replay, request)
        dropped = [k for k, v in replay.items() if k in defaults and k not in bound
                   and not (v in ([], {}, None, "") and not isinstance(v, bool))
                   and json.dumps(defaults[k], sort_keys=True, default=str) != json.dumps(v, sort_keys=True,
                                                                                         default=str)]
        return {k: v for k, v in replay.items() if k not in dropped}, dropped

    # -------------------------------------------------------------------------------------------- SWM3: mining
    def mined(self, k: int = 10, **kw: Any) -> list[Any]:
        """Recurring multi-action patterns of the captured traces (mining.mine), best first."""
        from .mining import mine
        return mine(self.traces.all(), self.adapter, **kw)[:k]

    def synthesize_mined(self, pattern_id: str, **kw: Any) -> dict[str, Any]:
        """Synthesise a skill for a mined pattern: its anchor is the last write of the pattern's first occurrence
        (an effect unit, so the prompt, the L1 case and the L2 cases are the usual ones); the pattern is recorded on
        the candidate (``meta["mined_pattern"]``) before it is proposed."""
        pat = next((m for m in self.mined(k=10 ** 6, **kw) if m.pattern_id == pattern_id), None)
        if pat is None:
            return {"ok": False, "error": f"no mined pattern {pattern_id}"}
        known = {u.unit_id for u in self.units()}
        occ = pat.occurrences[0]
        anchors = [f"{occ['trace_id']}#{i}" for i, s in zip(occ["steps"], pat.sigs) if s.startswith("W:")]
        anchors = [a for a in anchors if a in known]
        if not anchors:
            return {"ok": False, "error": f"pattern {pattern_id} has no write that is an effect unit"}
        self._mined_meta = {"mined_pattern": pat.pattern_id,
                            "mined": {"sigs": list(pat.sigs), "support": pat.support, "score": pat.score,
                                      "params": [p["name"] for p in pat.params],
                                      "prerequisites": pat.prerequisites, "state_change": pat.state_change}}
        try:
            out = self.synthesize(anchors[-1])
        finally:
            self._mined_meta = None
        return {**out, "pattern": pat.pattern_id}

    # -------------------------------------------------------------------------------------------- SWM3: compile
    def compiled_candidates(self, min_support: int = 2) -> list[dict[str, Any]]:
        """Deterministically compiled whole-procedure candidates (compile.py; no LLM): gather skills from the
        recurring lookup sequences and act skills from the recurring decision writes. -> [{"ckey", "kind", "spec",
        "digest", "n_instances", "thickness", ...}], best first."""
        from . import compile as C
        out = []
        try:
            smap = getattr(self, "map_compile", None)   # SWMConfig.skills_map_compile: a loader of the map, or None
            smap = smap() if callable(smap) else smap
            for g in C.mine_gather(self.traces.all(), self.adapter, min_support=min_support,
                                   **({"smap": smap} if smap is not None else {})):
                spec = g["spec"]
                out.append({"ckey": "gather:" + g["root_op"], "kind": "gather", "spec": spec, "mined": g,
                            "digest": C.spec_digest(spec), "n_instances": len(g["exact"]),
                            "thickness": 1 + len(spec["reads"]) + len(spec["consts"])})
        except Exception as e:  # noqa: BLE001 -- mining never breaks the job
            self.synth_failures.append({"unit": "gather", "error": f"{type(e).__name__}: {e}"[:300], "calls": []})
        try:
            for a in C.mine_act(self.units(), self.traces.traces, self.adapter, min_support=min_support):
                enums = {k: sorted({C._body(u.request).get(k) for u in self.same_key(a["key"])
                                    if C._body(u.request).get(k) is not None}, key=str) for k in a["enums"]}
                out.append({"ckey": "act:" + a["key"], "kind": "act", "spec": a["spec"], "mined": {**a, "enums": enums},
                            "digest": C.spec_digest({"spec": a["spec"], "enums": enums}),
                            "n_instances": a["n_instances"], "thickness": sum(len(v) for v in enums.values())})
        except Exception as e:  # noqa: BLE001
            self.synth_failures.append({"unit": "act", "error": f"{type(e).__name__}: {e}"[:300], "calls": []})
        return out

    def propose_compiled(self, cand: dict[str, Any]) -> dict[str, Any]:
        """Render a compiled candidate and store it as a library candidate with its L1 case (provenance
        "compiled": the code is the template output of its spec; library.verify_provenance re-renders it)."""
        from . import compile as C
        from .record import Provenance
        spec, kind = cand["spec"], cand["kind"]
        compiler = C.GATHER if kind == "gather" else C.ACT
        try:
            code = C.render(compiler, spec)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"spec does not compile: {e}"[:300]}
        name = spec["name"]
        version = self.library.next_version(name) if self.library.versions(name) else 1
        m = cand["mined"]
        fp = self.adapter.catalogue().fingerprint()
        meta: dict[str, Any] = {"origin": "swm3-compile", "kind": kind, "supersedes_on_ladder": True,
                                "compiled": {"compiler": compiler, "spec": spec, "digest": cand["digest"]}}
        if kind == "gather":
            order = sorted(m["exact"], key=lambda r: (not self.traces.get(m["instances"][r]).success, r))
            if not order:
                return {"ok": False, "error": "no instance reproduces the lookups exactly"}
            ref = order[0]
            tr = self.traces.get(m["instances"][ref])
            exp = C.expected_reads(tr, self.adapter, spec)
            root = next((e for e in exp if e["op"] == spec["root"]["op"]
                         and e["args"] == C._canon(m["root_args"][ref])), None)
            steps = [e["step"] for e in exp if e.get("core")] or [exp[0]["step"]]
            prov = Provenance(learner_run=self.learner_run, kind="compiled", transform=compiler, origin=self.origin,
                              source_transitions=[f"trace:{tr.trace_id}#{i}" for i in steps]
                              + [f"trace:{m['instances'][r]}" for r in order[1:6]])
            if m.get("map") is not None:   # map-informed compilation: what the map decided, for the audit
                meta["map_informed"] = m["map"]
            meta.update({"read_only": True, "instance": ref, "gather": {"root_op": m["root_op"],
                                                                        "support": m["support"]},
                         "proposed_contract": C.gather_contract(
                             spec, C._obs_json(next((s.obs for s in tr.steps if root and s.i == root["step"]), "")))})
            rec = SkillRecord(name=name, version=version, code=code, doc=C.doc_of(spec),
                              unit_key="gather:" + m["root_op"], provenance=prov, meta=meta)
            args = dict(m["root_args"][ref])
            rec.regression_cases.append(RegressionCase(
                f"L1:{tr.trace_id}#gather", ref, args, "L1", f"trace:{tr.trace_id}#{steps[0]}",
                {k: "argument of the root lookup in the trace (from the task text)" for k in args}, [], True, [],
                fp, expected_reads=exp))
        else:
            src = self.unit(m["units"][0])
            tr = self.traces.get(src.trace_id)
            others = [u for u in self.same_key(src.key) if u.unit_id != src.unit_id]
            prov = Provenance(learner_run=self.learner_run, kind="compiled", transform=compiler, origin=self.origin,
                              source_transitions=[f"trace:{src.unit_id}"] + [f"trace:{u.unit_id}" for u in others[:5]])
            meta.update({"unit": src.unit_id, "instance": src.instance_ref, "act": {"enums": m["enums"]},
                         "proposed_contract": C.act_contract(m["enums"])})
            rec = SkillRecord(name=name, version=version, code=code, doc=C.doc_of(spec), unit_key=src.key,
                              provenance=prov, meta=meta)
            args = {p["name"]: C._body(src.request)[p["name"]] for p in spec["params"]}
            prov_args, ungrounded = ground_args(args, tr, skill_doc=rec.doc)
            rec.regression_cases.append(l1_case(rec, tr, self.adapter, args, source=f"trace:{src.unit_id}",
                                                unit_steps=[src.write_step], require_all=True,
                                                arg_provenance={k: prov_args.get(k) or "the write's own request"
                                                                for k in args}))
            self.unit_of[name] = src.unit_id
        try:
            self.library.propose(rec)
        except Exception as e:  # noqa: BLE001 -- e.g. provenance refused
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
        return {"ok": True, "record_id": rec.record_id, "name": name, "kind": kind, "cost": 0.0, "calls": []}

    MAX_GATHER_L2 = 8

    def _gather_l2(self, rec: SkillRecord, l1: list[RegressionCase]) -> list[RegressionCase]:
        """L2 cases of a compiled gather skill: other REAL instances whose trace holds its root lookup and whose
        lookups the spec reproduces exactly (compile.exact_on), chosen so that every read of the spec is exercised
        (least covered first), at most MAX_GATHER_L2. Arguments: that trace's own root-lookup arguments."""
        from . import compile as C
        spec = (rec.meta.get("compiled") or {}).get("spec") or {}
        g = next((x for x in C.mine_gather(self.traces.all(), self.adapter, min_support=1)
                  if x["root_op"] == spec.get("root", {}).get("op")), None)
        if g is None:
            return []
        src = {c.instance_ref for c in l1}
        have = {c.instance_ref for c in rec.regression_cases}
        read_ops = C._read_ops(self.adapter)
        recurring = C._recurring(self.traces.all(), read_ops)
        pool = []
        for ref, tid in sorted(g["instances"].items()):
            if ref in src:
                continue
            tr = self.traces.get(tid)
            reads = C._sources(tr, read_ops, self.adapter, recurring)
            if C.exact_on(spec, tr, reads):
                pool.append((ref, tr, set(C.predicted_requests(spec, reads)[1])))
        cover: dict[str, int] = {}
        chosen = [p for p in pool if p[0] in have]
        for _, _, fired in chosen:
            for f in fired:
                cover[f] = cover.get(f, 0) + 1
        rest = [p for p in pool if p[0] not in have]
        while rest and len(chosen) < self.MAX_GATHER_L2:
            rest.sort(key=lambda p: (-sum(1 for f in p[2] if cover.get(f, 0) < 2), not p[1].success, p[0]))
            p = rest.pop(0)
            chosen.append(p)
            for f in p[2]:
                cover[f] = cover.get(f, 0) + 1
        fp = self.adapter.catalogue().fingerprint()
        out = []
        for ref, tr, _ in chosen:
            args = dict(g["root_args"][ref])
            exp = C.expected_reads(tr, self.adapter, spec)
            step = next((e["step"] for e in exp if e["op"] == spec["root"]["op"]), 0)
            out.append(RegressionCase(f"L2:{tr.trace_id}#gather", ref, args, "L2", f"trace:{tr.trace_id}#{step}",
                                      {k: f"{tr.trace_id}: argument of the root lookup" for k in args}, [], True,
                                      [], fp, expected_reads=exp))
        return out

    # -------------------------------------------------------------------------------------------- composition
    def occurrences(self, keys: Iterable[str]) -> list[list[EffectUnit]]:
        """Every place where the unit keys ``keys`` occur consecutively (repeats collapsed, as in
        ``discovery.recurring_sequences``) in a trace; one occurrence (the first) per trace."""
        keys = list(keys)
        per: dict[str, list[list[EffectUnit]]] = {}
        for u in sorted(self.units(), key=lambda u: (u.trace_id, u.write_step)):
            runs = per.setdefault(u.trace_id, [])
            if runs and runs[-1][-1].key == u.key:
                continue                                  # a repeat of the same key: keep the first write
            runs.append([u])
        out = []
        for tid, runs in per.items():
            flat = [r[0] for r in runs]
            for i in range(len(flat) - len(keys) + 1):
                if [x.key for x in flat[i:i + len(keys)]] == keys:
                    out.append(flat[i:i + len(keys)])
                    break
        return out

    @staticmethod
    def seq_id(occ: list[EffectUnit]) -> str:
        return f"seq:{occ[0].trace_id}#{','.join(str(u.write_step) for u in occ)}"

    def occurrence(self, seq_id: str) -> list[EffectUnit]:
        tid, steps = seq_id[len("seq:"):].rsplit("#", 1)
        want = [int(x) for x in steps.split(",")]
        by = {u.write_step: u for u in self.units() if u.trace_id == tid}
        if not all(w in by for w in want):
            raise KeyError(f"no sequence {seq_id!r}")
        return [by[w] for w in want]

    def covering(self, key: str) -> SkillRecord | None:
        """The admitted, non-composite skill whose unit key is ``key`` (highest level, newest)."""
        recs = [r for r in self.library.admitted() if r.unit_key == key and not r.meta.get("composite")]
        return max(recs, key=lambda r: (r.level == "trusted", r.level == "admitted_L2", r.version)) if recs else None

    def component_args(self, comp: SkillRecord, unit: EffectUnit) -> dict[str, Any] | None:
        """LLM-free arguments for ``comp`` that reproduce ``unit``'s write: the bindings of the component's own L1
        case applied to this write's request (the same partial-binding rule as ``l2_cases``)."""
        l1 = [c for c in comp.regression_cases if c.level == "L1"]
        uid = comp.meta.get("unit")
        if not l1 or not uid:
            return None
        if uid == unit.unit_id:
            return dict(l1[0].args)
        return self._bind_args(comp, l1[0].args, self.unit(uid).request, unit.request)

    def sequences(self, k: int = 10) -> list[dict[str, Any]]:
        """Recurring sequences of unit keys (whole-task / composite candidates) with, per key, the admitted skill
        that covers it (None if none yet)."""
        out = []
        for seq in recurring_sequences(self.units()):
            occ = self.occurrences(seq.keys)
            if not occ:
                continue
            cover = {kk: (self.covering(kk).name if self.covering(kk) else None) for kk in seq.keys}
            out.append({"seq_id": self.seq_id(occ[0]), "keys": list(seq.keys), "traces_with_sequence": len(seq.traces),
                        "covered_by": cover, "ready": all(cover.values()),
                        "skill": self._skills_by_key().get(" > ".join(seq.keys), []),
                        "occurrences": [self.seq_id(o) for o in occ][:6]})
            if len(out) >= k:
                break
        return out

    def synthesize_sequence(self, seq_id: str) -> dict[str, Any]:
        from .synthesis import synthesize_composite
        try:
            occ = self.occurrence(seq_id)
        except KeyError as e:
            return {"ok": False, "error": str(e)}
        comps = []
        for u in occ:
            c = self.covering(u.key)
            if c is None:
                return {"ok": False, "seq_id": seq_id, "error": f"no admitted skill covers {u.key}: admit one first"}
            args = self.component_args(c, u)
            if args is None:
                return {"ok": False, "seq_id": seq_id, "error": f"{c.name}: arguments for {u.unit_id} not derivable"}
            comps.append((c, args))
        tr = self.traces.get(occ[0].trace_id)
        others = [o for o in self.occurrences([u.key for u in occ]) if o[0].trace_id != occ[0].trace_id]
        res = synthesize_composite(self.llm, self.log, occ, tr, self.adapter, comps, learner_run=self.learner_run,
                                   seq_id=seq_id, other_occurrences=others, budget=self.budget,
                                   retry_budget=self.retry_budget)
        if res.status != "ok" or res.record is None:
            self.synth_failures.append({"unit": seq_id, "error": res.error, "calls": res.call_ids})
            return {"ok": False, "seq_id": seq_id, "error": res.error, "calls": res.call_ids, "cost": res.cost_usd}
        rec = res.record
        if self.library.versions(rec.name):
            rec.version = self.library.next_version(rec.name)
        prov, ungrounded = ground_args(res.replay_args, tr, skill_doc=rec.doc)
        rec.regression_cases.append(l1_case(rec, tr, self.adapter, res.replay_args,
                                            source=f"llm:{res.call_ids[-1]}",
                                            unit_steps=[u.write_step for u in occ], require_all=True,
                                            arg_provenance=prov))
        if ungrounded:
            rec.meta["case_holds"] = [f"replay args not found in the source trace: {ungrounded}"]
            rec.holds = list(rec.meta["case_holds"])
        rec.meta["replay_args_ungrounded"] = ungrounded
        self.library.propose(rec)
        self.unit_of[rec.name] = seq_id
        return {"ok": True, "seq_id": seq_id, "record_id": rec.record_id, "name": rec.name, "calls": res.call_ids,
                "components": [c.record_id for c, _ in comps], "cost": res.cost_usd,
                "replay_args": res.replay_args, "ungrounded_args": ungrounded}

    @staticmethod
    def _pseudo(occ: list[EffectUnit]) -> dict[str, Any]:
        """A sequence's writes as one request (for bindings and anti-unification)."""
        return {"args": {f"u{i}": u.request for i, u in enumerate(occ)}}

    def _bind_args(self, rec: SkillRecord, l1_args: dict[str, Any], src_req: dict[str, Any],
                   other_req: dict[str, Any]) -> dict[str, Any] | None:
        """Partial bindings (review fix 6, LT1): see ``l2_cases``. None if a parameter cannot be derived."""
        got = self._bind_args_prov(rec, l1_args, src_req, other_req)
        return got[0] if got is not None else None

    def bind_args(self, rec: SkillRecord, l1_args: dict[str, Any], src_req: dict[str, Any],
                  other_req: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]] | None:
        """Public form of ``_bind_args_prov`` (hook for the SkillWeaver port): the arguments of ``rec`` for another
        instance's write ``other_req``, derived LLM-free from the L1 arguments ``l1_args`` and the source write
        ``src_req``, with the provenance of each argument; None if a parameter cannot be derived. Same rules as the
        L2 cases ``l2_cases`` builds (see ``_bind_args_prov``)."""
        return self._bind_args_prov(rec, l1_args, src_req, other_req)

    def _bind_args_prov(self, rec: SkillRecord, l1_args: dict[str, Any], src_req: dict[str, Any],
                        other_req: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]] | None:
        """(arguments, provenance per argument) for another instance's write, or None if a parameter cannot be
        derived LLM-free. The rules (review fix 6 LT1, tightened by review 2 fix 1):

        * the signature is read from the source before the gate when the record has none yet (declared loosening
          against 4bc65de, whose fresh pipeline had an empty signature here, so no default was ever used);
        * a BOUND parameter (its L1 value is a field of the source request) takes the other request's value. Its
          declared default is used ONLY when the field is ABSENT from the other request (no leaf at the binding's
          path); a field that is PRESENT but does not resolve (different prefix, several values, ...) makes the
          instance underivable -- review 2 N1b;
        * an UNBOUND parameter keeps an empty L1 value, or an L1 value equal to its declared default (declared
          loosening: the L2 case runs with the L1 value); anything else is underivable."""
        b = infer_bindings(l1_args, src_req)
        sig = rec.signature or {}
        if not sig:
            try:
                from .signature import signature_from_source
                sig = signature_from_source(rec.code, rec.name, require_annotations=False).to_dict()
            except Exception:  # noqa: BLE001 -- the gate will reject it
                sig = {}
        defaults = {p["name"]: p.get("default") for p in sig.get("params") or [] if p.get("has_default")}
        args: dict[str, Any] = {}
        prov: dict[str, str] = {}
        for k, v in l1_args.items():
            if k in b:
                got = apply_bindings({k: b[k]}, other_req)
                if got is not None:
                    args[k] = got[k]
                    prov[k] = f"bound from the request at {b[k].path}"
                elif k in defaults and not _get_generic(other_req, b[k].path):
                    args[k] = defaults[k]
                    prov[k] = f"declared default: the request has no field at {b[k].path}"
            elif v in ([], {}, None, "") and not isinstance(v, bool):
                args[k] = v
                prov[k] = "empty L1 value, not in the request"
            elif k in defaults and json.dumps(defaults[k], sort_keys=True, default=str) == \
                    json.dumps(v, sort_keys=True, default=str):
                args[k] = v
                prov[k] = "L1 value equal to the declared default, not in the request"
        return (args, prov) if set(args) == set(l1_args) else None

    def _composite_l2(self, rec: SkillRecord, l1: list[RegressionCase], seq_id: str) -> list[RegressionCase]:
        out: list[RegressionCase] = []
        occ = self.occurrence(seq_id)
        src_instances = {c.instance_ref for c in l1}
        for o in self.occurrences([u.key for u in occ]):
            if o[0].instance_ref in src_instances or o[0].trace_id == occ[0].trace_id:
                continue
            got = self._bind_args_prov(rec, l1[0].args, self._pseudo(occ), self._pseudo(o))
            args = got[0] if got is not None else None
            if args is None:
                rec.meta.setdefault("l2_unbound", []).append(f"{self.seq_id(o)}: unbound")
                continue
            tr = self.traces.get(o[0].trace_id)
            gen = generated_ids(trace_steps(tr, self.adapter), only={n for n, s in enumerate(
                [x for x in tr.steps if not x.source.startswith("probe")]) if s.i < o[0].write_step})
            dep = sorted(g for g in gen if g in json.dumps(args, ensure_ascii=False))
            if dep:
                rec.meta.setdefault("l2_unbound", []).append(f"{self.seq_id(o)}: depends on earlier ids {dep[:3]}")
                continue
            ref = reference_writes(tr, self.adapter, [u.write_step for u in o])
            out.append(RegressionCase(f"L2:{self.seq_id(o)}", tr.instance_ref, args, "L2", f"trace:{self.seq_id(o)}",
                                      {k: "bound from the sequence's requests" for k in args}, ref, True, [],
                                      self.adapter.catalogue().fingerprint()))
            # review 2 fix 1: no cap -- every derivable occurrence is an L2 case (any failure blocks)
        return out

    # -------------------------------------------------------------------------------------------- admission
    def l2_cases(self, rec: SkillRecord) -> list[RegressionCase]:
        out: list[RegressionCase] = []
        l1 = [c for c in rec.regression_cases if c.level == "L1"]
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        if rec.meta.get("kind") == "gather":
            return self._gather_l2(rec, l1)
        if unit_id and l1 and str(unit_id).startswith("seq:"):
            return self._composite_l2(rec, l1, unit_id)
        if unit_id and l1:
            u = self.unit(unit_id)
            src_instances = {c.instance_ref for c in l1}
            seen = set()
            for o in self.family(u, rec):
                if o.instance_ref in src_instances or o.instance_ref in seen:
                    continue
                # review fix 6 (LT1) + review 2 fix 1: partial bindings, the signature first (``_bind_args_prov``).
                # A BOUND parameter takes the other request's value, or its declared default only when that
                # request has NO field at the binding's path (the field is compared, so a wrong default fails); a
                # present field that does not resolve makes the instance underivable. An UNBOUND parameter keeps an
                # empty L1 value or an L1 value equal to its declared default; anything else cannot be derived
                # LLM-free and the instance is skipped.
                got = self._bind_args_prov(rec, l1[0].args, u.request, o.request)
                args, how = got if got is not None else ({}, {})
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
                                             prov={k: f"{o.unit_id}: {how[k]}" for k in args}))
                # review 2 fix 1: no cap -- every derivable instance is an L2 case, so the cap (and the unit order)
                # cannot decide which instances count; any failing case blocks L2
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
        if not unit_id or rec.meta.get("kind") == "gather":
            return set(), 1
        if str(unit_id).startswith("seq:"):
            occ = self.occurrences([u.key for u in self.occurrence(unit_id)])
            _, varying = anti_unify([self._pseudo(o) for o in occ])
            return varying, max(1, len({o[0].instance_ref for o in occ}))
        u = self.unit(unit_id)
        same = self.family(u, rec)
        _, varying = anti_unify([x.request for x in same])
        return varying, max(1, len({x.instance_ref for x in same}))

    def admit(self, name: str, version: int | None = None) -> dict[str, Any]:
        rec = self.library.get(name, version)
        if rec is None:
            return {"ok": False, "error": f"no skill {name}"}
        if rec.status != "candidate":
            return {"ok": False, "error": f"{rec.record_id} is {rec.status}, not a candidate"}
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        if unit_id and str(unit_id).startswith("seq:"):
            occ = self.occurrence(unit_id)
            traces = [self.traces.get(occ[0].trace_id)]
            others = [o[0].trace_id for o in self.occurrences([u.key for u in occ])]
        elif rec.meta.get("kind") == "gather":
            # a compiled read-only skill: no unit. Its literals are the constant arguments of its spec, each of which
            # must be exercised on >= 2 distinct instances (admission.unexercised_reads), so the trace-based literal
            # classification of the gate is not what bounds them here
            traces, others = [], []
        else:
            traces = [self.traces.get(self.unit(unit_id).trace_id)] if unit_id else []
            others = [u.trace_id for u in self.family(self.unit(unit_id), rec)] if unit_id else []
        varying, n_inst = self.varying(rec)
        if n_inst > 1:
            traces += [self.traces.get(t) for t in dict.fromkeys(others) if t != traces[0].trace_id]
        res = admit(self.library, rec, self.validator, traces=traces, mode=self.mode, l2_cases=self.l2_cases(rec),
                    varying_values=varying)
        self.last_ladder = res                    # the full LadderResult (case results) of the last admit call
        return {"ok": True, **res.summary()}

    def lift(self, name: str, version: int | None = None) -> dict[str, Any]:
        """Offer an ``admitted_L1`` record the L2 cases that became derivable since it was admitted (new captured
        instances of its unit): ``admission.lift_l2`` with every check of ``admit`` unchanged. LLM-free."""
        from .admission import lift_l2
        rec = self.library.get(name, version)
        if rec is None:
            return {"ok": False, "error": f"no skill {name}"}
        if rec.status != "admitted_L1":
            return {"ok": False, "error": f"{rec.record_id} is {rec.status}, not admitted_L1"}
        unit_id = self.unit_of.get(rec.name) or rec.meta.get("unit")
        if not unit_id and rec.meta.get("kind") != "gather":
            return {"ok": False, "error": f"{rec.record_id} has no source unit"}
        have = {c.case_id for c in rec.regression_cases}
        new = [c for c in self.l2_cases(rec) if c.case_id not in have]
        if not new:
            return {"ok": True, "record_id": rec.record_id, "status": rec.status, "lift": "no new L2 case",
                    "reasons": []}
        if rec.meta.get("kind") == "gather":
            tids = []
        elif str(unit_id).startswith("seq:"):
            occ = self.occurrence(unit_id)
            tids = [occ[0].trace_id] + [o[0].trace_id for o in self.occurrences([u.key for u in occ])]
        else:
            u = self.unit(unit_id)
            tids = [u.trace_id] + [x.trace_id for x in self.family(u, rec)]
        traces = [self.traces.get(t) for t in dict.fromkeys(tids)]
        varying, _ = self.varying(rec)
        res = lift_l2(self.library, rec, self.validator, new, traces=traces, mode=self.mode,
                      varying_values=varying)
        self.last_ladder = res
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
        tid = (self.occurrence(unit_id)[0].trace_id if str(unit_id).startswith("seq:") else
               self.unit(unit_id).trace_id) if unit_id else None
        traces = [self.traces.get(tid)] if tid else []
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
                                       "sequences": self.sequences(int(a.get("k", 20))),
                                       "library_candidates": [r.record_id for r in self.library.candidates()]}))

        def t_synth(session: Any, a: dict[str, Any]) -> ToolResult:
            uid = str(a["unit_id"])
            r = self.synthesize_sequence(uid) if uid.startswith("seq:") else self.synthesize(uid)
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
                     "for synthesis; recurring sequences of writes (composite candidates: ready when every write is "
                     "covered by an admitted skill); and the library's current skill candidates.",
                     {**obj, "properties": {"k": {"type": "integer"}, "key": {"type": "string"}}}, t_candidates,
                     "skills"),
            ToolSpec("skill_synthesize", "Write a skill for one effect unit, or a composite for one recurring "
                     "sequence (unit_id \"seq:...\"; it calls the admitted skills covering its writes) -- one LLM "
                     "call. The result is stored as a candidate (never visible to the executor until admitted).",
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
