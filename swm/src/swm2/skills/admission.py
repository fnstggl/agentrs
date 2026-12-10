"""Stages 5-8: the admission ladder S -> L1 -> L2 (diagnosis §4.2, §4.4).

``Validator`` runs a skill version on regression cases, each on a FRESH instance of the environment, sandboxed and
brokered (sandbox_exec.py), and decides from agent-visible evidence only:

* the broker log (every request, refusal and failed ``check``), and the run's own success claim;
* normalised request equivalence of the writes against the case's reference writes (equivalence.py);
* read-back probes run by the parent through the agent's own actions after the skill finished (envs.ReadbackProbe);
  a write to an endpoint with a read-back must have it hold.

L1 (``level="L1"``): the source instance, arguments taken from the trace (their provenance is checked by
``generalize.ground_args``), reference = the source trace's writes. L2: other dev instances; reference = that
instance's own trace write (arguments via ``generalize`` bindings, no LLM), or -- for an instance without a trace of
the unit -- no reference, arguments from an ``ArgProposer``; then every write must be confirmed by a read-back, else
the case is inconclusive (it never counts as a pass).

AUDIT CHANNEL. After a verdict is final, ``AuditLog`` records the privileged harness diff of the run (world records
before/after, and optionally of a verbatim re-execution of the source trace) next to the verdict. Nothing in this
module reads it back; evidence items carry only the audit record's id. The agreement between the agent-visible
verdict and the harness diff is a reported metric (``AuditLog.agreement``), never a gate.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from swm2.sandbox.skills import SkillLimits

from .capture import Trace
from .envs import release_env
from .equivalence import Step, compare, generated_ids, normalised_writes
from .generalize import ground_args
from .record import (L2_MIN_INSTANCES, EvidenceItem, RegressionCase, SkillRecord)
from .sandbox_exec import EffectBroker, run_sandboxed
from .signature import ArgumentError, Signature, coerce_args
from .static_gate import GateReport, apply_report, static_gate


# ----------------------------------------------------------------------------------------------- audit channel
class AuditLog:
    """Append-only JSONL of privileged harness diffs, one per validated run. Write-only for the pipeline."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, **row: Any) -> str:
        row = {"ts": time.time(), **row}
        aid = "audit-" + hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()[:12]
        with self.path.open("a") as f:
            f.write(json.dumps({"audit_id": aid, **row}, default=str) + "\n")
        return aid

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def agreement(self) -> dict[str, Any]:
        """Reported metric: does the harness diff agree with the agent-visible verdict? (analyst view)"""
        rows = [r for r in self.rows() if r.get("harness_consistent") is not None and r.get("verdict") in ("pass", "fail")]
        agree = sum(1 for r in rows if (r["verdict"] == "pass") == bool(r["harness_consistent"]))
        return {"n": len(rows), "agree": agree,
                "disagreements": [{k: r.get(k) for k in ("record_id", "case_id", "verdict", "harness_consistent")}
                                  for r in rows if (r["verdict"] == "pass") != bool(r["harness_consistent"])]}


def _records_added(diff: dict[str, Any]) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for p, v in (diff or {}).items():
        for h in v.get("added_all", v.get("added_head", [])):
            c[(p, h)] += 1
    return c


# ----------------------------------------------------------------------------------------------- arg proposers
class ArgProposer(Protocol):
    """Proposes arguments for a skill on an instance from what an agent can see there (the task text)."""
    label: str

    def propose(self, rec: SkillRecord, instance_ref: str, instruction: str) -> tuple[dict[str, Any], dict[str, str], str]:
        """-> (args, param -> provenance, source id e.g. 'proposer:<llm call id>')"""
        ...


class FixtureArgProposer:
    """Arguments written by an analyst for tests (LABELLED: never counted as learner output)."""
    label = "fixture:analyst"

    def __init__(self, table: dict[tuple[str, str], dict[str, Any]]):
        self.table = table

    def propose(self, rec: SkillRecord, instance_ref: str, instruction: str):
        args = self.table.get((rec.name, instance_ref))
        if args is None:
            raise KeyError(f"no fixture args for {rec.name} on {instance_ref}")
        return dict(args), {k: "analyst fixture (from the task text)" for k in args}, f"{self.label}:{instance_ref}"


# ----------------------------------------------------------------------------------------------- results
@dataclasses.dataclass
class CaseResult:
    case_id: str
    level: str
    instance_ref: str
    verdict: str                  # pass | fail | inconclusive
    reasons: list[str]
    ok: bool                      # the sandboxed run: claimed ok and no broker violation
    error: str = ""
    actions: list[str] = dataclasses.field(default_factory=list)       # action keys, "!" = failed, "x" = refused
    equivalence: dict[str, Any] | None = None
    readbacks: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    audit_id: str = ""
    wall_s: float = 0.0
    writes_done: list[str] = dataclasses.field(default_factory=list)   # action keys of successful writes
    # review 2 fix 6: call sites [skill, line, col] of the successful writes (reported by the sandboxed child)
    write_sites: list[list] = dataclasses.field(default_factory=list)

    def evidence(self, run_id: str) -> EvidenceItem:
        return EvidenceItem(self.level, self.case_id, self.verdict, list(self.reasons), run_id,
                            detail={"instance": self.instance_ref, "actions": self.actions[:60],
                                    "equivalence": self.equivalence, "readbacks": self.readbacks,
                                    "error": self.error[:300], "wall_s": self.wall_s},
                            audit={"audit_id": self.audit_id} if self.audit_id else {})


def _arg_strings(rec: SkillRecord) -> list[str]:
    """String values (list elements included) of the record's L1 arguments: the source instance's values."""
    out: list[str] = []
    for c in rec.regression_cases:
        if c.level != "L1":
            continue
        for v in (c.args or {}).values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str):
                    out.append(x)
    return out


def trace_steps(trace: Trace, adapter: Any) -> list[Step]:
    return [Step(s.action, dict(s.args), bool(s.ok), s.obs, bool(adapter.is_write(s.action, s.args)),
                 adapter.action_key(s.action, s.args)) for s in trace.steps if not s.source.startswith("probe")]


def reference_writes(trace: Trace, adapter: Any, only_steps: Iterable[int] | None = None) -> list[dict[str, Any]]:
    """Normalised successful writes of a trace (ids generated in the trace tokenised), optionally only the writes
    at the given step indices."""
    keep = set(only_steps) if only_steps is not None else None
    steps = [s for s in trace.steps if not s.source.startswith("probe")]
    es = trace_steps(trace, adapter)
    # only ids generated by the replayed writes are tokenised: an id created by an earlier write of the trace is a
    # literal input of the skill (smoke finding: a ticket id quoted in an email body was a false L2 mismatch)
    gen = generated_ids(es, only=None if keep is None else {j for j, s in enumerate(steps) if s.i in keep},
                        normalize=adapter.normalize_request)
    out = []
    for s, e in zip(steps, es):
        if keep is not None and s.i not in keep:
            continue
        if e.write and e.ok:
            out += normalised_writes([e], adapter, gen=gen)
    return out


def l1_case(rec: SkillRecord, trace: Trace, adapter: Any, args: dict[str, Any], *, source: str,
            unit_steps: Iterable[int] | None = None, require_all: bool = True,
            arg_provenance: dict[str, str] | None = None, case_id: str = "") -> RegressionCase:
    ref = reference_writes(trace, adapter, unit_steps)
    return RegressionCase(case_id or f"L1:{trace.trace_id}" + (f"#{','.join(map(str, unit_steps))}" if unit_steps else ""),
                          trace.instance_ref, dict(args), "L1", source, dict(arg_provenance or {}), ref, require_all,
                          [], adapter.catalogue().fingerprint())


# ----------------------------------------------------------------------------------------------- validator
class Validator:
    def __init__(self, adapter: Any, *, run_id: str, audit: AuditLog | None = None, limits: SkillLimits | None = None,
                 max_actions: int = 40, seed: int = 1, audit_reference: bool = False):
        self.adapter = adapter
        self.run_id = run_id
        self.audit = audit
        self.limits = limits or SkillLimits(wall_s=30, cpu_s=10)
        self.max_actions = max_actions
        self.seed = seed
        self.audit_reference = audit_reference

    # ------------------------------------------------------------------------------------------ S
    def gate(self, rec: SkillRecord, *, traces: Iterable[Trace] = (), mode: str = "swm2", namespace: str = "swm2",
             callable_skills: dict[str, SkillRecord] | None = None, varying_values: Iterable[str] = (),
             n_instances: int | None = None) -> GateReport:
        from .discovery import classify_literals
        traces = list(traces)
        lits = classify_literals(rec.code, traces, name=rec.name) if traces else []
        if len({t.instance_ref for t in traces}) > 1:
            # per-instance classes: observation-copied text present in only some instances is instance data
            per_full = [{x["value"]: x for x in classify_literals(rec.code, [t], name=rec.name)} for t in traces]
            per = [{v: x["cls"] for v, x in p.items()} for p in per_full]
            for x in lits:
                cls = [p.get(x["value"], "unseen") for p in per]
                if x["cls"] == "observation" or "observation" in cls:
                    x["cls"] = "observation" if "unseen" in cls else "observation-constant"
                # review 2 fix 7: an identifier from SOME instances' instructions but not all is instance data
                has_id = [bool((p.get(x["value"]) or {}).get("instr_ids")) for p in per_full]
                if any(has_id) and not all(has_id):
                    x["instr_instance"] = True
        docs = rec.meta.get("v1_params") or {}
        rep = static_gate(rec.code, rec.name, self.adapter, namespace=namespace, mode=mode, param_docs=docs,
                          callable_skills=callable_skills, literals=lits,
                          n_instances=n_instances if n_instances is not None else max(1, len({t.instance_ref for t in traces})),
                          varying_values=varying_values, arg_values=_arg_strings(rec))
        apply_report(rec, rep)
        rec.meta = {**rec.meta, "gate_mode": mode, "gate_namespace": namespace}
        rec.evidence.append(EvidenceItem("S", "", "pass" if rep.passed else "fail",
                                         rep.rejections + [f"hold: {h}" for h in rep.holds], self.run_id,
                                         detail={"flags": rep.flags, "post_kind": rep.post_kind}))
        return rep

    # ------------------------------------------------------------------------------------------ one case
    def run_case(self, rec: SkillRecord, case: RegressionCase, sources: dict[str, str], *, namespace: str = "swm2",
                 reference_trace: Trace | None = None, execute_wrapper: Callable | None = None) -> CaseResult:
        ad = self.adapter
        t0 = time.time()
        reasons: list[str] = []
        sig = Signature.from_dict(rec.signature) if rec.signature else None
        try:
            args = coerce_args(sig, case.args) if sig else dict(case.args)
        except ArgumentError as e:
            return CaseResult(case.case_id, case.level, case.instance_ref, "fail", [f"arguments: {e}"], False, str(e))
        random.seed(self.seed)
        env, _task = ad.make(case.instance_ref)           # a fresh copy of the instance
        execute = env.execute if execute_wrapper is None else execute_wrapper(env.execute)
        broker = EffectBroker(execute, [e.key for e in rec.effects], key_fn=ad.action_key, is_write=ad.is_write,
                              max_actions=self.max_actions)
        run = run_sandboxed(sources, rec.name, args, broker, namespace=namespace, limits=self.limits)
        executed = [a for a in broker.log if a["verdict"] == "executed"]
        steps = [Step(a["action"], a["args"], a["ok"], a.get("obs", ""), a["write"], a["key"]) for a in executed]
        keys = [a.get("key", a["action"]) + ("" if a["ok"] else "!") if a["verdict"] == "executed" else
                a.get("key", a["action"]) + " x" for a in broker.log]
        if not run.ok:
            reasons.append(f"run failed: {run.error_type or 'violation'} {run.error[:200]}".strip())
            reasons += run.violations[:5]
        # request equivalence (agent-visible requests)
        eq = None
        writes = normalised_writes(steps, ad)
        has_ref = bool(case.expected_requests) or case.level == "L1"
        if has_ref:
            e = compare(writes, case.expected_requests, require_all=case.require_all,
                        declares_writes=bool(rec.writes()))
            eq = e.to_dict()
            reasons += e.reasons
        # read-back probes, run by the parent through the agent's own actions
        readbacks: list[dict[str, Any]] = []
        unconfirmed = confirmed = 0
        for st in steps:
            if not (st.write and st.ok):
                continue
            probes = ad.readback_probes(st.action, st.args, st.obs)
            if not probes:
                unconfirmed += 1
            held = True
            for p in probes:
                r = p.run(env.execute)
                readbacks.append(r)
                if not r["holds"]:
                    held = False
                    reasons.append(f"read-back failed: {p.description} ({r['read'][:120]})")
            confirmed += int(bool(probes) and held)
        if run.ok and not reasons and not has_ref and (unconfirmed or not confirmed):
            # review fix 1: without a reference request, only writes confirmed by a read-back are evidence; a run
            # that makes no confirmed write (in particular, no write at all) is never a pass
            verdict = "inconclusive"
            reasons.append(f"{unconfirmed} write(s) without reference request or read-back (request-equivalence "
                           "only, and no reference on this instance)" if unconfirmed else
                           "no reference request on this instance and no write confirmed by a read-back")
        else:
            verdict = "pass" if not reasons else "fail"
        res = CaseResult(case.case_id, case.level, case.instance_ref, verdict, reasons, run.ok, run.error, keys, eq,
                         readbacks, wall_s=round(time.time() - t0, 3),
                         writes_done=sorted({st.key for st in steps if st.write and st.ok}),
                         write_sites=sorted({tuple(a["site"]) for a in executed
                                             if a.get("write") and a.get("ok") and a.get("site")},
                                            key=lambda t: (str(t[0]), int(t[1] or 0), int(t[2] or 0))))
        res.write_sites = [list(t) for t in res.write_sites]
        # ---- AUDIT CHANNEL: computed only now, after the verdict is final; never read back by the pipeline
        try:
            if self.audit is not None:
                res.audit_id = self._audit(rec, case, env, res, reference_trace)
        finally:
            release_env(ad, env)                          # coordinator item 2: free the fresh instance
        return res

    def _audit(self, rec: SkillRecord, case: RegressionCase, env: Any, res: CaseResult,
               reference_trace: Trace | None) -> str:
        ad = self.adapter
        random.seed(self.seed)
        pristine, _ = ad.make(case.instance_ref)
        try:
            before = ad.audit_snapshot(pristine)
        finally:
            release_env(ad, pristine)
        d_skill = ad.audit_diff(before, ad.audit_snapshot(env))
        row: dict[str, Any] = {"record_id": rec.record_id, "case_id": case.case_id, "level": case.level,
                               "instance": case.instance_ref, "verdict": res.verdict, "skill_diff": d_skill,
                               "harness_consistent": None, "run_id": self.run_id}
        if self.audit_reference and reference_trace is not None:
            ref_env = reexecute(reference_trace, ad, self.seed)
            try:
                d_ref = ad.audit_diff(before, ad.audit_snapshot(ref_env))
            finally:
                release_env(ad, ref_env)
            row["reference_diff"] = d_ref
            row["harness_consistent"] = _subset_added(d_skill, d_ref)
        return self.audit.record(**row)


def _subset_added(d_skill: dict[str, Any], d_ref: dict[str, Any]) -> bool:
    """Harness view: every record the skill added was also added by the reference execution."""
    for p, v in d_skill.items():
        ref_added = collections.Counter(d_ref.get(p, {}).get("added_all", []))
        if collections.Counter(v.get("added_all", [])) - ref_added:
            return False
    return True


def reexecute(trace: Trace, adapter: Any, seed: int = 1) -> Any:
    """ANALYST ONLY (audit channel): re-run a trace's successful actions verbatim on a fresh instance, mapping ids
    generated by writes in the trace to the ids generated now."""
    random.seed(seed)
    env, _ = adapter.make(trace.instance_ref)
    idmap: dict[str, str] = {}
    for s in trace.steps:
        if not s.ok or s.source.startswith("probe"):
            continue
        a = json.dumps(s.args)
        for old in sorted(idmap, key=len, reverse=True):
            a = a.replace(old, idmap[old])
        args = json.loads(a)
        ok, obs = env.execute(s.action, args)
        if adapter.is_write(s.action, args):
            old_ids = generated_ids([Step(s.action, s.args, True, s.obs, True, "")])
            new_ids = generated_ids([Step(s.action, args, bool(ok), str(obs), True, "")])
            for o, n in zip(old_ids, new_ids):
                if o != n:
                    idmap[o] = n
    return env


# ----------------------------------------------------------------------------------------------- the ladder
@dataclasses.dataclass
class LadderResult:
    record_id: str
    status: str
    gate: dict[str, Any]
    l1: list[CaseResult]
    l2: list[CaseResult]
    reasons: list[str]

    def summary(self) -> dict[str, Any]:
        return {"record_id": self.record_id, "status": self.status, "gate_passed": self.gate.get("passed"),
                "rejections": self.gate.get("rejections"), "holds": self.gate.get("holds"),
                "flags": self.gate.get("flags"),
                "l1": [(c.case_id, c.verdict, c.reasons[:3]) for c in self.l1],
                "l2": [(c.instance_ref, c.verdict, c.reasons[:3]) for c in self.l2], "reasons": self.reasons}


def admit(library: Any, rec: SkillRecord, validator: Validator, *, traces: Iterable[Trace] = (),
          mode: str = "swm2", namespace: str = "swm2", l2_cases: Iterable[RegressionCase] = (),
          varying_values: Iterable[str] = (), reference_traces: dict[str, Trace] | None = None) -> LadderResult:
    """Run S -> L1 -> L2 on a stored candidate and move it up the ladder as far as its evidence allows. The record
    must already be in the library (``propose``). Returns what happened; the library holds the result."""
    traces = list(traces)
    refs = dict(reference_traces or {})
    for t in traces:
        refs.setdefault(t.instance_ref, t)
    callable_skills = {r.name: r for r in library.admitted() if r.name != rec.name}
    rep = validator.gate(rec, traces=traces, mode=mode, namespace=namespace, callable_skills=callable_skills,
                         varying_values=varying_values)
    reasons: list[str] = []
    l1: list[CaseResult] = []
    l2: list[CaseResult] = []
    if not rep.passed:
        reasons.append("static gate: " + "; ".join(rep.rejections))
        library.save(rec, f"skill {rec.record_id}: static gate rejected")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)
    try:
        sources = library.sources_for(rec) if rec.uses else {rec.name: rec.code}
    except Exception as e:  # noqa: BLE001 -- a composite whose component is not admitted
        reasons.append(str(e))
        library.save(rec, f"skill {rec.record_id}: components not admitted")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)
    # composition: the components' own regression cases are re-run (stage 11)
    if rec.uses:
        from .compose import revalidate_components
        comp_fail = revalidate_components(library, rec, validator, namespace=namespace, reference_traces=refs)
        reasons += comp_fail
        # recorded on the composite so the re-validation is inspectable (criterion D); no effect on the verdict
        rec.evidence.append(EvidenceItem("L1", "revalidate_components:" + ",".join(rec.uses),
                                         "fail" if comp_fail else "pass", comp_fail[:3], validator.run_id))
    l1_cases = [c for c in rec.regression_cases if c.level == "L1"]
    if not l1_cases:
        reasons.append("no L1 case (source replay arguments missing)")
    for case in l1_cases:
        r = validator.run_case(rec, case, sources, namespace=namespace, reference_trace=refs.get(case.instance_ref))
        l1.append(r)
        rec.evidence.append(r.evidence(validator.run_id))
    l1_ok = bool(l1) and all(r.verdict == "pass" for r in l1) and not reasons
    if not l1_ok:
        reasons += [f"L1 {r.case_id}: {'; '.join(r.reasons[:3])}" for r in l1 if r.verdict != "pass"]
        library.save(rec, f"skill {rec.record_id}: L1 not passed")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)
    unexercised = unexercised_writes(rec, l1, validator.adapter)
    if unexercised:
        # review fix 5, made per call site by review 2 fix 6: a write call site that no passing L1 case executed is
        # an effect no evidence covers (an unexercised DELETE in a branch, G3c; a second send in a branch, N9)
        reasons.append("L1: write call site(s) not exercised by a passing L1 case: " + ", ".join(unexercised))
        rec.evidence.append(EvidenceItem("L1", "", "fail", reasons[-1:], validator.run_id))
        library.save(rec, f"skill {rec.record_id}: unexercised declared writes")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)
    if rec.holds:
        reasons.append("held at candidate: " + "; ".join(rec.holds))
        library.save(rec, f"skill {rec.record_id}: L1 passed but held")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)
    library.set_status(rec, "admitted_L1", f"S and L1 passed on {len(l1)} case(s)")
    # ---- L2
    source_instances = {c.instance_ref for c in l1_cases}
    for case in l2_cases:
        if case.instance_ref in source_instances:
            continue
        if case.case_id not in {c.case_id for c in rec.regression_cases}:
            rec.regression_cases.append(case)
        r = validator.run_case(rec, case, sources, namespace=namespace, reference_trace=refs.get(case.instance_ref))
        l2.append(r)
        rec.evidence.append(r.evidence(validator.run_id))
    passed = rec.l2_instances_passed() - source_instances
    failed = sorted({r.instance_ref for r in l2 if r.verdict == "fail"})
    if failed:
        # a known failing regression case blocks promotion (maintain.rerun would mark the skill suspect anyway)
        reasons.append(f"L2 blocked: failed on {failed}; passed on {sorted(passed)}: "
                       + "; ".join(f"{r.instance_ref} {r.reasons[:1]}" for r in l2 if r.verdict == "fail"))
        library.save(rec, f"skill {rec.record_id}: L2 failure recorded")
    elif len(passed) >= L2_MIN_INSTANCES:
        library.set_status(rec, "admitted_L2", f"L2 passed on {len(passed)} other instance(s): {sorted(passed)}")
    else:
        if l2:
            reasons.append(f"L2: {len(passed)} other instance(s) passed (need {L2_MIN_INSTANCES}): "
                           + "; ".join(f"{r.instance_ref} {r.verdict} {r.reasons[:1]}" for r in l2 if r.verdict != "pass"))
        library.save(rec, f"skill {rec.record_id}: L2 evidence recorded")
    return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)


def unexercised_writes(rec: SkillRecord, cases: Iterable[CaseResult], adapter: Any = None) -> list[str]:
    """Write call sites of ``rec``'s own code that no passing case executed successfully (review 2, fix 6: the
    exemption is per call site, not per catalogue id). A composed skill's effects (``via``) are exempt: they were
    admitted with their own evidence. Every other write call site, including one whose catalogue id is the unit's
    own write, must have been executed by a passing case, otherwise the record is refused: an unexercised branch
    that writes is an effect no evidence covers (G3c, N9).

    Without an adapter (old callers), falls back to per effect key: a declared write matched by no write executed
    in a passing case."""
    from .dialect import capability_matches, extract_effects
    passing = [c for c in cases if c.verdict == "pass"]
    own_writes = {e.key for e in rec.effects if e.write and not e.via}
    if not own_writes:
        return []
    if adapter is None:
        done = [k for c in passing for k in c.writes_done]
        return [k for k in sorted(own_writes) if not any(capability_matches(k, d) for d in done)]
    try:
        ext = extract_effects(rec.code, rec.name, fetch_tool=getattr(adapter, "fetch_tool", None) or "\0",
                              skill_names=set(rec.uses or []))
    except Exception as exc:  # noqa: BLE001 -- the gate parsed it before; anything else is a refusal
        return [f"(call sites not extractable: {type(exc).__name__})"]
    done = {(str(s[0]), int(s[1]), int(s[2])) for c in passing for s in c.write_sites}
    out = []
    for x in ext.effects:
        if x.key not in own_writes:
            continue
        if (rec.name, x.lineno, x.col) in done:
            continue
        out.append(f"{x.key} (line {x.lineno})")
    return out


def l2_case_from_proposer(rec: SkillRecord, proposer: ArgProposer, adapter: Any, instance_ref: str) -> RegressionCase:
    args, prov, src = proposer.propose(rec, instance_ref, adapter.instruction(instance_ref))
    return RegressionCase(f"L2:{instance_ref}:{src}", instance_ref, args, "L2", src, prov, [], False, [],
                          adapter.catalogue().fingerprint())


def l2_case_from_unit(rec: SkillRecord, unit_trace: Trace, unit_step: int, args: dict[str, Any], adapter: Any,
                      *, prov: dict[str, str] | None = None) -> RegressionCase:
    ref = reference_writes(unit_trace, adapter, [unit_step])
    return RegressionCase(f"L2:{unit_trace.trace_id}#{unit_step}", unit_trace.instance_ref, args, "L2",
                          f"trace:{unit_trace.trace_id}#{unit_step}", dict(prov or {}), ref, True, [],
                          adapter.catalogue().fingerprint())


__all__ = ["AuditLog", "ArgProposer", "FixtureArgProposer", "CaseResult", "Validator", "LadderResult", "admit",
           "unexercised_writes",
           "l1_case", "reference_writes", "trace_steps", "reexecute", "l2_case_from_proposer", "l2_case_from_unit",
           "ground_args"]
