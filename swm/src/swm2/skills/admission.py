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
import copy
import dataclasses
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from swm2.sandbox.skills import SkillLimits

from .capture import Trace
from .dialect import DialectError
from .envs import release_env
from .equivalence import Step, compare, generated_ids, normalised_writes
from .generalize import ground_args
from .record import (L2_MIN_INSTANCES, EvidenceItem, RegressionCase, SkillRecord, StatusError, read_only)
from .sandbox_exec import UNAVAILABLE, EffectBroker, backend_family, run_sandboxed, select_backend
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
    # review 3 (R2.8b): what the BROKER logged for this case and the coerced arguments it ran with (kept in memory
    # for the effect contract, coverage, parameter and read-back rules; not part of the stored evidence)
    args: dict[str, Any] = dataclasses.field(default_factory=dict)
    log: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # which executor ran the case (sandbox_exec.BACKENDS) and the run's error class ("SandboxUnavailable", ...):
    # both are stored in the evidence, so the evidence says which backend validated the skill
    backend: str = ""
    error_type: str = ""

    def evidence(self, run_id: str) -> EvidenceItem:
        return EvidenceItem(self.level, self.case_id, self.verdict, list(self.reasons), run_id,
                            detail={"instance": self.instance_ref, "actions": self.actions[:60],
                                    "equivalence": self.equivalence, "readbacks": self.readbacks,
                                    "error": self.error[:300], "wall_s": self.wall_s,
                                    "backend": self.backend, "error_type": self.error_type},
                            audit={"audit_id": self.audit_id} if self.audit_id else {})


def attest(library: Any, rec: SkillRecord, item: EvidenceItem, *, log: Any = None, backend: str = "",
           detail: dict[str, Any] | None = None, log_digest: str = "") -> EvidenceItem:
    """Audit round 2 (SK-01): tie an evidence item to the run that produced it, in the library's append-only run
    log (``SkillLibrary.attest``: run id, backend, case id, broker-log digest). An item that is not attested counts
    for nothing in ``SkillLibrary.status_errors``. A library without a run log (a test double) leaves it as is."""
    f = getattr(library, "attest", None)
    if callable(f):
        f(rec, item, log=log, log_digest=log_digest, backend=backend, detail=detail)
    return item


def case_evidence(library: Any, rec: SkillRecord, r: "CaseResult", run_id: str) -> EvidenceItem:
    """The evidence item of one validated case, attested with the broker log of that very run."""
    return attest(library, rec, r.evidence(run_id), log=r.log, backend=r.backend,
                  detail={"instance": r.instance_ref, "ok": bool(r.ok), "writes": r.writes_done[:20]})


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
                 max_actions: int = 40, seed: int = 1, audit_reference: bool = False,
                 backend: str | None = None):
        # ``backend``: the skill executor of every run of this validator (sandbox_exec.BACKENDS); None = the
        # process-wide selection (sandbox_exec.select_backend) at the time of each run
        self.backend = backend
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
        vocab = self.adapter.catalogue().vocabulary() if hasattr(self.adapter.catalogue(), "vocabulary") else ()
        try:
            lits = classify_literals(rec.code, traces, name=rec.name, vocab=vocab) if traces else []
        except DialectError:
            # round 3 fix: unparsable code, or a function name that is not the record's, is the static gate's
            # "dialect" rejection below, not an exception out of the ladder
            lits, traces = [], []
        if len({t.instance_ref for t in traces}) > 1:
            # per-instance classes: observation-copied text present in only some instances is instance data
            per_full = [{x["value"]: x for x in classify_literals(rec.code, [t], name=rec.name, vocab=vocab)}
                        for t in traces]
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
                          varying_values=varying_values, arg_values=_arg_strings(rec), backend=self.backend)
        apply_report(rec, rep)
        rec.meta = {**rec.meta, "gate_mode": mode, "gate_namespace": namespace}
        rec.evidence.append(EvidenceItem("S", "", "pass" if rep.passed else "fail",
                                         rep.rejections + [f"hold: {h}" for h in rep.holds], self.run_id,
                                         detail={"flags": rep.flags, "post_kind": rep.post_kind,
                                                 "backend": select_backend(self.backend)}))
        return rep

    # ------------------------------------------------------------------------------------------ one case
    def run_raw(self, rec: SkillRecord, instance_ref: str, args: dict[str, Any], sources: dict[str, str], *,
                namespace: str = "swm2", obs_filter: Callable | None = None) -> tuple[Any, list[dict[str, Any]]]:
        """One sandboxed, brokered run on a fresh instance, nothing judged: (SkillRun, broker log). Used by the
        perturbation and counterfactual runs (review 3, R2.8b iii / iv); the instance is released."""
        ad = self.adapter
        random.seed(self.seed)
        env, _task = ad.make(instance_ref)
        try:
            broker = EffectBroker(env.execute, [e.key for e in rec.effects], key_fn=ad.action_key,
                                  is_write=ad.is_write, max_actions=self.max_actions, obs_filter=obs_filter,
                                  read_only=read_only(rec))
            run = run_sandboxed(sources, rec.name, args, broker, namespace=namespace, limits=self.limits,
                                backend=self.backend)
            return run, list(broker.log)
        finally:
            release_env(ad, env)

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
                              max_actions=self.max_actions, read_only=read_only(rec))
        run = run_sandboxed(sources, rec.name, args, broker, namespace=namespace, limits=self.limits,
                            backend=self.backend)
        executed = [a for a in broker.log if a["verdict"] == "executed"]
        steps = [Step(a["action"], a["args"], a["ok"], a.get("obs", ""), a["write"], a["key"]) for a in executed]
        keys = [a.get("key", a["action"]) + ("" if a["ok"] else "!") if a["verdict"] == "executed" else
                a.get("key", a["action"]) + " x" for a in broker.log]
        if not run.ok:
            reasons.append(f"run failed: {run.error_type or 'violation'} {run.error[:200]}".strip())
            reasons += run.violations[:5]
        if broker.write_attempts:
            reasons.append(f"read-only skill attempted a write ({broker.write_attempts[0]}): refused by the broker")
        # SWM3 thick skills: the REPLAY path of a read-only skill (decision 2) -- its requests against the lookups
        # the agent made on this real instance, its returned fields against what those observations contained
        replay = None
        if case.expected_reads:
            replay = replay_reads(broker.log, run.result if run.ok else None, case.expected_reads)
            reasons += replay["fail"]
        # request equivalence (agent-visible requests)
        eq = None
        writes = normalised_writes(steps, ad)
        has_ref = bool(case.expected_requests) or case.level == "L1" or bool(case.expected_reads)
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
        elif replay is not None and not reasons and (not run.ok or replay["inconclusive"]):
            verdict = "inconclusive"                      # nothing wrong, but not the lookups the agent made here
            reasons += replay["inconclusive"]
        else:
            verdict = "pass" if not reasons else "fail"
        if replay is not None:
            eq = {**(eq or {}), "replay": {k: replay[k] for k in ("matched", "unmatched", "missed")}}
        res = CaseResult(case.case_id, case.level, case.instance_ref, verdict, reasons, run.ok, run.error, keys, eq,
                         readbacks, wall_s=round(time.time() - t0, 3),
                         writes_done=sorted({st.key for st in steps if st.write and st.ok}),
                         args=dict(args), log=list(broker.log), backend=run.backend, error_type=run.error_type)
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


def replay_reads(log: list[dict[str, Any]], result: Any, expected: list[dict[str, Any]]) -> dict[str, Any]:
    """Decision 2: judge a run of a READ-ONLY skill on a real instance against the agent's own lookups there.

    ``expected``: every successful read of the agent in that instance's trace ({"op", "args", "sha", "core"}).
    -> {"fail": [...], "inconclusive": [...], "matched", "unmatched", "missed"}.

    FAIL (any): an executed or attempted write; a read that did not succeed; a request with an operation the agent
    used here as a root / flow lookup (``core``) but with other arguments (a wrong value flow); a request the agent
    also made whose observation differs from the trace's (digest); a returned field that is not, by digest, one of
    the observations the run read -- or an observation the run read that is not returned.
    INCONCLUSIVE (no failure, but not a pass): a request the agent did not make on this instance, or a root / flow
    lookup of the agent that the skill did not make. Order is not compared (the reads are independent requests).
    A PASS therefore means: the skill's requests are lookups the agent made on this instance (same operations, same
    arguments from the same sources), they cover the agent's root / flow lookups, and what it returns equals what
    those observations contained."""
    from .compile import obs_digest, request_id
    out: dict[str, Any] = {"fail": [], "inconclusive": [], "matched": 0, "unmatched": [], "missed": []}
    want = {request_id(e["op"], e.get("args") or {}): e for e in expected}
    core_ops = {e["op"] for e in expected if e.get("core")}
    got: dict[str, str] = {}
    for e in log:
        key = str(e.get("key") or e.get("action"))
        if e.get("write") or e.get("verdict") == "dry_run_stop":
            out["fail"].append(f"replay: the skill attempted a write ({key})")
            continue
        if e.get("verdict") != "executed":
            out["fail"].append(f"replay: request {key} was refused ({str(e.get('reason'))[:80]})")
            continue
        if not e.get("ok"):
            out["fail"].append(f"replay: read {key} failed ({str(e.get('obs'))[:80]})")
            continue
        rid = request_id(str(e.get("action")), e.get("args") or {})
        sha = obs_digest(e.get("obs", ""))
        got[rid] = sha
        ref = want.get(rid)
        if ref is None:
            if str(e.get("action")) in core_ops:
                out["fail"].append(f"replay: {key} was asked with arguments the agent never used on this instance "
                                   "(the value does not come from where the agent took it)")
            else:
                out["unmatched"].append(rid[:120])
        elif ref.get("sha") != sha:
            out["fail"].append(f"replay: the observation of {key} differs from the one in the instance's trace")
        else:
            out["matched"] += 1
    out["missed"] = [rid[:120] for rid, e in want.items() if e.get("core") and rid not in got]
    if result is not None:
        vals = list(result.values()) if isinstance(result, dict) else [result]
        ret = sorted(obs_digest(v) for v in vals)
        if ret != sorted(got.values()):
            out["fail"].append("replay: the returned fields are not exactly the observations the run read "
                               f"({len(ret)} returned, {len(got)} read)")
    if not got and not out["fail"]:
        out["fail"].append("replay: the skill made no read")
    if out["unmatched"]:
        out["inconclusive"].append(f"replay: {len(out['unmatched'])} request(s) the agent did not make on this "
                                   f"instance: {out['unmatched'][:2]}")
    if out["missed"]:
        out["inconclusive"].append(f"replay: {len(out['missed'])} lookup(s) of the agent not made by the skill: "
                                   f"{out['missed'][:2]}")
    return out


def unexercised_reads(rec: SkillRecord, cases: Iterable[CaseResult], adapter: Any = None,
                      min_instances: int = L2_MIN_INSTANCES) -> list[str]:
    """Read-only skills: every read call site must have run in passing cases of >= ``min_instances`` DISTINCT real
    instances (a branch or a documentation read that only one instance ever took is not validated). Counted from
    the broker logs: per operation, the number of call sites in the source must not exceed the number of requests
    exercised that often -- an identical request (constant arguments) seen in that many instances counts one site
    each; all other requests of the operation together count one."""
    from collections import Counter, defaultdict

    from .compile import request_id
    from .dialect import extract_effects
    passing = [c for c in cases if c.verdict == "pass"]
    try:
        ext = extract_effects(rec.code, rec.name, fetch_tool=getattr(adapter, "fetch_tool", None) or "\0",
                              skill_names=set(rec.uses or []))
    except Exception as exc:  # noqa: BLE001
        return [f"(read call sites not extractable: {type(exc).__name__})"]
    sites = Counter(x.key for x in ext.effects)
    per_req: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for c in passing:
        for e in c.log:
            if e.get("verdict") == "executed" and e.get("ok") and not e.get("write"):
                per_req[str(e.get("key"))][request_id(str(e.get("action")), e.get("args") or {})].add(c.instance_ref)
    out = []
    for k, n in sorted(sites.items()):
        reqs = per_req.get(k, {})
        const_sites = sum(1 for refs in reqs.values() if len(refs) >= min_instances)
        other: set[str] = set()
        for refs in reqs.values():
            if len(refs) < min_instances:
                other |= refs
        seen = const_sites + (1 if len(other) >= min_instances else 0)
        if seen < n:
            out.append(f"{k}: {n} read call site(s) but only {seen} exercised on >= {min_instances} distinct "
                       "instances (broker-counted)")
    return out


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
    lift: str = ""          # lift_l2 only: "re-validated", "blocked: ..." or "no new L2 case"

    def summary(self) -> dict[str, Any]:
        out = {"record_id": self.record_id, "status": self.status, "gate_passed": self.gate.get("passed"),
               "rejections": self.gate.get("rejections"), "holds": self.gate.get("holds"),
               "flags": self.gate.get("flags"),
               "l1": [(c.case_id, c.verdict, c.reasons[:3]) for c in self.l1],
               "l2": [(c.instance_ref, c.verdict, c.reasons[:3]) for c in self.l2], "reasons": self.reasons}
        if self.lift:
            out["lift"] = self.lift
        return out


def admit(library: Any, rec: SkillRecord, validator: Validator, *, traces: Iterable[Trace] = (),
          mode: str = "swm2", namespace: str = "swm2", l2_cases: Iterable[RegressionCase] = (),
          varying_values: Iterable[str] = (), reference_traces: dict[str, Trace] | None = None) -> LadderResult:
    """Run S -> L1 -> L2 on a stored candidate and move it up the ladder as far as its evidence allows. The record
    must already be in the library (``propose``). Returns what happened; the library holds the result."""
    return _ladder(library, rec, validator, traces=traces, mode=mode, namespace=namespace, l2_cases=l2_cases,
                   varying_values=varying_values, reference_traces=reference_traces, lift=False)


def lift_l2(library: Any, rec: SkillRecord, validator: Validator, new_cases: Iterable[RegressionCase], *,
            traces: Iterable[Trace] = (), mode: str = "swm2", namespace: str = "swm2",
            varying_values: Iterable[str] = (), reference_traces: dict[str, Trace] | None = None) -> LadderResult:
    """Re-run admission on an ``admitted_L1`` record when new L2 cases arrive (hook for the SkillWeaver port).

    The ladder is ``admit``'s own code path (``_ladder``) with every check unchanged: the static gate, the
    components, every L1 case, the unexercised-write check, the contract / parameter / read-back rules at L1, then
    ALL the record's L2 cases (the stored ones and the new ones, so the L2 contract is built over every passing
    case) with the L2 rules and ``L2_MIN_INSTANCES``. Only the bookkeeping of an already admitted record differs:

    * the ``admitted_L1 -> admitted_L1`` step (illegal in the library) is not taken;
    * if S, the components, L1, the unexercised-write check or the L1 rules fail (or a hold appears), nothing is
      stored: the library keeps the admitted record as it was and the result says ``lift="blocked: ..."`` (the
      caller decides whether to replay it towards ``suspect``, ``maintain.rerun``);
    * otherwise the L2 outcome is stored exactly as ``admit`` stores it (``set_status(admitted_L2)`` with its
      provenance and hold checks, or a ``save`` of the recorded L2 evidence), and ``lift="re-validated"``.

    The ladder runs on a copy; ``rec`` is updated to the stored record only when something was stored. Without a new
    case (a case id the record does not hold, on an instance other than its L1 source) nothing runs."""
    stored = library.get(rec.name, rec.version)
    if stored is None or stored.record_id != rec.record_id:
        raise StatusError(f"{rec.record_id} is not in the library")
    if stored.status != "admitted_L1" or rec.status != "admitted_L1":
        raise StatusError(f"{rec.record_id}: lift_l2 needs an admitted_L1 record (stored: {stored.status}, "
                          f"given: {rec.status}); a candidate goes through admit")
    have = {c.case_id for c in rec.regression_cases}
    source = {c.instance_ref for c in rec.regression_cases if c.level == "L1"}
    new = [c for c in new_cases if c.case_id not in have and c.instance_ref not in source]
    new = list({c.case_id: c for c in new}.values())
    if not new:
        return LadderResult(rec.record_id, rec.status, dict(rec.gate), [], [], ["lift: no new L2 case"],
                            lift="no new L2 case")
    work = copy.deepcopy(rec)
    cases = [c for c in work.regression_cases if c.level == "L2"] + new
    res = _ladder(library, work, validator, traces=traces, mode=mode, namespace=namespace, l2_cases=cases,
                  varying_values=varying_values, reference_traces=reference_traces, lift=True)
    if not res.lift.startswith("blocked"):
        for f in dataclasses.fields(rec):
            setattr(rec, f.name, getattr(work, f.name))
    return res


def _ladder(library: Any, rec: SkillRecord, validator: Validator, *, traces: Iterable[Trace],
            mode: str, namespace: str, l2_cases: Iterable[RegressionCase], varying_values: Iterable[str],
            reference_traces: dict[str, Trace] | None, lift: bool) -> LadderResult:
    """``admit`` (``lift=False``) and ``lift_l2`` (``lift=True``, on a copy of an admitted_L1 record)."""
    traces = list(traces)
    refs = dict(reference_traces or {})
    for t in traces:
        refs.setdefault(t.instance_ref, t)
    callable_skills = {r.name: r for r in library.admitted() if r.name != rec.name}
    rep = validator.gate(rec, traces=traces, mode=mode, namespace=namespace, callable_skills=callable_skills,
                         varying_values=varying_values)
    attest(library, rec, rec.evidence[-1], log=rep.to_dict(), backend=select_backend(validator.backend))
    reasons: list[str] = []
    l1: list[CaseResult] = []
    l2: list[CaseResult] = []

    def stop(what: str) -> LadderResult:
        # admit stores the failure on the candidate; a lift stores nothing (the admitted record stays as it was)
        _note_backend(rec, l1 + l2, validator)
        if lift:
            return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons,
                                lift=("blocked: " + "; ".join(reasons))[:400])
        library.save(rec, f"skill {rec.record_id}: {what}")
        return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons)

    if not rep.passed:
        reasons.append("static gate: " + "; ".join(rep.rejections))
        return stop("static gate rejected")
    try:
        sources = library.sources_for(rec) if rec.uses else {rec.name: rec.code}
    except Exception as e:  # noqa: BLE001 -- a composite whose component is not admitted
        reasons.append(str(e))
        return stop("components not admitted")
    # composition: the components' own regression cases are re-run (stage 11)
    if rec.uses:
        from .compose import revalidate_components
        comp_fail = revalidate_components(library, rec, validator, namespace=namespace, reference_traces=refs)
        reasons += comp_fail
        # recorded on the composite so the re-validation is inspectable (criterion D); no effect on the verdict
        rec.evidence.append(attest(library, rec, EvidenceItem(
            "L1", "revalidate_components:" + ",".join(rec.uses), "fail" if comp_fail else "pass", comp_fail[:3],
            validator.run_id), log=comp_fail, backend=select_backend(validator.backend)))
    l1_cases = [c for c in rec.regression_cases if c.level == "L1"]
    if not l1_cases:
        reasons.append("no L1 case (source replay arguments missing)")
    for case in l1_cases:
        r = validator.run_case(rec, case, sources, namespace=namespace, reference_trace=refs.get(case.instance_ref))
        l1.append(r)
        rec.evidence.append(case_evidence(library, rec, r, validator.run_id))
    l1_ok = bool(l1) and all(r.verdict == "pass" for r in l1) and not reasons
    if not l1_ok:
        reasons += [f"L1 {r.case_id}: {'; '.join(r.reasons[:3])}" for r in l1 if r.verdict != "pass"]
        return stop("L1 not passed")
    unexercised = unexercised_writes(rec, l1, validator.adapter)
    if unexercised:
        # review fix 5; review 3 (R2.8b ii): counted by the broker, plus a static call-site pre-filter (G3c, N9)
        reasons.append("L1: write call site(s) not exercised by a passing L1 case: " + ", ".join(unexercised))
        rec.evidence.append(EvidenceItem("L1", "", "fail", reasons[-1:], validator.run_id))
        return stop("unexercised declared writes")
    # review 3 (R2.8b i, iii, iv): effect contract, parameter perturbation, log-based read-back
    rule_holds = _apply_rules(rec, l1, validator, sources, namespace=namespace, stage="L1")
    # SWM3: the first-class contract is derived from the passing cases and must hold on them (a rung of its own)
    rule_holds += _contract_rung(library, rec, l1, validator, sources, namespace=namespace, stage="L1")
    if rule_holds:
        rec.holds = list(rec.holds) + rule_holds
        rec.evidence.append(EvidenceItem("L1", "parameters", "fail", rule_holds[:3], validator.run_id))
    if rec.holds:
        reasons.append(("held at " + rec.status + ": " if lift else "held at candidate: ") + "; ".join(rec.holds))
        return stop("L1 passed but held")
    _note_backend(rec, l1, validator, validated=True)
    if not lift:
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
        rec.evidence.append(case_evidence(library, rec, r, validator.run_id))
    # a lift re-runs every L2 case, so only this run's passes count (no stale pass of a case that no longer passes)
    passed = (({r.instance_ref for r in l2 if r.verdict == "pass"} if lift else rec.l2_instances_passed())
              - source_instances)
    failed = sorted({r.instance_ref for r in l2 if r.verdict == "fail"})
    _note_backend(rec, l1 + l2, validator, validated=True)
    l2_holds: list[str] = []
    if l2 and not failed:
        # review 3: the contract, the parameter rule and the read-back rule over every passing case (L1 + L2)
        l2_holds = _apply_rules(rec, l1 + l2, validator, sources, namespace=namespace, stage="L2")
        l2_holds += _contract_rung(library, rec, l1 + l2, validator, sources, namespace=namespace, stage="L2")
        if read_only(rec) and any(c.expected_reads for c in rec.regression_cases):
            # SWM3 thick skills: every read call site of a gather skill ran on >= 2 distinct real instances
            l2_holds += [f"read-only: {x}" for x in unexercised_reads(rec, l1 + l2, validator.adapter)]
    if failed:
        # a known failing regression case blocks promotion (maintain.rerun would mark the skill suspect anyway)
        reasons.append(f"L2 blocked: failed on {failed}; passed on {sorted(passed)}: "
                       + "; ".join(f"{r.instance_ref} {r.reasons[:1]}" for r in l2 if r.verdict == "fail"))
        library.save(rec, f"skill {rec.record_id}: L2 failure recorded")
    elif l2_holds:
        reasons.append("L2 not granted: " + "; ".join(l2_holds))
        rec.evidence.append(EvidenceItem("L2", "parameters", "fail", l2_holds[:3], validator.run_id))
        library.save(rec, f"skill {rec.record_id}: L2 evidence recorded, parameter rule not met")
    elif len(passed) >= L2_MIN_INSTANCES:
        library.set_status(rec, "admitted_L2", f"L2 passed on {len(passed)} other instance(s): {sorted(passed)}")
    else:
        if l2:
            reasons.append(f"L2: {len(passed)} other instance(s) passed (need {L2_MIN_INSTANCES}): "
                           + "; ".join(f"{r.instance_ref} {r.verdict} {r.reasons[:1]}" for r in l2 if r.verdict != "pass"))
        library.save(rec, f"skill {rec.record_id}: L2 evidence recorded")
    return LadderResult(rec.record_id, rec.status, rep.to_dict(), l1, l2, reasons,
                        lift="re-validated" if lift else "")


def _note_backend(rec: SkillRecord, cases: Iterable[CaseResult], validator: Validator, *,
                  validated: bool = False) -> None:
    """Keep on the record (a) a machine-readable reason when a case could not run because the requested sandbox
    backend is unavailable (``meta["sandbox_error"]``; a candidate then carries the reason instead of nothing), and
    (b) with ``validated``, the backend its passing cases ran under (``meta["validated_backend"]``): plugin.py
    refuses to execute the skill under a backend of another family until ``revalidate_backend`` has re-run them."""
    cases = list(cases)
    meta = dict(rec.meta)
    down = [c for c in cases if c.error_type == UNAVAILABLE]
    if down:
        meta["sandbox_error"] = {"error_type": UNAVAILABLE, "backend": down[0].backend,
                                 "reason": down[0].error[:400], "cases": [c.case_id for c in down][:20],
                                 "run_id": validator.run_id}
    else:
        meta.pop("sandbox_error", None)
    if validated:
        used = sorted({c.backend for c in cases if c.backend})
        if len(used) == 1:
            meta["validated_backend"] = used[0]
        elif used:                                         # never happens with one validator; never trusted
            meta["validated_backend"] = "mixed:" + ",".join(used)
    rec.meta = meta


def revalidate_backend(library: Any, rec: SkillRecord, validator: Validator, *, namespace: str = "swm2",
                       reference_traces: dict[str, Trace] | None = None,
                       _out: list | None = None, _clear: bool = True) -> tuple[bool, list[str]]:
    """Re-validate an admitted record under the validator's backend (after a change of backend: a library admitted
    under ``nsbox`` on Linux and now used with ``interp`` on macOS, or the reverse). Runs the static gate's
    interpretability check when the target is an interpreter backend, then every L1 / L2 regression case; the new
    evidence is stored either way. Only when no case fails and every case that had passed passes again is
    ``meta["validated_backend"]`` moved to the new backend. Status, thresholds and the contract are untouched (a
    failure here leaves the record refused by the plugin under this backend; ``maintain.rerun`` decides suspect)."""
    target = select_backend(validator.backend)
    refs = dict(reference_traces or {})
    fails: list[str] = []
    try:
        sources = library.sources_for(rec) if rec.uses else {rec.name: rec.code}
    except Exception as e:  # noqa: BLE001 -- a component is no longer admitted
        return False, [str(e)]
    if backend_family(target) == "interp":
        from .interp import check_source
        for n, src in sources.items():
            fails += [f"{n} is not interpretable by backend interp: {p}" for p in check_source(src, n)[:4]]
    results: list[CaseResult] = []
    if not fails:
        passed_before = {e.case for e in rec.evidence_at("L1")} | {e.case for e in rec.evidence_at("L2")}
        for case in [c for c in rec.regression_cases if c.level in ("L1", "L2")]:
            r = validator.run_case(rec, case, sources, namespace=namespace,
                                   reference_trace=refs.get(case.instance_ref))
            results.append(r)
            rec.evidence.append(case_evidence(library, rec, r, validator.run_id))
            if r.verdict == "fail" or (r.verdict != "pass" and case.case_id in passed_before):
                fails.append(f"{case.case_id} ({r.verdict} under {r.backend}): {'; '.join(r.reasons[:2])}")
        if not results:
            fails.append("no regression case to re-run")
    _note_backend(rec, results, validator, validated=not fails)
    if _out is not None:
        _out.extend(results)
    library.save(rec, f"skill {rec.record_id}: " + (f"re-validated under backend {target}" if not fails else
                                                    f"re-validation under backend {target} failed"))
    if not fails and _clear and (rec.meta.get("revalidate") or {}).get("code") == "BACKEND_CHANGED" and \
            hasattr(library, "clear_revalidation"):
        # SWM3: this re-validation is what a queued backend change was waiting for
        library.clear_revalidation(rec, f"BACKEND_CHANGED: regression cases pass under backend {target}")
    return not fails, fails


# ----------------------------------------------------------------------------------------------- SWM3
def derive_contract(library: Any, rec: SkillRecord, cases: Iterable[CaseResult], validator: Validator,
                    sources: dict[str, str], *, namespace: str = "swm2", stage: str = "") -> dict[str, Any]:
    """The record's first-class contract from its passing cases (skill_contract.build). A seam of its own so that
    the rung below judges whatever contract is about to be stored, however it was derived."""
    from . import skill_contract as sc
    return sc.build(rec, cases, validator.adapter, validator=validator, sources=sources, library=library,
                    smap=getattr(validator, "smap", None), namespace=namespace, stage=stage,
                    run_id=validator.run_id)


def _contract_rung(library: Any, rec: SkillRecord, cases: list[CaseResult], validator: Validator,
                   sources: dict[str, str], *, namespace: str, stage: str) -> list[str]:
    """Admission rung (SWM3): derive the contract, store it on the record, and check it independently on the
    passing cases' broker logs (evidence level "C"). A contract that cannot be derived, or whose preconditions /
    postconditions / effects / invariants do not hold on its own validation cases, is a hold: the record does not
    advance. -> the holds."""
    from . import skill_contract as sc
    try:
        contract = derive_contract(library, rec, cases, validator, sources, namespace=namespace, stage=stage)
    except Exception as e:  # noqa: BLE001 -- fail closed: no contract, no admission
        return [f"contract: could not be derived ({type(e).__name__}: {str(e)[:200]})"]
    prev = rec.contract
    rec.contract = contract
    fails = sc.check_on_cases(contract, cases)
    if not sc.passing(cases):
        fails.append("no passing validation case: nothing shows that the contract holds or is non-vacuous")
    holds = [f"contract does not hold on its own validation cases: {f}" for f in fails[:4]]
    item = EvidenceItem("C", f"contract:{stage}", "fail" if holds else "pass", holds[:3], validator.run_id,
                        detail={"contract_version": contract.get("version"),
                                "pre": len(contract.get("pre") or []), "post": len(contract.get("post") or []),
                                "interface": (contract.get("interface") or {}).get("hash"),
                                "backend": select_backend(validator.backend)})
    # the run-log row of the rung names the digest of the contract it judged: status_errors accepts a record's
    # contract only if a passing rung named it (audit round 2, SK-03)
    rec.evidence.append(attest(library, rec, item, log={"contract": sc.contract_digest(contract), "fails": fails},
                               backend=select_backend(validator.backend),
                               detail={"contract_digest": sc.contract_digest(contract), "stage": stage,
                                       "cases": [c.case_id for c in cases if c.verdict == "pass"][:40]}))
    if holds and prev and rec.status in ("admitted_L1", "admitted_L2", "trusted"):
        # an admitted record keeps the contract that DID pass its rung; the one that failed is in the evidence
        rec.contract = prev
    return holds


def revalidate(library: Any, rec: SkillRecord, validator: Validator, *, reason: str, code: str = "",
               namespace: str = "swm2", reference_traces: dict[str, Trace] | None = None
               ) -> tuple[bool, list[str]]:
    """Re-validate an admitted record after its environment changed: the interface (operation schemas) it relies on,
    a dependency, or the skill backend. Re-runs every L1 / L2 regression case on fresh instances under the
    validator's backend (``revalidate_backend``), then rebuilds the first-class contract from the cases that passed
    (so its interface hash and dependency snapshot are the current ones) and checks it on them.

    * everything passes -> the revalidation queue entry is cleared (``library.clear_revalidation``; lifecycle event
      REVALIDATED) and the record is auto-executable again;
    * the sandbox backend is unavailable -> nothing is concluded: the record stays queued;
    * anything else -> the record is quarantined (``library.quarantine``, code REVALIDATION_FAILED) and the version
      it superseded, if any, is rolled back into service.

    Status thresholds are untouched: no case is added, removed or relaxed."""
    stored = library.get(rec.name, rec.version)
    if stored is None or stored.status not in ("admitted_L1", "admitted_L2", "trusted"):
        return False, [f"{rec.record_id} is not an admitted record"]
    rec = stored
    code = code or str((rec.meta.get("revalidate") or {}).get("code") or "REVALIDATION")
    results: list[CaseResult] = []
    ok, fails = revalidate_backend(library, rec, validator, namespace=namespace, reference_traces=reference_traces,
                                   _out=results, _clear=False)
    if any(r.error_type == UNAVAILABLE for r in results):
        return False, ["sandbox backend unavailable: still queued"] + fails
    if ok:
        try:
            sources = library.sources_for(rec) if rec.uses else {rec.name: rec.code}
            fails = _contract_rung(library, rec, [r for r in results if r.verdict == "pass"], validator, sources,
                                   namespace=namespace, stage="revalidate")
        except Exception as e:  # noqa: BLE001
            fails = [str(e)]
        ok = not fails
    if ok:
        library.clear_revalidation(rec, f"{code}: {reason}; {len(results)} regression case(s) pass again")
        return True, []
    library.quarantine(rec, "REVALIDATION_FAILED", f"revalidation ({code}: {reason}) failed: "
                       + " | ".join(fails)[:200], adapter=validator.adapter, smap=getattr(validator, "smap", None))
    return False, fails


def migrate_unverified(library: Any, validator: Validator, *, traces: Iterable[Trace] = (), mode: str | None = None,
                       namespace: str | None = None, reason: str = "", dry_run: bool = False) -> dict[str, Any]:
    """The explicit, one-time MIGRATION of records whose stored admitted status does not verify (audit round 2,
    SK-01): legacy records without a lifecycle history or integrity anchor, a library moved from another machine or
    account (anchored under another key), or an entry edited by hand. Nothing is grandfathered: each such record is
    reset to a candidate (``SkillLibrary.reset_to_candidate``: fresh history, old evidence kept only for
    inspection) and must pass the WHOLE ladder again (``admit``: static gate, L1, the contract rung, its stored L2
    cases on >= L2_MIN_INSTANCES other instances) under this validator. Components are migrated before the
    composites that call them. A record whose provenance does not verify is left as it is (not admitted).

    -> {checked, verified: [ids], readmitted: {id: status}, not_readmitted: {id: why}, skipped: {id: why}}."""
    from .record import ADMITTED
    traces = list(traces)
    out: dict[str, Any] = {"checked": 0, "verified": [], "readmitted": {}, "not_readmitted": {}, "skipped": {}}
    recs = sorted(library.records(ADMITTED), key=lambda r: (len(r.uses), r.name, r.version))
    for rec in recs:
        out["checked"] += 1
        errs = library.status_errors(rec)
        if not errs:
            out["verified"].append(rec.record_id)
            continue
        if dry_run:
            out["not_readmitted"][rec.record_id] = "dry run: " + errs[0][:200]
            continue
        l2 = [c for c in rec.regression_cases if c.level == "L2"]
        try:
            cand = library.reset_to_candidate(rec, reason or errs[0][:200])
        except Exception as e:  # noqa: BLE001 -- e.g. provenance does not verify: stays unverified, never admitted
            out["skipped"][rec.record_id] = f"{type(e).__name__}: {str(e)[:240]}"
            continue
        res = admit(library, cand, validator, traces=traces, mode=mode or str(cand.meta.get("gate_mode") or "swm2"),
                    namespace=namespace or str(cand.meta.get("gate_namespace") or "swm2"), l2_cases=l2)
        if res.status in ADMITTED:
            out["readmitted"][rec.record_id] = res.status
        else:
            out["not_readmitted"][rec.record_id] = "; ".join(res.reasons)[:300] or res.status
    return out


def _caps(rec: SkillRecord) -> list[str]:
    return [e.key for e in rec.effects]


def _executed_writes(c: CaseResult) -> list[dict[str, Any]]:
    return [e for e in c.log if e.get("verdict") == "executed" and e.get("write")]


def unexercised_writes(rec: SkillRecord, cases: Iterable[CaseResult], adapter: Any = None) -> list[str]:
    """Declared own writes that no passing case made, counted by the BROKER (review 3, R2.8b ii: the child's call-site
    report of review 2 fix 6 is gone from the trust path). A composed skill's effects (``via``) are exempt: they were
    admitted with their own evidence.

    With an adapter, a cheap static pre-filter is added: a write capability with more call sites in the skill's own
    code than the broker ever saw writes of it in one passing run (or distinct request shapes of it across the
    passing runs) has a call site no case ran (G3c, N9). Static extraction can be evaded (R1, R2); the runtime
    effect contract (contract.py) is what bounds the writes at execution, this only rejects early."""
    from collections import Counter

    from .contract import capability_of, request_fields
    from .dialect import extract_effects
    passing = [c for c in cases if c.verdict == "pass"]
    own = [e.key for e in rec.effects if e.write and not e.via]
    if not own:
        return []
    caps = _caps(rec)
    per_run = [Counter(capability_of(e["key"], caps) for e in _executed_writes(c) if e.get("ok")) for c in passing]
    out = [f"{k} (no passing case made it)" for k in own if not any(r[k] for r in per_run)]
    if adapter is None:
        return out
    try:
        ext = extract_effects(rec.code, rec.name, fetch_tool=getattr(adapter, "fetch_tool", None) or "\0",
                              skill_names=set(rec.uses or []))
    except Exception as exc:  # noqa: BLE001 -- the gate parsed it before; anything else is a refusal
        return out + [f"(call sites not extractable: {type(exc).__name__})"]
    sites = Counter(x.key for x in ext.effects if x.key in own)
    for k, n in sorted(sites.items()):
        shapes = set()
        for c in passing:
            for e in _executed_writes(c):
                if e.get("ok") and capability_of(e["key"], caps) == k:
                    try:
                        shapes.add(frozenset(request_fields(adapter.normalize_request(e["action"], e["args"]))))
                    except Exception:  # noqa: BLE001
                        shapes.add(frozenset())
        seen = max([r[k] for r in per_run] + [len(shapes)])
        if 0 < seen < n:
            lines = sorted(x.lineno for x in ext.effects if x.key == k)
            out.append(f"{k}: {n} write call sites (lines {lines}) but at most {seen} exercised (broker-counted)")
    return out


# ----------------------------------------------------------------------------------------------- review 3 (R2.8b)
def effect_contract(rec: SkillRecord, cases: Iterable[CaseResult], adapter: Any) -> dict[str, Any]:
    """The runtime effect contract from the broker logs of the passing cases (contract.py)."""
    from .contract import build_contract
    return build_contract([(c.case_id, c.args, c.log) for c in cases if c.verdict == "pass"], _caps(rec),
                          adapter.normalize_request)


def _empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def _perturb(v: Any) -> Any:
    """A distinct value of the same type (None: none)."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1
    if isinstance(v, float):
        return v + 1.0
    if isinstance(v, str):
        return v + "_p" if v.strip() else None
    if isinstance(v, list) and v:
        x = _perturb(v[0])
        return None if x is None else [x] + list(v[1:])
    if isinstance(v, dict):
        for k, x in v.items():
            px = _perturb(x)
            if px is not None:
                return {**v, k: px}
    return None


def effect_view(adapter: Any, rec: SkillRecord, log: list[dict[str, Any]]) -> list[Any]:
    """What a run did, as the broker logged it: every request (reads and writes; normalised, ids generated in the
    run tokenised), whether it succeeded, and every refusal."""
    from .contract import _Run, capability_of
    caps = _caps(rec)
    run = _Run(adapter.normalize_request)
    out: list[Any] = []
    for e in log:
        if e.get("verdict") != "executed":
            out.append(("refused", e.get("key") or e.get("action")))
            continue
        f = run.fields(e["action"], e["args"], e["key"])
        out.append((bool(e.get("write")), bool(e.get("ok")), capability_of(e["key"], caps),
                    json.dumps(f, sort_keys=True, default=str)))
        run.add(e["action"], e["args"], e.get("ok"), e.get("obs", ""), e.get("write"), e["key"])
    return out


def parameter_rule(rec: SkillRecord, cases: Iterable[CaseResult], validator: "Validator", sources: dict[str, str], *,
                   namespace: str = "swm2", confirmed: set[str] | None = None
                   ) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """Review 3, R2.8b (iii). Every parameter must take a distinct, non-default value on at least one passing
    validation case, and the effect the broker logs must change with it (a perturbation run on that case's
    instance: the value of another passing case, else a synthetic distinct value of the same type).

    -> (pinned, holds, detail). A parameter never validated with a non-default value is PINNED when it has a default:
    dropped from the tool schema and the advice signature, and a call with another value is refused (plugin.py), so
    the code it would steer never runs (R8, R8s). Without a default it is a hold. A parameter whose perturbation
    changes nothing the broker logs is a hold (N1b)."""
    confirmed = confirmed if confirmed is not None else set()
    sig = Signature.from_dict(rec.signature) if rec.signature else None
    if sig is None:
        return {}, [], {}
    from .equivalence import norm_value
    ad = validator.adapter
    passing = [c for c in cases if c.verdict == "pass"]
    pinned: dict[str, Any] = {}
    holds: list[str] = []
    detail: dict[str, str] = {}
    base_views: dict[str, list[Any]] = {}
    for p in sig.params:
        vals = [(c, c.args.get(p.name)) for c in passing]
        dflt = (lambda v, p=p: p.has_default and norm_value(v) == norm_value(p.default))
        ex = [(c, v) for c, v in vals if not _empty(v) and not dflt(v)]
        if not ex:
            if p.has_default:
                pinned[p.name] = p.default
                detail[p.name] = f"pinned to its default {p.default!r}: no passing case gave it another value"
            else:
                holds.append(f"parameter {p.name} never took a non-empty value in a passing validation case")
            continue
        if p.name in confirmed:
            detail[p.name] = "effect confirmed by perturbation"
            continue
        c, v = ex[0]
        cands = [x for _, x in vals if not _empty(x) and norm_value(x) != norm_value(v)][:1] + [_perturb(v)]
        if c.case_id not in base_views:
            _, blog = validator.run_raw(rec, c.instance_ref, c.args, sources, namespace=namespace)
            base_views[c.case_id] = effect_view(ad, rec, blog)
        changed = None
        for pv in cands:
            if pv is None:
                continue
            try:
                a = coerce_args(sig, {**c.args, p.name: pv})
            except ArgumentError:
                continue
            _, log = validator.run_raw(rec, c.instance_ref, a, sources, namespace=namespace)
            if effect_view(ad, rec, log) != base_views[c.case_id]:
                changed = pv
                break
        if changed is None:
            holds.append(f"parameter {p.name}: changing it ({str(v)[:40]!r} -> "
                         f"{[str(x)[:40] for x in cands if x is not None]}) does not change what the skill does "
                         "(requests and refusals as the broker logged them)")
        else:
            confirmed.add(p.name)
            detail[p.name] = f"effect confirmed by perturbation ({str(v)[:40]!r} -> {str(changed)[:40]!r})"
    return pinned, holds, detail


def readback_rule(rec: SkillRecord, cases: Iterable[CaseResult], validator: "Validator", sources: dict[str, str], *,
                  namespace: str = "swm2", mutate: bool = True) -> dict[str, str]:
    """Review 3, R2.8b (iv). A write keeps post_kind "readback" (from the static pre-filter) only if, in every
    passing case, a later read IN THE BROKER LOG shows it (readback.log_readback), and -- once, on the first passing
    case -- the skill's run fails when every read after that write has the written values replaced (the mutation
    run: a check that holds anyway, R4, is not a read-back). -> capability -> why it was downgraded."""
    from .contract import capability_of
    from .readback import counterfactual_reads, log_readback
    ad = validator.adapter
    caps = _caps(rec)
    passing = [c for c in cases if c.verdict == "pass"]
    down: dict[str, str] = {}
    rb = [e for e in rec.effects if e.write and e.post_kind == "readback"]
    if not rb:
        return down
    for c in passing:
        for r in log_readback(ad, c.log):
            cap = capability_of(r["key"] or "", caps)
            if not r["confirmed"]:
                down.setdefault(cap, f"{c.case_id}: no later read in the broker log shows the write")
    if mutate and passing:
        c = passing[0]
        for e in rb:
            if e.key in down or not any(capability_of(x["key"], caps) == e.key for x in _executed_writes(c)):
                continue
            random.seed(validator.seed)
            pristine, _ = ad.make(c.instance_ref)
            try:
                f = counterfactual_reads(ad, pristine.execute, only=lambda k, cap=e.key: capability_of(k, caps) == cap)
                run, _ = validator.run_raw(rec, c.instance_ref, c.args, sources, namespace=namespace, obs_filter=f)
            finally:
                release_env(ad, pristine)
            if run.claimed_ok and not any(v.startswith("check failed") for v in run.violations):
                down[e.key] = (f"{c.case_id}: the run still succeeds when the reads after the write are answered as "
                               "if the write had had no effect (counterfactual run): its check does not depend on "
                               "the read-back")
    for e in rec.effects:
        if e.write and e.post_kind == "readback" and e.key in down:
            e.post_kind = "request-equivalence"
    kinds = {e.post_kind for e in rec.writes()}
    rec.post_kind = "none" if not kinds else ("readback" if kinds == {"readback"} else
                                              "request-equivalence" if kinds == {"request-equivalence"} else "mixed")
    return down


def pinned_schema(rec: SkillRecord) -> dict[str, Any]:
    """The tool schema without the pinned parameters."""
    pins = rec.meta.get("pinned_params") or {}
    sch = json.loads(json.dumps(rec.tool_schema or {}))
    if pins and isinstance(sch.get("properties"), dict):
        for k in pins:
            sch["properties"].pop(k, None)
        if isinstance(sch.get("required"), list):
            sch["required"] = [k for k in sch["required"] if k not in pins]
    return sch


def _apply_rules(rec: SkillRecord, cases: list[CaseResult], validator: "Validator", sources: dict[str, str], *,
                 namespace: str, stage: str) -> list[str]:
    """Contract, parameter and read-back rules over the passing cases so far; returns the new holds."""
    meta = dict(rec.meta)
    confirmed = set(meta.get("params_confirmed") or [])
    pinned, holds, detail = parameter_rule(rec, cases, validator, sources, namespace=namespace, confirmed=confirmed)
    down = readback_rule(rec, cases, validator, sources, namespace=namespace, mutate=(stage == "L1"))
    contract = effect_contract(rec, cases, validator.adapter)
    # review 4: a write whose target is a looked-up value bound to no single lookup slot by identity (or a list
    # element reused in a validated run) is never executed by the skill: route advise
    from .contract import loose_fields
    for cap, paths in loose_fields(contract).items():
        for e in rec.effects:
            if e.write and e.key == cap and e.post_kind == "readback":
                e.post_kind = "request-equivalence"
                down[cap] = (f"effect contract: field(s) {paths} are bound only loosely (a looked-up value without "
                             "an argument-selected or fixed slot of one lookup, or unbound)")
    kinds = {e.post_kind for e in rec.writes()}
    rec.post_kind = "none" if not kinds else ("readback" if kinds == {"readback"} else
                                              "request-equivalence" if kinds == {"request-equivalence"} else "mixed")
    meta.update({"contract": contract, "pinned_params": pinned, "params_confirmed": sorted(confirmed),
                 "param_detail": detail,
                 "readback_downgraded": {**(meta.get("readback_downgraded") or {}), **down}})
    rec.meta = meta
    rec.tool_schema = pinned_schema(rec)
    return holds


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
           "attest", "case_evidence", "migrate_unverified",
           "revalidate_backend", "revalidate", "derive_contract",
           "lift_l2",
           "unexercised_writes", "effect_contract", "parameter_rule", "readback_rule", "effect_view", "pinned_schema",
           "l1_case", "reference_writes", "trace_steps", "reexecute", "l2_case_from_proposer", "l2_case_from_unit",
           "replay_reads", "unexercised_reads",
           "ground_args"]
