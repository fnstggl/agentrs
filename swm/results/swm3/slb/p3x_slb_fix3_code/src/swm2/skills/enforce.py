"""SWM3: contract enforcement around one skill execution.

Audit round 2 (SK-05 / SK-06 / SK-07): ``guarded_run`` is the ONE entry point through which a skill reaches an
environment -- ``SkillsPlugin.invoke`` (and through it the planner's steps and ``auto_establish``), the re-attempt /
practice tool ``sw_port.CandidateSkillPlugin``, and any composite (whose components are checked here before its
first write). ``dry_run`` is the read-only variant behind ``routing.pre_holds`` (the advise route's applicability
check). No other module of this package calls ``run_sandboxed`` except the admission validator's own validation
runs on fresh instances (tests/swm2/skills/test_swm3_contracts_repairs.py enumerates the call sites).

``check_pre``   applicability + preconditions on observable state BEFORE the run: the reads of the dry run (already
                in a broker log) and, where those do not answer, read probes through a dry-run ``EffectBroker``.
                FALSE -> reject (nothing written); UNKNOWN that no allowed probe resolves -> not auto-executed.
``check_post``  postconditions, effect changes and invariants on observable state AFTER the run: the run's own
                broker log and read-back probes. Anything FALSE -> the use failed, whatever the skill returned;
                UNKNOWN -> success is not claimed.
``recovery``    what the contract's failure modes allow after a failed run: a retry only when no write was made or
                every write the skill can make is declared idempotent (``retry_safe``); never a claim of rollback.

Every decision is a plain dict (machine-readable ``code``) that the plugin returns to the agent and records in the
use. Nothing here touches an environment except through the ``ReadProbe`` it is given.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable

from . import predicates as P
from . import skill_contract as sc
from .sandbox_exec import EffectBroker, backend_family, run_sandboxed, select_backend

REJECT_CODES = ("ARGUMENT_TYPE", "PRECONDITION_FALSE", "PRECONDITION_UNKNOWN", "INTERFACE_CHANGED",
                "DEPENDENCY_CHANGED", "REVALIDATION_PENDING", "BACKEND_CHANGED", "NOT_ADMITTED", "NO_CONTRACT",
                "STATUS_NOT_VERIFIED")
FAILURE_CODES = ("RUN_FAILED", "PARTIAL_EXECUTION", "POSTCONDITION_FALSE", "POSTCONDITION_UNKNOWN",
                 "INVARIANT_VIOLATED", "CONTRACT_VIOLATION", "READBACK_FAILED")


def probe_for(adapter: Any, execute: Callable[[str, dict], "tuple[bool, Any]"], capabilities: list[str], *,
              max_probes: int = 8) -> P.ReadProbe:
    """A read probe over a dry-run broker: capabilities checked, the first write stopped, a small budget."""
    broker = EffectBroker(execute, capabilities, key_fn=adapter.action_key, is_write=adapter.is_write,
                          max_actions=max_probes, dry_run=True)
    return P.ReadProbe(broker, max_probes=max_probes)


def known_ops(adapter: Any, capabilities: list[str]) -> list[str] | None:
    """The capabilities the agent-visible catalogue still documents (None: no catalogue to ask)."""
    try:
        cat = adapter.catalogue()
    except Exception:  # noqa: BLE001
        return None
    return [c for c in capabilities if cat.entry_for(c) is not None or f"tool:{c}" in cat.by_id]


@dataclasses.dataclass
class PreDecision:
    allow: bool
    code: str = ""
    reason: str = ""
    verdicts: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    failed: list[dict[str, Any]] = dataclasses.field(default_factory=list)     # the FALSE / UNKNOWN predicates
    before: dict[str, Any] = dataclasses.field(default_factory=dict)
    probes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"allow": self.allow, "code": self.code, "reason": self.reason, "failed": self.failed[:6],
                "probes": self.probes, "checked": len(self.verdicts)}


def _component_verdicts(components: list[dict[str, Any]], args: dict[str, Any], ctx: P.EvalContext
                        ) -> tuple[list[P.Verdict], list[str]]:
    """Audit round 2 (SK-05): the preconditions of a composite's components, over the composite's arguments, in
    call order. A FieldEquals precondition on a field that an EARLIER component's contract says it establishes is
    judged against that established value (as planner.plan does); everything else is evaluated on the state
    observable NOW, before the composite's first write."""
    assumed: dict[str, str] = {}
    out: list[P.Verdict] = []
    deferred: list[str] = []
    for row in components:
        for p in row["pre"]:
            g = P.substitute(p, args)
            slot = P._canon([g["entity"], g["field"]]) if g.op == "FieldEquals" else None
            if slot is not None and slot in assumed:
                same = assumed[slot] == P._canon(g["value"])
                v = P.Verdict(P.TRUE if same else P.FALSE,
                              f"{g['field']} is left " + ("as required" if same else "otherwise")
                              + " by an earlier step of the composite", [{"source": "contract"}], g.to_dict())
            else:
                v = P.evaluate(g, ctx)
            v.reason = f"component {row['skill']}: {v.reason}"
            out.append(v)
        for e in row["establishes"]:
            g = P.substitute(e, args)
            if not P.params_of(g) and "any" not in json.dumps(g["value"]):
                assumed[P._canon([g["entity"], g["field"]])] = P._canon(g["value"])
        deferred += [f"{row['skill']}: {d}" for d in row["deferred"]]
    return out, deferred


def check_pre(contract: dict[str, Any], args: dict[str, Any], *, log: list[dict[str, Any]],
              probe: P.ReadProbe | None, smap: Any = None, known: list[str] | None = None,
              components: list[dict[str, Any]] | None = None) -> PreDecision:
    caps = list(contract.get("capabilities") or [])
    ctx = P.EvalContext(log=sc._clean(log), args=args, capabilities=caps, probe=probe, map=smap, known_ops=known)
    vs = [P.evaluate(p, ctx) for p in sc.preds(contract, "pre")]
    if components:
        cvs, _deferred = _component_verdicts(components, args, ctx)
        vs += cvs
    n = len(probe.calls) if probe is not None else 0
    out = [v.to_dict() for v in vs]
    false = [v.to_dict() for v in vs if v.value is P.FALSE]
    if false:
        return PreDecision(False, "PRECONDITION_FALSE", false[0]["reason"], out, false, probes=n)
    unknown = [v.to_dict() for v in vs if v.value is P.UNKNOWN]
    if unknown:
        return PreDecision(False, "PRECONDITION_UNKNOWN",
                           "applicability is unknown and no allowed read resolves it: " + unknown[0]["reason"],
                           out, unknown, probes=n)
    before = P.snapshot(sc.change_preds(contract), ctx)
    return PreDecision(True, "", "every precondition holds on the observable state", out, [], before,
                       len(probe.calls) if probe is not None else 0)


@dataclasses.dataclass
class PostResult:
    state: str                    # "TRUE" | "FALSE" | "UNKNOWN"
    code: str = ""
    verdicts: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    failed: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    actual: list[dict[str, Any]] = dataclasses.field(default_factory=list)     # what was observed instead
    probes: int = 0


def check_post(contract: dict[str, Any], args: dict[str, Any], *, log: list[dict[str, Any]],
               probe: P.ReadProbe | None, before: dict[str, Any] | None = None, smap: Any = None) -> PostResult:
    caps = list(contract.get("capabilities") or [])
    ctx = P.EvalContext(log=sc._clean(log), args=args, capabilities=caps, probe=probe, map=smap,
                        before=before or {})
    inv = [P.evaluate(p, ctx) for p in sc.preds(contract, "invariants")]
    post = [P.evaluate(p, ctx) for p in sc.preds(contract, "post") + sc.change_preds(contract)]
    vs = inv + post
    out = [v.to_dict() for v in vs]
    n = len(probe.calls) if probe is not None else 0
    bad_inv = [v.to_dict() for v in inv if v.value is P.FALSE]
    false = [v.to_dict() for v in post if v.value is P.FALSE]
    actual = [e for v in vs if v.value is not P.TRUE for e in v.evidence if "observed" in e or "after" in e
              or "obs_head" in e][:8]
    if bad_inv or false:
        return PostResult("FALSE", "INVARIANT_VIOLATED" if bad_inv else "POSTCONDITION_FALSE", out,
                          bad_inv + false, actual, n)
    unknown = [v.to_dict() for v in vs if v.value is P.UNKNOWN]
    if unknown:
        return PostResult("UNKNOWN", "POSTCONDITION_UNKNOWN", out, unknown, actual, n)
    return PostResult("TRUE", "", out, [], [], n)


def recovery(contract: dict[str, Any] | None, log: list[dict[str, Any]], *, retried: bool = False) -> dict[str, Any]:
    """The recovery the contract allows after a failed or unverified run, from what the broker executed. A write
    that reached the environment counts as possibly applied even when its response was an error (a timeout after
    the effect is indistinguishable from a refusal): it is listed and it blocks a blind retry."""
    writes = [e for e in log if e.get("verdict") == "executed" and e.get("write")]
    keys = [str(e.get("key")) for e in writes]
    eff = {e["op"]: e for e in (contract or {}).get("effects") or [] if e.get("write")}

    def safe(key: str) -> bool:
        return any(e.get("retry_safe") and (op == key or P.capability_matches(op, key)) for op, e in eff.items())
    out: dict[str, Any] = {"writes_executed": keys, "retried": retried,
                           "writes_reported_failed": [str(e.get("key")) for e in writes if not e.get("ok")],
                           "rollback": "not performed: the skill cannot undo a write it made; "
                                       + ("the writes listed may still be in effect" if keys
                                          else "nothing was written")}
    if not keys:
        out.update(policy="return_to_agent", retry_safe=True,
                   note="nothing was written: calling again (or doing the steps directly) is safe")
    elif all(safe(k) for k in keys) and bool(eff) and all(e.get("retry_safe") for e in eff.values()):
        out.update(policy="retry_once", retry_safe=True,
                   note="every write this skill can make is declared idempotent")
    else:
        out.update(policy="return_to_agent", retry_safe=False,
                   retry_refused="a non-idempotent write was already executed (" + ", ".join(keys[:4])
                                 + "): the skill is not re-run; inspect the actual state before acting")
    return out


# ----------------------------------------------------------------------------------------------- the entry point
def backend_mismatch(rec: Any, backend: str | None) -> str:
    """"" when the record was validated under the family of the active backend; else why it may not run. A skill
    admitted under one backend (nsbox = real Python; interp / interp-proc = the dialect interpreter) is NOT executed
    under the other until its regression cases have been re-run there (``admission.revalidate_backend``). A record
    without ``validated_backend`` predates the interpreter: it was validated under nsbox."""
    active = select_backend(backend)
    validated = str(rec.meta.get("validated_backend") or "nsbox")
    if backend_family(validated) == backend_family(active) and not validated.startswith("mixed:"):
        return ""
    return (f"validated under skill backend {validated!r}, but the active backend is {active!r}: it must be "
            "re-validated under this backend before it can run")


def dry_run(rec: Any, sources: dict[str, str], args: dict[str, Any], adapter: Any,
            execute: Callable[[str, dict], "tuple[bool, Any]"], *, limits: Any = None, max_actions: int = 20,
            backend: str | None = None) -> tuple[Any, EffectBroker]:
    """The READ-ONLY run behind ``routing.pre_holds``: the skill's reads go through the agent's action interface,
    its first write is stopped by the broker and never executed. -> (SkillRun, broker)."""
    from swm2.sandbox.skills import SkillLimits
    from .record import read_only
    broker = EffectBroker(execute, [e.key for e in rec.effects], key_fn=adapter.action_key, is_write=adapter.is_write,
                          max_actions=max_actions, dry_run=True, read_only=read_only(rec))
    run = run_sandboxed(sources, rec.name, args, broker, limits=limits or SkillLimits(wall_s=20, cpu_s=5),
                        backend=backend)
    return run, broker


@dataclasses.dataclass
class Execution:
    """What ``guarded_run`` did. ``rejected`` is set when NOTHING was executed (a structured refusal: ``code`` in
    REJECT_CODES); otherwise ``run`` / ``broker`` / ``logs`` describe the brokered run and ``post`` the check of
    the contract after it (None when no contract was in force: ``verified`` is then False)."""
    rejected: dict[str, Any] | None = None
    args: dict[str, Any] = dataclasses.field(default_factory=dict)
    contract: dict[str, Any] | None = None
    pre: PreDecision | None = None
    dry_fail: str = ""
    run: Any = None
    broker: Any = None
    logs: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    retried: bool = False
    post: PostResult | None = None
    deferred: list[str] = dataclasses.field(default_factory=list)
    rec: Any = None                # the record that was run (the last anchored state when a hand edit was reverted)
    healed: bool = False

    @property
    def verified(self) -> bool:
        """The contract's postconditions, effect changes and invariants were checked TRUE on observable state."""
        return self.post is not None and self.post.state == "TRUE"


def _refuse(code: str, reason: str, **extra: Any) -> Execution:
    return Execution(rejected={"code": code, "reason": reason, **extra})


def guarded_run(library: Any, adapter: Any, rec: Any, args: dict[str, Any],
                execute: Callable[[str, dict], "tuple[bool, Any]"], *, policy: str = "admitted",
                probe_execute: Callable[[str, dict], "tuple[bool, Any]"] | None = None,
                enforce_contract: bool = True, precheck: bool = True, limits: Any = None, max_actions: int = 40,
                backend: str | None = None, smap: Any = None, max_probes: int = 8, namespace: str = "swm2",
                pinned: tuple | None = None) -> Execution:
    """THE entry point for executing a skill against an environment (module docstring).

    ``policy``:
      "admitted"   the executor's tool path. The record must be admitted on the execute route with a verified
                   stored status (``library.status_errors``), validated under the active backend, not queued for
                   revalidation, carry its runtime effect contract and -- unless ``enforce_contract`` is False (an
                   explicit configuration switch, SWMConfig.skills_enforce_contract) -- an executable first-class
                   contract whose interface and dependencies are current.
      "candidate"  the re-attempt / practice path (diagnostic: one named candidate or admitted_L1 record). The
                   status is not required; everything else that exists is enforced -- a pending revalidation
                   refuses, and when the record carries a first-class contract its preconditions are checked
                   before and its postconditions after the run. Without a contract the run is UNVERIFIED
                   (``Execution.verified`` False): the caller must not report it as a verified success.

    Order: status -> backend -> arguments -> effect contract -> revalidation -> contract present / executable ->
    staleness -> components runnable -> dry run -> preconditions (own, then components') -> brokered run (retried
    once only when the contract says every write is idempotent) -> postconditions / effect changes / invariants.
    """
    from .record import read_only as _read_only
    from .routing import pre_holds, route
    from .signature import ArgumentError, Signature, coerce_args
    from swm2.sandbox.skills import SkillLimits
    from . import lifecycle
    if policy not in ("admitted", "candidate"):
        raise ValueError(f"unknown execution policy {policy!r}")
    name = rec.name
    limits = limits or SkillLimits(wall_s=30, cpu_s=10)
    admitted = policy == "admitted"
    healed = False
    if admitted:
        if not rec.admitted or route(rec).route != "execute" or \
                (pinned is not None and pinned != (rec.version, rec.full_digest)):
            return _refuse("NOT_ADMITTED", f"skill {name} is not available for execution (not admitted at an "
                                           "execute level, or changed since it was listed)")
        errs = library.status_errors(rec) if hasattr(library, "status_errors") else []
        if errs and callable(getattr(library, "heal", None)):
            # audit round 2 (SK-03): the stored entry was edited outside the library API. The edit counts for
            # nothing in EITHER direction: the last state the library itself wrote is restored, and it is that
            # state -- with its own contract -- that is judged (and run, if it is an admitted, verified record)
            good = library.heal(rec.record_id)
            if good is not None and good.admitted and route(good).route == "execute" and \
                    not library.status_errors(good):
                rec, errs, healed = good, [], True
        if errs:
            return _refuse("STATUS_NOT_VERIFIED",
                           f"skill {name} is not available for execution: its stored status is not supported by "
                           f"its provenance, evidence and lifecycle history ({errs[0]})", errors=errs[:4])
        mismatch = backend_mismatch(rec, backend)
        if mismatch:
            return _refuse("BACKEND_CHANGED", f"skill {name} is not available for execution: {mismatch}",
                           queue=("BACKEND_CHANGED", mismatch))
    sig = None
    if rec.signature:
        sig = Signature.from_dict(rec.signature)
    elif not admitted:
        try:
            from .signature import signature_from_source
            sig = signature_from_source(rec.code, rec.name, require_annotations=False)
        except Exception:  # noqa: BLE001 -- a candidate whose signature cannot be read runs with the raw arguments
            sig = None
    try:
        a = coerce_args(sig, args) if sig is not None else dict(args)
    except ArgumentError as e:
        return _refuse("ARGUMENT_TYPE", f"bad arguments for {name}: {e}")
    pins = rec.meta.get("pinned_params") or {}
    from .equivalence import norm_value
    bad = [k for k, d in pins.items() if k in a and norm_value(a[k]) != norm_value(d)]
    if bad:
        return _refuse("ARGUMENT_TYPE", f"bad arguments for {name}: parameter(s) {bad} were never validated with a "
                                        "value other than their default; they are pinned to it")
    effect_contract = rec.meta.get("contract")
    if admitted and rec.writes() and not isinstance(effect_contract, dict):
        return _refuse("NO_CONTRACT", f"skill {name} has no runtime effect contract (admitted before review 3); "
                                      "it must be re-validated before it can run")
    pending = rec.meta.get("revalidate") or lifecycle.pending_revalidation(rec)
    if pending:
        return _refuse("REVALIDATION_PENDING",
                       f"skill {name} is queued for revalidation ({pending.get('code')}: "
                       f"{pending.get('reason')}); it is not executed until its cases pass again")
    fc = None                                           # the first-class contract in force
    if enforce_contract:
        cerrs = sc.executable_errors(rec.contract, writes=bool(rec.writes()))
        if cerrs and (admitted or rec.admitted):
            # audit round 2 (SK-03 / SK-04): a missing, emptied or unparsable contract is never "nothing to enforce"
            return _refuse("NO_CONTRACT", f"skill {name} is not executed: {cerrs[0]}. It must pass the contract "
                                          "rung again before it can run. Nothing was written.", errors=cerrs[:4])
        fc = (rec.contract or None) if not cerrs else None     # a candidate without a usable contract: UNVERIFIED
    if fc is not None and (admitted or rec.admitted):
        code, detail = sc.staleness(rec, library, adapter, smap)
        if code:
            return _refuse(code, f"skill {name} is not executed: {detail}. It is queued for revalidation. "
                                 "Nothing was written.", queue=(code, detail))
    try:
        sources = library.sources_for(rec, admitted_only=admitted)
    except Exception as e:  # noqa: BLE001 -- a component stopped being admitted / runnable since the listing
        return _refuse("DEPENDENCY_CHANGED", f"skill {name} is not available: {e}",
                       queue=("DEPENDENCY_CHANGED", str(e)) if admitted else None)
    caps = [e.key for e in rec.effects]
    probe_execute = probe_execute or execute
    ex = Execution(args=a, contract=fc, rec=rec, healed=healed)
    dry_log: list[dict[str, Any]] = []
    if admitted and precheck and rec.pre:
        pc = pre_holds(rec, sources, a, adapter, execute, limits=limits, backend=backend, log_out=dry_log)
        if not pc.holds:
            ex.dry_fail = pc.reason
    if fc is not None:
        try:
            comps = sc.component_conditions(rec, library) if rec.uses else []
        except Exception as e:  # noqa: BLE001 -- a composite whose components cannot be read is not run
            return _refuse("DEPENDENCY_CHANGED", f"skill {name}: its components' contracts cannot be read ({e})")
        ex.deferred = [f"{r['skill']}: {d}" for r in comps for d in r["deferred"]]
        ex.pre = check_pre(fc, a, log=dry_log, smap=smap, known=known_ops(adapter, caps), components=comps,
                           probe=probe_for(adapter, probe_execute, caps, max_probes=max_probes))
    if ex.dry_fail and (ex.pre is None or ex.pre.allow):
        # the skill's own require() stopped the dry run (a condition the contract has no predicate for)
        ex.rejected = {"code": "PRECONDITION_FALSE", "reason": ex.dry_fail, "source": "dry_run"}
        return ex
    if ex.pre is not None and not ex.pre.allow:
        ex.rejected = {"code": ex.pre.code, "reason": ex.pre.reason, "source": "contract"}
        return ex
    while True:
        broker = EffectBroker(execute, caps, key_fn=adapter.action_key, is_write=adapter.is_write,
                              max_actions=max_actions,
                              contract=effect_contract if rec.writes() and isinstance(effect_contract, dict) else None,
                              skill_args=a, normalize=adapter.normalize_request, read_only=_read_only(rec))
        run = run_sandboxed(sources, name, a, broker, namespace=namespace, limits=limits, backend=backend)
        if run.ok and broker.checker is not None:
            # review 4: a run that reports success wrote every distinct element of a count list exactly once
            broker.contract_violations.extend(broker.checker.finish())
        ex.logs += broker.log
        ex.run, ex.broker = run, broker
        if fc is None or run.ok or ex.retried or broker.contract_violations:
            break
        rc = recovery(fc, ex.logs)
        if rc["policy"] != "retry_once" or not rc["writes_executed"]:
            break                                # never re-run after a non-idempotent write; and a run that
        ex.retried = True                        # wrote nothing is handed back to the agent, not looped
    wrote = [x for x in ex.logs if x["verdict"] == "executed" and x.get("write")]     # reached the environment
    if fc is not None and (ex.run.ok or wrote):
        ex.post = check_post(fc, a, log=ex.broker.log, before=ex.pre.before if ex.pre is not None else {},
                             smap=smap, probe=probe_for(adapter, probe_execute, caps, max_probes=max_probes))
    return ex


__all__ = ["PreDecision", "PostResult", "check_pre", "check_post", "recovery", "probe_for", "known_ops",
           "REJECT_CODES", "FAILURE_CODES", "guarded_run", "dry_run", "Execution", "backend_mismatch"]
