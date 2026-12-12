"""SWM3: contract enforcement around one skill execution (used by plugin.SkillsPlugin.invoke).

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
from typing import Any, Callable

from . import predicates as P
from . import skill_contract as sc
from .sandbox_exec import EffectBroker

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


def check_pre(contract: dict[str, Any], args: dict[str, Any], *, log: list[dict[str, Any]],
              probe: P.ReadProbe | None, smap: Any = None, known: list[str] | None = None) -> PreDecision:
    caps = list(contract.get("capabilities") or [])
    ctx = P.EvalContext(log=sc._clean(log), args=args, capabilities=caps, probe=probe, map=smap, known_ops=known)
    vs = [P.evaluate(p, ctx) for p in sc.preds(contract, "pre")]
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


__all__ = ["PreDecision", "PostResult", "check_pre", "check_post", "recovery", "probe_for", "known_ops",
           "REJECT_CODES", "FAILURE_CODES"]
