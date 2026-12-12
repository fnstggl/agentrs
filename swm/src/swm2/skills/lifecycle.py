"""SWM3: explicit lifecycle records for skills.

Every change of a record's status made through ``SkillLibrary`` (``propose``, ``set_status``, supersession,
``quarantine``, ``rollback``) appends one machine-readable event to ``SkillRecord.history``; the revalidation queue
appends non-transition events (``kind`` "revalidation_queued" / "revalidated" / "contract"). An event is::

    {kind, from, to, view_from, view_to, reason_code, reason, evidence_refs, backend, contract_version, ts,
     record_id, code_digest, n_evidence, prev, h}

``h`` is the SHA-256 of the event body and the previous event's ``h`` (a hash chain per record), so an event cannot
be removed or rewritten without rewriting every later one. ``verify_history`` checks the chain, that the transitions
are legal and consecutive, and that the last one ends in the record's current status: a status changed by editing
the field outside the library API is detected (``SkillLibrary.status_errors`` adds the provenance and the evidence
thresholds).

The lifecycle VIEW maps the stored statuses (record.STATUSES, unchanged) onto the SWM3 names:

    DISCOVERED    no record yet: an effect unit / mined pattern (the ``from`` of the first event)
    CANDIDATE     status candidate, no validation evidence yet
    VALIDATING    status candidate with validation evidence recorded (ladder in progress or held), or an admitted
                  record queued for revalidation (``meta["revalidate"]``: not auto-executed until re-run)
    REJECTED      status candidate whose static gate rejected it, or status retired for any reason but supersession
    ADMITTED      admitted_L1, or admitted_L2 whose route is advise (shown as advice, never executed)
    ACTIVE        admitted_L2 / trusted with route execute (auto-executable, subject to its contract)
    QUARANTINED   status suspect (``meta["quarantine"]`` holds the machine-readable reason code)
    SUPERSEDED    status retired because a newer version was admitted at least as high
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .record import TRANSITIONS, SkillRecord, code_digest

VIEW_STATES = ("DISCOVERED", "CANDIDATE", "VALIDATING", "ADMITTED", "ACTIVE", "QUARANTINED", "SUPERSEDED",
               "REJECTED")
REASON_CODES = ("PROPOSED", "ADMIT_L1", "ADMIT_L2", "TRUSTED_L3", "USE_FAILED", "CONTRACT_VIOLATION",
                "POSTCONDITION_FAILED", "INVARIANT_FAILED", "REGRESSION_FAILED", "CATALOGUE_CHANGED",
                "INTERFACE_CHANGED", "DEPENDENCY_CHANGED", "BACKEND_CHANGED", "REVALIDATION_FAILED", "REVALIDATED",
                "RECOVERED", "SUPERSEDED", "REPAIR_RETIRED", "ROLLBACK", "RETIRED", "CONTRACT_UPDATED",
                "QUARANTINED")
EVENT_KINDS = ("transition", "rollback", "revalidation_queued", "revalidated", "contract")


def is_superseded(rec: SkillRecord) -> bool:
    return rec.status == "retired" and str(rec.meta.get("status_reason", "")).startswith("superseded by")


def view_state(rec: SkillRecord) -> str:
    """The SWM3 lifecycle name of a record (see the module docstring for the mapping)."""
    s = rec.status
    if s == "candidate":
        if rec.gate and rec.gate.get("passed") is False:
            return "REJECTED"
        return "VALIDATING" if rec.evidence else "CANDIDATE"
    if s == "suspect":
        return "QUARANTINED"
    if s == "retired":
        return "SUPERSEDED" if is_superseded(rec) else "REJECTED"
    if rec.meta.get("revalidate"):
        return "VALIDATING"
    return "ACTIVE" if rec.route_default == "execute" else "ADMITTED"


def infer_code(old: str | None, new: str, reason: str) -> str:
    """The reason code of a transition whose caller gave only text (the pre-SWM3 call sites)."""
    r = reason.lower()
    if old is None:
        return "PROPOSED"
    if new == "admitted_L1" and old == "candidate":
        return "ADMIT_L1"
    if new == "admitted_L2" and old != "suspect":
        return "ADMIT_L2"
    if new == "trusted" and old != "suspect":
        return "TRUSTED_L3"
    if old == "suspect" and new != "retired":
        return "RECOVERED"
    if new == "suspect":
        for needle, code in (("contract violation", "CONTRACT_VIOLATION"), ("postcondition", "POSTCONDITION_FAILED"),
                             ("invariant", "INVARIANT_FAILED"), ("catalogue changed", "CATALOGUE_CHANGED"),
                             ("interface", "INTERFACE_CHANGED"), ("revalidation", "REVALIDATION_FAILED"),
                             ("regression", "REGRESSION_FAILED"), ("failure in use", "USE_FAILED")):
            if needle in r:
                return code
        return "QUARANTINED"
    if new == "retired":
        return "SUPERSEDED" if r.startswith("superseded") else "REPAIR_RETIRED" if "repair" in r else "RETIRED"
    return "RETIRED"


def _hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:32]


def make_event(rec: SkillRecord, history: list[dict[str, Any]], *, kind: str, frm: str | None, to: str, code: str,
               reason: str, view_from: str, view_to: str, ts: float | None = None,
               detail: dict[str, Any] | None = None) -> dict[str, Any]:
    if not str(reason or "").strip():
        raise ValueError("a lifecycle event needs a reason")
    if not code or kind not in EVENT_KINDS:
        raise ValueError(f"a lifecycle event needs a reason code and a known kind (got {code!r}, {kind!r})")
    n_before = history[-1]["n_evidence"] if history else 0
    refs = [f"ev:{rec.record_id}:{i}" for i in range(min(n_before, len(rec.evidence)), len(rec.evidence))]
    body = {"kind": kind, "from": frm, "to": to, "view_from": view_from, "view_to": view_to, "reason_code": code,
            "reason": str(reason)[:300], "evidence_refs": refs[-40:], "backend": str(rec.meta.get("validated_backend") or ""),
            "contract_version": int((rec.contract or {}).get("version") or 0),
            "ts": float(time.time() if ts is None else ts), "record_id": rec.record_id,
            "code_digest": code_digest(rec.code), "n_evidence": len(rec.evidence),
            "prev": history[-1]["h"] if history else ""}
    if detail:
        body["detail"] = json.loads(json.dumps(detail, default=str))
    return {**body, "h": _hash(body)}


def verify_history(rec: SkillRecord) -> list[str]:
    """Why the record's history does not support its current status ([] = it does)."""
    errs: list[str] = []
    prev, status = "", None
    for i, ev in enumerate(rec.history):
        body = {k: v for k, v in ev.items() if k != "h"}
        if ev.get("h") != _hash(body) or ev.get("prev") != prev:
            errs.append(f"history event {i} is not intact (hash chain)")
            break
        prev = ev["h"]
        if ev.get("record_id") != rec.record_id or ev.get("code_digest") != code_digest(rec.code):
            errs.append(f"history event {i} belongs to another record or other code")
        if not str(ev.get("reason") or "").strip() or not ev.get("reason_code"):
            errs.append(f"history event {i} has no reason")
        if ev.get("kind") in ("transition", "rollback"):
            if ev.get("from") != status:
                errs.append(f"history event {i} starts from {ev.get('from')!r}, but the record was {status!r}")
            elif status is None:
                if ev.get("to") != "candidate":
                    errs.append("the first transition must enter the library as a candidate")
            elif ev["kind"] == "rollback":
                if status != "retired" or ev.get("reason_code") != "ROLLBACK":
                    errs.append(f"history event {i}: only a superseded version is rolled back")
            elif ev.get("to") not in TRANSITIONS.get(status, ()):
                errs.append(f"history event {i}: illegal transition {status} -> {ev.get('to')}")
            status = ev.get("to")
        elif ev.get("from") != ev.get("to"):
            errs.append(f"history event {i} ({ev.get('kind')}) may not change the status")
    if rec.history and not errs and status != rec.status:
        errs.append(f"status is {rec.status!r} but the last recorded transition ended in {status!r}: the status "
                    "field was changed outside the library API")
    return errs


def summary(rec: SkillRecord) -> list[dict[str, Any]]:
    return [{k: ev.get(k) for k in ("kind", "from", "to", "view_to", "reason_code", "contract_version", "backend",
                                    "ts")} for ev in rec.history]


__all__ = ["VIEW_STATES", "REASON_CODES", "EVENT_KINDS", "view_state", "infer_code", "make_event", "verify_history",
           "is_superseded", "summary"]
