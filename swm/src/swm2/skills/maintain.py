"""Stage 13, maintenance, and the L3 bookkeeping of stage 9 (diagnosis §4.2, §4.4).

* ``reground``: when the agent-visible catalogue changes (fingerprint differs from the one recorded in a skill's
  regression cases), every admitted skill's effects are re-grounded statically (milliseconds per skill); a route
  that no longer resolves to exactly one documented endpoint makes the skill ``suspect``.
* ``rerun``: re-run the regression cases of admitted skills -- all of them, those touching given endpoints (drift
  reported by the world model), or one skill after a version change. A failing case makes the skill ``suspect``.
* ``record_use``: an L3 use in a live episode. Success = the run was ok, its read-backs held, and the episode's
  scalar feedback did not regress; ``L3_USES_FOR_TRUSTED`` (3) successes promote admitted_L2 -> trusted. A failure in
  use makes the skill ``suspect``.
* ``recover``: a suspect skill is retested on its regression cases; if they pass it returns to the level it had
  (``status_before_suspect``); otherwise it needs repair (repair.py), and the third repair retires it.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable

from .admission import Validator, case_evidence
from .record import ADMITTED, L3_USES_FOR_TRUSTED, EvidenceItem, SkillRecord
from .static_gate import static_gate


@dataclasses.dataclass
class MaintenanceReport:
    checked: list[str]
    suspect: list[str]
    recovered: list[str]
    details: dict[str, list[str]]


def reground(library: Any, adapter: Any, *, run_id: str = "") -> MaintenanceReport:
    fp = adapter.catalogue().fingerprint()
    checked, suspect, details = [], [], {}
    for rec in library.admitted():
        fps = {c.env_fingerprint for c in rec.regression_cases if c.env_fingerprint}
        if fps and fps == {fp}:
            continue
        checked.append(rec.record_id)
        comps = {r.name: r for r in library.admitted() if r.name != rec.name}
        rep = static_gate(rec.code, rec.name, adapter, mode=rec.meta.get("gate_mode", "swm2"),
                          param_docs=rec.meta.get("v1_params") or {}, callable_skills=comps)
        bad = [r for r in rep.rejections if r.startswith(("grounding", "tools", "effects"))]
        if bad:
            details[rec.record_id] = bad
            library.set_status(rec, "suspect", "catalogue changed: " + "; ".join(bad)[:200],
                               evidence=[EvidenceItem("S", "", "fail", bad, run_id)])
            suspect.append(rec.record_id)
    return MaintenanceReport(checked, suspect, [], details)


def _touches(rec: SkillRecord, endpoints: Iterable[str] | None) -> bool:
    if endpoints is None:
        return True
    eps = set(endpoints)
    return any(e.catalogue_id in eps or e.key in eps for e in rec.effects)


def rerun(library: Any, validator: Validator, *, endpoints: Iterable[str] | None = None,
          names: Iterable[str] | None = None, reason: str = "drift", namespace: str = "swm2") -> MaintenanceReport:
    eps = list(endpoints) if endpoints is not None else None
    only = set(names) if names is not None else None
    checked, suspect, details = [], [], {}
    for rec in library.admitted():
        if (only is not None and rec.name not in only) or not _touches(rec, eps):
            continue
        checked.append(rec.record_id)
        try:
            sources = library.sources_for(rec)
        except Exception as e:  # noqa: BLE001 -- a composite whose component is no longer admitted cannot run
            details[rec.record_id] = [str(e)]
            library.set_status(rec, "suspect", f"{reason}: {e}"[:200])
            suspect.append(rec.record_id)
            continue
        fails = []
        for case in rec.regression_cases:
            r = validator.run_case(rec, case, sources, namespace=namespace)
            if r.verdict == "fail":
                fails.append(f"{case.case_id}: {'; '.join(r.reasons[:2])}")
        if fails:
            details[rec.record_id] = fails
            library.set_status(rec, "suspect", f"{reason}: regression case(s) fail: " + " | ".join(fails)[:200])
            suspect.append(rec.record_id)
    return MaintenanceReport(checked, suspect, [], details)


def record_use(library: Any, rec: SkillRecord, *, ok: bool, readbacks_hold: bool | None, episode_ok: bool | None,
               run_id: str, detail: dict[str, Any] | None = None, code: str = "", adapter: Any = None,
               smap: Any = None) -> SkillRecord:
    """One L3 use. ``readbacks_hold`` None = the use's writes had no read-back (request-equivalence only).
    SWM3: a failed use quarantines the version (``code``: the machine-readable reason, default USE_FAILED) and the
    version it had superseded, if any, is rolled back into service (``library.quarantine``)."""
    rec = library.get(rec.name, rec.version) or rec
    if rec.status not in ADMITTED:
        return rec
    success = bool(ok) and readbacks_hold is not False and episode_ok is not False
    ev = EvidenceItem("L3", "", "pass" if success else "fail",
                      [] if success else [f"use failed: ok={ok} readbacks={readbacks_hold} episode={episode_ok}"],
                      run_id, detail=dict(detail or {}))
    # audit round 2 (SK-01 / SK-02): the use is recorded in the library's run log with the digest of its broker log
    # and what was CHECKED (route, preconditions allowed, postconditions state): accept_skills and status_errors
    # read that row, not the self-asserted detail of the evidence item
    d = detail or {}
    from .admission import attest
    attest(library, rec, ev, backend=str(d.get("backend") or ""), log=d, log_digest=str(d.get("log_digest") or ""),
           detail={"route": d.get("route"), "post": d.get("post"), "ok": bool(ok),
                   "pre_allow": bool((d.get("pre_check") or {}).get("allow")),
                   "contract_digest": d.get("contract_digest"), "episode_ok": episode_ok,
                   "readbacks_hold": readbacks_hold, "instance": d.get("instance"), "episode": d.get("episode")})
    if success:
        rec.uses_ok += 1
        rec.evidence.append(ev)
        if rec.status == "admitted_L2" and rec.uses_ok >= L3_USES_FOR_TRUSTED:
            return library.set_status(rec, "trusted", f"{rec.uses_ok} successful uses")
        return library.save(rec, f"skill {rec.record_id}: L3 use ok ({rec.uses_ok})")
    rec.uses_failed += 1
    if hasattr(library, "quarantine"):
        reason = "failure in use" + (f": {code}" if code else "")
        return library.quarantine(rec, code or "USE_FAILED", reason, evidence=[ev],
                                  detail={"run_id": run_id, "failure": (detail or {}).get("failure")},
                                  adapter=adapter, smap=smap)
    return library.set_status(rec, "suspect", "failure in use", evidence=[ev])


def recover(library: Any, rec: SkillRecord, validator: Validator, *, namespace: str = "swm2") -> tuple[SkillRecord, list[str]]:
    """Retest a suspect skill; back to its previous level if every regression case passes."""
    if rec.status != "suspect":
        return rec, []
    if rec.meta.get("contract_violation"):
        # review 3: a write outside the runtime effect contract was attempted at use; re-running the cases that never
        # took that path does not clear it (a new version must be validated)
        return rec, ["suspect after a runtime effect-contract violation: not recoverable by re-running its cases"]
    try:
        sources = library.sources_for(rec)          # a composite recovers only while its components are admitted
    except Exception as e:  # noqa: BLE001
        return rec, [str(e)]
    fails = []
    evs = []
    for case in rec.regression_cases:
        r = validator.run_case(rec, case, sources, namespace=namespace)
        evs.append(case_evidence(library, rec, r, validator.run_id))
        if r.verdict != "pass":
            fails.append(f"{case.case_id}: {r.verdict} {r.reasons[:2]}")
    if not fails and rec.status_before_suspect in ADMITTED:
        # trusted needs use evidence again only if it was lost; the previous level is restored as it was
        return library.set_status(rec, rec.status_before_suspect, "regression cases pass again", evidence=evs), []
    rec.evidence += evs
    library.save(rec, f"skill {rec.record_id}: still suspect")
    return rec, fails


__all__ = ["MaintenanceReport", "reground", "rerun", "record_use", "recover"]
