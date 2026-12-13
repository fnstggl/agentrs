"""Regression replay after a library update (CUAWright: "Regression-replay keeps old coverage from breaking";
``skill_factory/update.py`` ``_refine`` replays the stored examples of a skill before a new version may land; MIT,
commit 35dbcf3).

What we already had: a new version replaces an old one only once admitted at least as high
(``SkillLibrary.set_status``), and ``maintain.rerun`` re-runs regression cases -- but only when the harness calls
``SkillsComponent.regress()``. What was missing, ported here: the TRIGGER. After every library update the loop makes
(a skill admitted or promoted, a new version), the regression cases of the admitted skills are replayed
(``scope="all"``), or of the skills that share an endpoint with, or compose, the changed ones
(``scope="dependents"``); a skill whose case fails becomes suspect (``maintain.rerun``). Composites are replayed
when a component changes: they share its endpoints and name it in ``uses``.
"""
from __future__ import annotations

from typing import Any, Iterable

from ..maintain import MaintenanceReport, rerun
from ..record import ADMITTED


def library_state(library: Any) -> dict[str, tuple[str, str]]:
    """record id -> (status, code digest) for every non-retired record."""
    return {r.record_id: (r.status, r.digest) for r in library.records() if r.status != "retired"}


def changed_since(before: dict[str, tuple[str, str]], library: Any) -> list[str]:
    """Record ids that are admitted now and were not admitted at that level before (new admissions, promotions,
    new versions)."""
    out = []
    for rid, (status, _dig) in library_state(library).items():
        if status in ADMITTED and before.get(rid, ("", ""))[0] != status:
            out.append(rid)
    return out


def dependents(library: Any, changed: Iterable[str]) -> list[str]:
    ch = [r for r in library.records() if r.record_id in set(changed)]
    names = {r.name for r in ch}
    keys = {e.key for r in ch for e in r.effects}
    out = set(names)
    for r in library.admitted():
        if names & set(r.uses) or keys & {e.key for e in r.effects}:
            out.add(r.name)
    return sorted(out)


def replay_after_update(library: Any, validator: Any, changed: Iterable[str], *, scope: str = "all",
                        reason: str = "regression replay after library update") -> MaintenanceReport | None:
    changed = list(changed)
    if not changed:
        return None
    names = None if scope == "all" else dependents(library, changed)
    return rerun(library, validator, names=names, reason=f"{reason} ({', '.join(changed)[:120]})")


__all__ = ["library_state", "changed_since", "dependents", "replay_after_update"]
