"""Stage 11, composition (diagnosis §4.2 stage 11; ARCHITECTURE_V2 §6.6).

A composite calls admitted skills by name. Its effects are the union of its own and its components' (the static
gate adds the components' effects, marked ``via``), so the broker grants exactly that union and nested calls go
through the same broker (they run in the same sandboxed interpreter). Admitting a composite re-runs every
component's regression cases first (``revalidate_components``): a component that no longer passes blocks the
composite.
"""
from __future__ import annotations

from typing import Any

from .record import Effect, SkillRecord


def components(library: Any, rec: SkillRecord) -> list[SkillRecord]:
    """Current admitted versions of every skill ``rec`` composes (transitively)."""
    out: dict[str, SkillRecord] = {}
    todo = list(rec.uses)
    while todo:
        n = todo.pop()
        if n in out or n == rec.name:
            continue
        c = library.current(n)
        if c is None or not c.admitted:
            raise ValueError(f"{rec.name} composes {n!r}, which is not admitted")
        out[n] = c
        todo.extend(c.uses)
    return list(out.values())


def union_effects(rec: SkillRecord, comps: list[SkillRecord]) -> list[Effect]:
    keys = {e.key for e in rec.effects}
    out = list(rec.effects)
    for c in comps:
        for e in c.effects:
            if e.key not in keys:
                keys.add(e.key)
                out.append(Effect(**{**e.__dict__, "via": e.via or c.name}))
    return out


def revalidate_components(library: Any, rec: SkillRecord, validator: Any, *, namespace: str = "swm2",
                          reference_traces: dict[str, Any] | None = None) -> list[str]:
    """Re-run the regression cases of every component; returns failure reasons (empty = all pass)."""
    out = []
    refs = reference_traces or {}
    for c in components(library, rec):
        for case in [x for x in c.regression_cases if x.level in ("L1", "L2")]:
            r = validator.run_case(c, case, library.sources_for(c), namespace=namespace,
                                   reference_trace=refs.get(case.instance_ref))
            if r.verdict == "fail":
                out.append(f"component {c.name} fails its regression case {case.case_id}: {r.reasons[:2]}")
    return out


__all__ = ["components", "union_effects", "revalidate_components"]
