"""The Observatory's ENGINEERING EVIDENCE grouping (R1 round 2).

Engineering runs (evidence.classify: a declared class or label, phase test, or an experiment id that marks a demo),
their registry stores and Universe epoch statistics are drawn here and only here: G03, G04, G06 and G07 from
continual-learning streams and their analysis records (WS-CL), and G15 from Universe epoch statistics (WS-PERSIST
Mode B). Every figure is relabelled ENG-<gid>, written to engineering_<file>, titled and captioned as engineering
evidence and carries the record field each run's class came from. None of it enters the Phase 2 discovery
comparisons, the main figures or the headline counts.
"""
from __future__ import annotations

from . import figures as G
from .figspec import STATUS_ENGINEERING, STATUS_IN_PROGRESS, STATUS_MEASURED

ENG_FIGURES = ("G03", "G04", "G06", "G07", "G15")
LABEL = "ENGINEERING EVIDENCE (mechanics only; not learning evidence)"


def class_reasons(E) -> list:
    out = {f"{r.experiment_id}: {r.evidence_reason}" for r in E.runs}
    out |= {f"{u.get('experiment_id') or u['path']}: {u.get('evidence_reason')}" for u in E.universes}
    return sorted(out)


def build_engineering(E) -> list:
    if E is None:
        return []
    figs = []
    running = [r for r in E.runs if r.header is not None and r.end is None]
    for gid in ENG_FIGURES:
        f = G.BUILDERS[gid](E)
        for p in f.panels:
            if not p.empty and p.status in (STATUS_MEASURED, STATUS_IN_PROGRESS):
                p.status = STATUS_ENGINEERING
        if any(not p.empty and p.status == STATUS_ENGINEERING for p in f.panels):
            f.status = STATUS_ENGINEERING
        f.gid, f.filename, f.title = f"ENG-{gid}", f"engineering_{f.filename}", f"{f.title} [{LABEL}]"
        f.caption = dict(f.caption, phase=f"ENGINEERING EVIDENCE; {f.caption.get('phase') or 'development'}")
        f.notes = ([f"{LABEL}. Never part of the Phase 2 discovery comparisons or the headline counts. Evidence class "
                    f"from the records: " + "; ".join(class_reasons(E))]
                   + ([f"{len(running)} engineering run(s) still running; values are interim."] if running else [])
                   + f.notes)
        figs.append(f)
    return figs


def summary(E) -> dict | None:
    """The engineering block of metrics.json: runs, universes and registry counts, apart from the headline."""
    if E is None:
        return None
    runs = []
    for r in E.runs:
        h = r.header or {}
        runs.append({"run_id": r.run_id, "path": str(r.path), "experiment_id": r.experiment_id,
                     "evidence_class": getattr(r, "evidence_class", None),
                     "evidence_reason": getattr(r, "evidence_reason", None), "root_kind": getattr(r, "root_kind", None),
                     "architecture": h.get("architecture"), "condition": h.get("condition"),
                     "learner_seed": h.get("learner_seed"), "phase": h.get("phase"), "status": r.status,
                     "counters": r.latest_counters(), "n_records": len(r.records),
                     "n_evaluations": len(r.by_type("evaluation")), "telemetry_ok": r.ok})
    return {"label": LABEL, "experiments": sorted({r.experiment_id for r in E.runs if r.experiment_id}),
            "runs": runs, "in_progress": sum(1 for r in E.runs if r.end is None),
            "universes": [{k: u.get(k) for k in ("path", "run_id", "experiment_id", "universe", "condition", "epochs",
                                                 "evidence_reason", "root_kind", "invalid_lines", "torn")}
                          for u in E.universes],
            "verified_discoveries": len(E.verified_discoveries), "unverified_candidates": len(E.open_candidates),
            "registry_stores": E.candidates.paths + E.verified.paths}
