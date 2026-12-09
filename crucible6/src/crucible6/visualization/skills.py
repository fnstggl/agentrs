"""Skill-instrument runs in the Observatory (R1 round 4).

WS-SK's skill instrument (crucible6.skills, evaluator-side) writes one run record per evaluated learner run, e.g.
`/workspace/crucible6-runs/sk/records/run_record-skills-<run>.jsonl` (experiment c6-sk-dev-sanity-1): run_start,
skill_stats records (validated skills, candidates, rejections, motor routines at each evaluated checkpoint) and
run_end. They MEASURE another run's checkpoints; they train nothing and evaluate no competence.

A run is a skill-instrument run when its RECORDS say so (never its name or directory): its run_config names the run
it evaluates (`evaluated_run_id`), or it holds skill_stats records and no checkpoint, evaluation or progress record.
Its evidence class is unchanged (evidence.classify: development for these runs). Skill-instrument runs form
`ObservatoryData.skills`, a separate grouping like ENGINEERING EVIDENCE: they appear where skill results belong (G10
learned skills, G11 hierarchy, the dashboard's Skill evidence section, metrics.json `skills`) and never in the main
runs, the Phase 2 discovery comparisons, the headline counts, the per-experiment versions or benchmark_curves.csv.
"""
from __future__ import annotations

TRAINING_TYPES = ("checkpoint", "evaluation", "accounting")


def is_skill_instrument(run) -> bool:
    if run.header is None:
        return False
    raw = run.header.get("raw") or {}
    rc = raw.get("run_config") if isinstance(raw.get("run_config"), dict) else {}
    if rc.get("evaluated_run_id") or raw.get("evaluated_run_id"):
        return True
    return bool(run.by_type("skill_stats")) and not any(run.by_type(t) for t in TRAINING_TYPES)


def evaluated_run(run) -> str | None:
    raw = (run.header or {}).get("raw") or {}
    rc = raw.get("run_config") if isinstance(raw.get("run_config"), dict) else {}
    return rc.get("evaluated_run_id") or raw.get("evaluated_run_id")


def runs(D) -> list:
    """Every run with skill_stats: main-dataset runs plus the skill-instrument grouping."""
    S = getattr(D, "skills", None)
    return [r for r in list(D.runs) + (list(S.runs) if S is not None else []) if r.by_type("skill_stats")]


def latest(run) -> dict | None:
    ss = run.by_type("skill_stats")
    return ss[-1] if ss else None


def verified_skills(run) -> int | None:
    s = latest(run)
    return None if s is None else s.get("n_validated_skills")


def summary(S) -> dict | None:
    """metrics.json `skills`: the skill-instrument runs, apart from the headline."""
    if S is None:
        return None
    rows = []
    for r in sorted(S.runs, key=lambda q: (q.experiment_id or "", q.run_id or "")):
        h = r.header or {}
        s = latest(r) or {}
        m = s.get("metrics") or {}
        rows.append({"run_id": r.run_id, "path": str(r.path), "experiment_id": r.experiment_id,
                     "evaluated_run_id": evaluated_run(r), "evidence_class": getattr(r, "evidence_class", None),
                     "evidence_reason": getattr(r, "evidence_reason", None), "root_kind": getattr(r, "root_kind", None),
                     "architecture": h.get("architecture"), "condition": h.get("condition"),
                     "learner_seed": h.get("learner_seed"), "phase": h.get("phase"), "status": r.status,
                     "skill_stats_records": len(r.by_type("skill_stats")),
                     "evaluated_checkpoints": [x.get("at_agent_environment_transitions")
                                               for x in r.by_type("skill_stats")],
                     "n_validated_skills_latest": s.get("n_validated_skills"),
                     **{k: m.get(k) for k in ("n_candidates", "n_rejected", "n_motor_routines", "n_inconclusive",
                                              "n_verified_explicit", "n_verified_implicit")},
                     "telemetry_ok": r.ok})
    return {"label": "skill-instrument runs (evaluator-side measurements of other runs' checkpoints; development)",
            "experiments": sorted({r.experiment_id for r in S.runs if r.experiment_id}),
            "runs": rows, "in_progress": sum(1 for r in S.runs if r.end is None),
            "verified_skills": sum(x["n_validated_skills_latest"] or 0 for x in rows),
            "runs_with_skill_stats": sum(1 for x in rows if x["skill_stats_records"])}
