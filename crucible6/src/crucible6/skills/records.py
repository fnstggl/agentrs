"""EVALUATOR-SIDE outputs of the skill instrument (docs/SKILLS.md section 8): the append-only candidate / verified
stores and the G10 / G11 run records (crucible6.run_record v2, telemetry.writer).

    reg = SkillRegistry(root)                       # private dir (mode 0700): skill-cands.jsonl, skill-verif.jsonl
    ids = reg.add(result, checkpoint)               # every candidate -> candidates; VERIFIED ones -> verified
    w = open_skill_run(path, evaluated_run_id, ...) # run_start of a skill-evaluation record
    write_skill_stats(w, result, at_transitions, ids)
    close_skill_run(w)

`skill_stats.skills` rows (G11 nodes): skill_id, tier, level, consequence, parents (verified composites that contain
it), children, dependencies, per-skill metrics and `evidence` (registry ids and path, protocol sha256, checkpoint
sha256, world-set hashes).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from ..telemetry import schema as S
from ..telemetry.writer import RunRecordWriter, compute_block


def _jd(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def dumps(obj) -> str:
    return json.dumps(S.encode_nonfinite(json.loads(json.dumps(obj, default=_jd))), sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


class SkillRegistry:
    """Two append-only JSON-lines stores in an evaluator-private directory (refused inside a learner root). The file
    names avoid the Observatory's discovery-registry globs (*candidate*.jsonl, *verified*.jsonl): skill records are not
    discovery records."""

    def __init__(self, root, learner_roots=()):
        from ..evalx.l2.isolation import private_dir
        self.root = private_dir(root, learner_roots)
        self.cand, self.ver = self.root / "skill-cands.jsonl", self.root / "skill-verif.jsonl"

    def _append(self, path: Path, rec: dict) -> None:
        line = (dumps(rec) + "\n").encode()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)

    def add(self, result: dict, checkpoint: dict | None = None) -> dict:
        """Append every evaluated candidate of a verify_policy result; returns cid -> record id."""
        ids = {}
        ck = checkpoint or {}
        for cid, c in result["candidates"].items():
            if c["verdict"] in ("NOT_EVALUATED",):
                continue
            body = {"policy": result["label"], "cid": cid, "checkpoint_sha256": ck.get("sha256") or
                    result["policy"].get("checkpoint_sha256"), "at_agent_environment_transitions":
                    ck.get("transitions"), "protocol_sha256": result["protocol_sha256"],
                    "protocol_version": result["protocol_version"], "sets": result["sets"]}
            rid = hashlib.sha256(dumps(body).encode()).hexdigest()[:24]
            rec = dict(body, record_id=rid, time_utc=S.utc_now(), verdict=c["verdict"],
                       verdict_reasons=c["verdict_reasons"], candidate=c["candidate"], predicate=c["predicate"],
                       criteria=c["criteria"], motor=c.get("motor"), V=c.get("V"), N=c.get("N"))
            self._append(self.cand, rec)
            if c["verdict"] == "VERIFIED":
                self._append(self.ver, {k: rec[k] for k in ("record_id", "policy", "cid", "checkpoint_sha256",
                                                            "at_agent_environment_transitions", "protocol_sha256",
                                                            "time_utc", "candidate", "predicate", "sets")}
                             | {"edges": [e for e in result["edges"] if cid in (e.get("parent"), e.get("child"),
                                                                                e.get("from"), e.get("to"))]})
            ids[cid] = rid
        return ids


def skill_rows(result: dict, ids: dict, registry_path: str | None, checkpoint_sha: str | None) -> list:
    """G11 node rows of the VERIFIED skills."""
    m = result["metrics"]["per_skill"]
    rows = []
    for cid, c in result["candidates"].items():
        if c["verdict"] != "VERIFIED":
            continue
        cand = c["candidate"]
        parents = [e["parent"] for e in result["edges"] if e["kind"] == "composition" and e["child"] == cid]
        children = [e["child"] for e in result["edges"] if e["kind"] == "composition" and e["parent"] == cid]
        deps = [e["from"] for e in result["edges"] if e["kind"] == "dependency" and e["to"] == cid]
        rows.append({"skill_id": cid, "tier": cand["tier"], "level": cand["level"], "motif": cand.get("motif"),
                     "consequence": c["predicate"], "parents": parents, "children": children,
                     "dependencies": deps, **(m.get(cid) or {}),
                     "evidence": {"registry_record_id": ids.get(cid), "registry_path": registry_path,
                                  "protocol_sha256": result["protocol_sha256"], "checkpoint_sha256": checkpoint_sha,
                                  "sets": result["sets"], "edges": [e for e in result["edges"]
                                                                    if cid in (e.get("parent"), e.get("child"),
                                                                               e.get("from"), e.get("to"))]}})
    return rows


def open_skill_run(path, evaluated_run_id: str, learner: str, family: str, learner_seed, phase: str = "development",
                   experiment_id: str = "c6-sk-dev", condition: str | None = None, world_distribution=None,
                   architecture: dict | None = None, source_commit=None, worktree_dirty=None) -> RunRecordWriter:
    """A separate run record for the skill evaluation of one training run (the training run's own record ends with
    run_end and is never reopened)."""
    w = RunRecordWriter(path, f"{evaluated_run_id}/skills")
    arch = dict(architecture or {"learner": learner})
    arch.setdefault("family", family)
    w.write("run_start", architecture=arch, learner=learner, learner_seed=learner_seed,
            run_config={"run_id": f"{evaluated_run_id}/skills", "experiment_id": experiment_id,
                        "world_id": (world_distribution or {}).get("family", "unspecified"),
                        "evaluated_run_id": evaluated_run_id, "extra": {"phase": phase, "condition": condition}},
            environment={"kind": "skill verification (crucible6.skills)"}, budget_targets=[],
            experience_prior=None, not_measured=S.not_measured_block(), not_measured_status=S.NOT_MEASURED_STATUS,
            source_commit=source_commit, worktree_dirty=worktree_dirty, phase=phase,
            condition=condition or learner, experiment_id=experiment_id,
            **({"world_distribution": world_distribution} if world_distribution else {}))
    w._t0 = time.monotonic()
    return w


def write_skill_stats(w: RunRecordWriter, result: dict, at_transitions: int | None, ids: dict,
                      registry_path: str | None = None, checkpoint_sha: str | None = None) -> dict:
    m = {k: v for k, v in result["metrics"].items() if k != "per_skill" and (v is None or isinstance(v, (int, float)))}
    m["evaluation_transitions"] = result["metrics"].get("evaluation_transitions")
    rows = skill_rows(result, ids, registry_path, checkpoint_sha)
    return w.write("skill_stats", at_agent_environment_transitions=None if at_transitions is None else int(at_transitions),
                   n_validated_skills=int(result["metrics"]["n_validated_skills"]), metrics=json.loads(dumps(m)),
                   skills=json.loads(dumps(rows)), protocol_sha256=result["protocol_sha256"],
                   checkpoint_sha256=checkpoint_sha)


def close_skill_run(w: RunRecordWriter, status: str = "completed") -> None:
    exp = {k: {c: None for c in S.STEP_COUNTER_KEYS} for k in ("run", "current_world", "lifetime",
                                                                "prior_environmental")}
    exp.update(pretraining=None, worlds={})
    w.write("run_end", termination_reason="skill evaluation finished", experience=exp,
            compute=compute_block(getattr(w, "_t0", None)), status=status)
    w.close()
