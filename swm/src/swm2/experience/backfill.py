"""Replay the saved episodes of a system through the experience extractor.

    python -m swm2.experience.backfill <system_root> [--dry-run] [--assume-learn] [--show N]

For every ``<system_root>/episodes/epNNNN.json`` (in order): build the raw record, enqueue, run the deterministic
extract job (no LLM, no enrichment). Idempotent: a second run changes nothing. A store written by an older
extraction version is re-extracted first (``ExperiencePipeline.reextract``: its experiences become tombstones and
every episode is extracted again by this version). Older trace formats are accepted (``raw_from_trace`` needs only
``evidence_id`` / ``episode``, ``transitions`` and ``feedback``); a trace it cannot read is reported under
``unreadable_traces`` and makes the run fail. When the knowledge repository
gained commits, ``ckpt/state.json`` is updated to the new head (atomically), because ``SWMv2.load`` moves the
repository back to the checkpointed head. ``--dry-run`` does the same on a temporary copy of the system and
deletes it, so the report is exact and the system is untouched. Do not run it on a system another process is using.

Frozen probe runs (``SWMv2.step(learn=False)``) are never learned from. Whether an episode was one is taken, in this
order, from: the trace's ``learn`` field (traces written since the field exists); the raw record the live system
wrote for the episode (``learn: false`` marks a probe run; the record is kept as it is); otherwise it is NOT KNOWN.
An episode of unknown status is not recorded and not extracted -- unless ``--assume-learn`` says that every such
episode was a learning run. The report lists what was decided (``learn``: counts per source, the episodes left out,
whether the assumption was made); episodes left out show up in the audit as ``job_missing`` when they are full-score.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from swm2.knowledge import Repository

from .audit import audit
from .extract import VERSION
from .pipeline import ExperiencePipeline, raw_from_trace, trace_learn
from .serving import all_experiences, render
from .store import atomic_write_json, read_json


def slot_sources(exps: list[Any]) -> dict[str, Any]:
    """Where the slots of the stored (non-retired) experiences get their values from."""
    by: dict[str, int] = {}
    for e in exps:
        if e.status == "retired":
            continue
        for d in (e.payload.get("slots") or {}).values():
            k = "step" if isinstance(d.get("from"), dict) else str(d.get("from"))
            by[k] = by.get(k, 0) + 1
    n = sum(by.values())
    return {"slots": n, "by_source": dict(sorted(by.items())),
            "agent_share": round(by.get("agent", 0) / n, 4) if n else 0.0}


def decision_summary(exps: list[Any], outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    """Decision groups and states of the served positive experiences, and the contrast records created from
    lower-score episodes (how many of them were ``failed_no_errors`` skips before)."""
    served = [e for e in exps if e.status in ("hypothesis", "confirmed") and e.payload.get("polarity") == "positive"]
    states: dict[str, int] = {}
    groups: dict[str, list[Any]] = {}
    for e in served:
        st = str(e.payload.get("decision_state") or "n/a")
        states[st] = states.get(st, 0) + 1
        g = str((e.payload.get("decision") or {}).get("group") or "")
        if g:
            groups.setdefault(g, []).append(e)
    cases: dict[str, int] = {}
    for oc in outcomes:
        g = str((oc.get("decision") or {}).get("group") or "") if isinstance(oc.get("decision"), dict) else ""
        if g:
            cases[g] = cases.get(g, 0) + 1
    contrast = [oc for oc in outcomes if any(r.get("outcome") == "contrast" for r in oc.get("results", []))]
    return {"groups_with_a_served_experience": len(groups),
            "groups_with_alternative_writes": sum(len(es) >= 2 for es in groups.values()),
            "groups_with_a_contrast_or_alternative": sum(
                any(r.get("label") != "support" for e in es for r in e.payload.get("decision_evidence") or [])
                for es in groups.values()),
            "episodes_in_those_groups": sum(cases.get(g, 0) for g in groups),
            "states": dict(sorted(states.items())),
            "conditioned": states.get("conditioned", 0), "ambiguous": states.get("ambiguous", 0),
            "conditional_unknown": states.get("conditional_unknown", 0),
            "contrast_episodes": len(contrast),
            "contrast_episodes_previously_skipped_failed_no_errors": sum(
                oc.get("skip_cleared") == "failed_no_errors" for oc in contrast),
            "contrast_records": sum(str(r.get("label", "")).startswith("contrast") for e in served
                                    for r in e.payload.get("decision_evidence") or [])}


def backfill(system_root: str | Path, *, dry_run: bool = False, assume_learn: bool = False) -> dict[str, Any]:
    root = Path(system_root)
    if not (root / "episodes").is_dir() or not (root / "knowledge" / "repo.json").exists():
        raise FileNotFoundError(f"{root} is not a saved SWMv2 system (episodes/ and knowledge/ expected)")
    if dry_run:
        tmp = Path(tempfile.mkdtemp(prefix="swm3-backfill-"))
        try:
            shutil.copytree(root, tmp / "system", symlinks=True)
            rep = backfill(tmp / "system", assume_learn=assume_learn)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rep.update(dry_run=True, system_root=str(root))
        rep["audit"]["system_root"] = str(root)
        return rep
    repo = Repository.open(root / "knowledge")
    head0 = repo.head
    xp = ExperiencePipeline(root, repo, known=lambda ev: True)
    before = {e.id for e in all_experiences(repo, statuses=None)}
    episodes, eligible, recorded = 0, 0, 0
    unreadable = []
    learn_rep: dict[str, Any] = {"from_trace": 0, "from_raw_record": 0, "assumed_learning_run": 0, "frozen": 0,
                                 "assume_learn": bool(assume_learn), "unknown_not_extracted": []}
    full = float(repo.config.get("full_score", 1.0))
    for p in sorted((root / "episodes").glob("*.json")):
        tr = read_json(p)
        if not isinstance(tr, dict) or not (tr.get("evidence_id") or tr.get("episode")):
            unreadable.append(p.name)
            continue
        ev = str(tr.get("evidence_id") or tr.get("episode"))
        learn = trace_learn(tr)
        cur = xp.files.raw(ev)
        if learn is not None:
            learn_rep["from_trace"] += 1
            learn = learn and not (cur is not None and cur.get("learn") is False)  # a frozen record stays frozen
        elif cur is not None:  # recorded by the live system: its own marker is the truth
            learn_rep["from_raw_record"] += 1
            learn = cur.get("learn") is not False
        elif assume_learn:
            learn_rep["assumed_learning_run"] += 1
            learn = True
        else:
            learn_rep["unknown_not_extracted"].append(ev)
            episodes += 1
            continue
        learn_rep["frozen"] += not learn
        try:
            raw = raw_from_trace(tr, learn=learn)
        except Exception as ex:  # noqa: BLE001 -- one unreadable trace must not stop the replay; it is reported
            unreadable.append(f"{p.name}: {type(ex).__name__}: {ex}"[:200])
            continue
        episodes += 1
        eligible += learn and float((tr.get("feedback") or {}).get("score") or 0.0) >= full - 1e-9
        recorded += not xp.record(raw)["duplicate"]
    reextracted = xp.reextract()
    drained = xp.drain(("extract",))
    ckpt = None
    if repo.head != head0:
        sp = root / "ckpt" / "state.json"
        st = read_json(sp)
        if isinstance(st, dict):
            st.update(repo_head=repo.head, repo_tree=repo.tree_id())
            atomic_write_json(sp, st)
            ckpt = {"repo_head_before": head0, "repo_head": repo.head}
    exps = all_experiences(repo, statuses=None)
    outcomes = xp.files.outcomes()
    skips: dict[str, int] = {}
    res: dict[str, int] = {}
    for oc in outcomes:
        if oc.get("skip_reason"):
            k = f"{oc['polarity']}:{oc['skip_reason']}"
            skips[k] = skips.get(k, 0) + 1
        for r in oc.get("results", []):
            k = f"{r['polarity']}:{r['outcome']}"
            res[k] = res.get(k, 0) + 1
    jobs = xp.files.jobs()
    return {"dry_run": False, "system_root": str(root), "episodes": episodes, "eligible_success_episodes": eligible,
            "unreadable_traces": unreadable, "learn": learn_rep, "reextracted": reextracted,
            "extraction_version": VERSION,
            "raw_records_written": recorded, "jobs_done_this_run": len(drained["done"]),
            "jobs_failed": [{"episode": j["episode_id"], "reason": j["reason"]} for j in jobs if j["state"] == "failed"],
            "experiences_created_this_run": len({e.id for e in exps} - before),
            "experiences": {"positive": sum(e.payload["polarity"] == "positive" for e in exps),
                            "negative": sum(e.payload["polarity"] == "negative" for e in exps)},
            "results_by_polarity_outcome": dict(sorted(res.items())),
            "slot_sources": slot_sources(exps), "decision": decision_summary(exps, outcomes),
            "associations": len(xp.files.associations()), "negatives_held": len(xp.files.held()),
            "skips_by_reason": dict(sorted(skips.items())), "checkpoint_updated": ckpt, "audit": audit(root, repo)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system_root")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assume-learn", action="store_true",
                    help="treat an episode whose trace has no learn flag and that has no raw record as a learning "
                         "run (default: such an episode is left out and reported)")
    ap.add_argument("--show", type=int, default=0, help="print N rendered experiences (not with --dry-run)")
    a = ap.parse_args(argv)
    rep = backfill(a.system_root, dry_run=a.dry_run, assume_learn=a.assume_learn)
    print(json.dumps(rep, indent=1, sort_keys=True))
    if a.show and not a.dry_run:
        repo = Repository.open(Path(a.system_root) / "knowledge")
        for e in all_experiences(repo)[: a.show]:
            print(f"\n--- {e.id} [{e.status}] {e.brief}\n{render(e.payload, 500)}")
    return 0 if rep["audit"]["ok"] and not rep["jobs_failed"] and not rep["unreadable_traces"] else 1


if __name__ == "__main__":
    sys.exit(main())
