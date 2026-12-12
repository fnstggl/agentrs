"""Audit of the experience store: ``audit(system_root)`` / ``python -m swm2.experience.audit <system_root>``.

Invariant: every full-score episode (score >= the repository's ``full_score``) is accounted for in exactly one way:
* **own** -- it is the origin source of exactly one positive experience entry;
* **association** -- it is a supporting source of a positive experience and an association record says so;
* **skip** -- its outcome file carries an explicit ``skip_reason``.
Anything else is a violation (unaccounted, counted twice, association without record or record without entry).
Episodes are the traces under ``<root>/episodes`` plus the raw records under ``<root>/experience/raw`` (parked
records of killed tasks are not episodes of the system; they are counted, not audited). Also reported, and also
violations: evidence of an experience that names no trace or raw record. Exit status 1 on any violation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from swm2.knowledge import Repository
from swm2.knowledge.hygiene import policy_of

from .serving import all_experiences
from .store import ExperienceFiles, read_json


def audit(system_root: str | Path, repo: Any = None) -> dict[str, Any]:
    root = Path(system_root)
    files = ExperienceFiles(root)
    repo = repo if repo is not None else Repository.open(root / "knowledge")
    full = policy_of(repo).full_score
    episodes: dict[str, dict[str, Any]] = {}
    for p in sorted((root / "episodes").glob("*.json")):
        tr = read_json(p)
        if isinstance(tr, dict) and tr.get("evidence_id"):
            episodes[str(tr["evidence_id"])] = {"score": (tr.get("feedback") or {}).get("score"), "trace": True,
                                                "raw": False, "steps": len(tr.get("transitions") or [])}
    for raw in files.raws():
        d = episodes.setdefault(raw["episode_id"], {"score": (raw.get("feedback") or {}).get("score"), "trace": False,
                                                    "steps": len(raw.get("transitions") or [])})
        d["raw"] = True
    exps = all_experiences(repo, statuses=None)
    own: dict[str, list[str]] = {}
    support: dict[str, list[str]] = {}
    unresolved = []
    for e in exps:
        for s in e.payload.get("sources", []):
            if s["episode"] not in episodes:
                unresolved.append({"experience": e.id, "evidence": s["episode"]})
            if e.payload.get("polarity") != "positive":
                continue
            (own if s.get("role") == "origin" else support).setdefault(s["episode"], []).append(e.id)
        for x in e.evidence_for + e.derived_from:
            parts = x.split(":")
            ep = ":".join(parts[:2])
            ok = ep in episodes and (len(parts) == 2 or parts[2] == "feedback"
                                     or (parts[2].isdigit() and int(parts[2]) < episodes[ep]["steps"]))
            if not ok:
                unresolved.append({"experience": e.id, "evidence": x})
    assoc = {(a["episode_id"], a["experience_id"]) for a in files.associations()}
    by_id = {e.id: e for e in exps}
    violations, counts, skips = [], {"own": 0, "association": 0, "skip": 0}, {}
    n_full = 0
    for ev, info in sorted(episodes.items()):
        if not isinstance(info["score"], (int, float)) or info["score"] < full - 1e-9:
            continue
        n_full += 1
        oc = files.outcome(ev)
        skip = (oc or {}).get("skip_reason")
        o, s = own.get(ev, []), support.get(ev, [])
        kinds = [k for k, v in (("own", o), ("association", s), ("skip", skip)) if v]
        if len(kinds) != 1 or len(o) > 1 or len(s) > 1:
            violations.append({"episode": ev, "problem": "unaccounted" if not kinds else "accounted_more_than_once",
                               "own": o, "association": s, "skip_reason": skip})
            continue
        if s and (ev, s[0]) not in assoc:
            violations.append({"episode": ev, "problem": "association_record_missing", "association": s})
            continue
        counts[kinds[0]] += 1
        if skip:
            skips[skip] = skips.get(skip, 0) + 1
    for ev, xid in sorted(assoc):
        e = by_id.get(xid)
        if e is None or ev not in [s["episode"] for s in e.payload.get("sources", [])]:
            violations.append({"episode": ev, "problem": "association_without_entry", "experience": xid})
    violations += [{"problem": "evidence_unresolved", **u} for u in unresolved]
    jobs: dict[str, int] = {}
    for j in files.jobs():
        k = f"{j.get('kind')}:{j.get('state')}"
        jobs[k] = jobs.get(k, 0) + 1
    return {"ok": not violations, "system_root": str(root), "episodes": len(episodes), "full_score_episodes": n_full,
            "accounted": counts, "skips_by_reason": skips, "violations": violations,
            "experiences": {"positive": sum(e.payload.get("polarity") == "positive" for e in exps),
                            "negative": sum(e.payload.get("polarity") == "negative" for e in exps)},
            "jobs": jobs, "held": len(files.held()),
            "parked_orphans": len(list((files.dir / "orphans").glob("*.json"))) if (files.dir / "orphans").exists() else 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system_root")
    a = ap.parse_args(argv)
    rep = audit(a.system_root)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
