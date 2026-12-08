"""Novelty and deduplication by mechanism (directive Part III section 8; protocol section 5).

* `assess(fp, registry, learner_id)`: NEW (law not verified for the learner), DUPLICATE (law already verified: a
  rediscovery elsewhere, a rearranged or relabelled structure), with the matching discovery id;
  ``new_instance`` reports whether the instance key (the particular reaction class) is new, which never makes a new
  discovery on its own (law-level granularity, mechanism_fingerprint module docstring).
* `dedup_candidates(cands)`: candidates grouped by law key (one representative per law, evidence merged, the earliest
  first occurrence kept).
* `unique_discoveries(records, level=None)`: the deduplicated count for G01: a mechanism counts once even when it is
  verified at several levels (D1 then D3, say) and once per learner.
"""
from __future__ import annotations


def assess(fp: dict, registry, learner_id: str | None = None) -> dict:
    rows = [r for r in registry.verified() if learner_id is None or r["learner_id"] == learner_id]
    by_law = {}
    for r in rows:
        by_law.setdefault(r["mechanism_fingerprint"], []).append(r)
    hits = by_law.get(fp["law_key"], [])
    inst = {r["extension"]["fingerprint"]["instance_key"] for r in hits}
    return {"status": "DUPLICATE" if hits else "NEW", "duplicate_of": [r["discovery_id"] for r in hits],
            "new_instance": fp["instance_key"] not in inst, "law_key": fp["law_key"],
            "instance_key": fp["instance_key"]}


def dedup_candidates(cands: list) -> list:
    """One candidate per law key: the one with the earliest first occurrence (record order, then tick); the others'
    evidence is listed under ``merged`` in the representative's evidence."""
    groups = {}
    for i, c in enumerate(cands):
        groups.setdefault(c.law_key, []).append((i, c))
    out = []
    for key, items in groups.items():
        items.sort(key=lambda ic: (ic[0], ic[1].first_occurrence.get("tick", 0)))
        rep = items[0][1]
        if len(items) > 1:
            rep.evidence = dict(rep.evidence, merged=[{"label": c.label(), "first_occurrence": c.first_occurrence,
                                                       "instance_key": c.fingerprint["instance_key"]}
                                                      for _, c in items[1:]])
        out.append(rep)
    return out


def unique_discoveries(records: list, level: str | None = None, learner_id: str | None = None) -> int:
    """Distinct (learner, law) pairs among verified records (optionally at one level)."""
    keys = {(r["learner_id"], r["mechanism_fingerprint"]) for r in records
            if r["verification_status"] == "verified" and (level is None or r["discovery_level"] == level)
            and (learner_id is None or r["learner_id"] == learner_id)}
    return len(keys)
