"""Shared builders for the consolidation tests (controlled synthetic streams)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from swm2.consolidation import claims_of, layer_of
from swm2.consolidation.synth import Stream
from swm2.knowledge.schema import CATALOG_KINDS, Entry, Scope

XP = "swm3.experience/1"


def experience(s: Stream, name: str, keys: Sequence[str], episodes: Sequence[str], *, args: Sequence[dict] | None = None,
               polarity: str = "positive", scope: str = "shop") -> Entry:
    sig = hashlib.sha256(json.dumps([name, list(keys), polarity]).encode()).hexdigest()
    pattern = [{"key": k, "role": "write" if k.startswith(("post", "put", "patch")) else "read",
                "args": (args[i] if args else {}), "repeat": 1} for i, k in enumerate(keys)]
    e = Entry(id=f"x-exp-{sig[:16]}", kind="example", status="hypothesis", brief=f"Procedure {name}: " + " -> ".join(keys),
              scope=Scope(paths=[scope], where={"experience": [sig[:12]]}), tags=["experience", polarity],
              owner="experience", payload_type=XP, evidence_for=list(episodes), derived_from=list(episodes),
              payload={"env": "syn", "polarity": polarity, "signature": sig, "pattern": pattern,
                       "sources": [{"episode": ev, "t": i, "score": 1.0} for i, ev in enumerate(episodes)],
                       "support": len(set(episodes))})
    s._pending.append(e)
    return e


def live_ids(s: Stream, kinds: Sequence[str] = ("fact", "rule", "mechanism", "example")) -> list[str]:
    return s.repo.view.ids(kinds, ("hypothesis", "confirmed", "contradicted"))


def conflicting_live_pairs(s: Stream) -> list[tuple[str, str]]:
    """Pairs of live entries that claim different outcomes for one action in overlapping scope, condition and time
    (claims explicitly marked "holds in some episodes only" are conditional and contradict nothing)."""
    from swm2.consolidation.model import scopes_overlap
    E = s.evidence()
    v = s.repo.view
    from swm2.consolidation.engine import Engine
    rows = [(i, c) for i in live_ids(s) for c in claims_of(v.peek(i), E) if not Engine.is_conditional(v.peek(i), c)]
    out = []
    for n, (a, ca) in enumerate(rows):
        for b, cb in rows[n + 1:]:
            if a != b and ca.key == cb.key and not (ca.allows(cb.outcome) or cb.allows(ca.outcome)) \
                    and scopes_overlap(v.peek(a), v.peek(b)):
                out.append((a, b))
    return out


def layers(s: Stream) -> dict[str, str]:
    return {i: layer_of(s.repo.view.peek(i)) for i in s.repo.view.ids(("fact", "rule", "mechanism", "example"))}


def served_ids(s: Stream, query: str, scope: str = "shop", k: int = 10) -> list[str]:
    return [h.id for h in s.repo.view.search(query, scope=scope, k=k, kinds=CATALOG_KINDS)]


def ops(report: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return [o for o in report["operations"] if o["op"] == name]
