"""Regression gate: what previously successful episodes needed must stay retrievable.

A *probe* is derived from one past full-score episode and one entry that was served to it:
  * query  = the episode's instruction (the text the push catalog was retrieved with), scope = the episode's scope;
  * needed = an entry id that was served in that episode (the trace's ``knowledge.package.catalog_ids`` and pulled
    ids; when a trace records none, the top ``retention_k`` of a search on the pre-run state) **and** whose content
    was consistent with what the episode then did: one of the entry's claims was exercised in the episode with the
    claimed outcome, and none of its claims was violated there. Entries without a machine-checkable claim cannot be
    judged and give no probe (counted as ``unjudged``).
Only probes whose needed entry is in the top ``retention_k`` of the pre-run state are kept (the gate is about
regressions caused by this run).

A probe is *retained* in a candidate state when the needed entry, or what now stands for it -- the end of its
``superseded_by`` chain, or a parent abstraction of that (``links.parent``) -- is in the top ``retention_k`` of the
same search (over the kinds the push catalog serves: fact, rule, mechanism, skill, example). A needed entry that
the run put in quarantine is listed separately (``quarantined``) but is NOT retained: ``retention`` = retained /
probes counts it as lost.

What the gate can and cannot see (audit round 2, S1):
  * Coverage is partial. Only entries with a machine-checkable claim that a full-score episode was served and that
    held in that episode give a probe; on the two saved real stores 58-76% of the live entries have none
    (``report["retention"]["coverage"]``). For an entry without a probe the gate knows nothing, so the engine's
    gate FAILS CLOSED: a merge / supersession that takes such an entry out of serving needs a structural proof that
    nothing is lost (``Engine.gate``), and every such change is counted in ``retention.unprobed_changes``.
  * Per operation: a change that would lose a probe is not made (merge, supersession, version, and quarantine --
    an entry a past success needed stays served, marked contested).
  * Per run: if the retention of the probed items still ends below ``ConsolidationConfig.min_retention`` (0.95),
    the run aborts and commits nothing (``api.consolidate``, status ``aborted_retention``).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Iterable, Sequence

from swm2.knowledge.schema import CATALOG_KINDS, Entry
from swm2.knowledge.view import KnowledgeView

from .evidence import EvidenceStore, key_matches
from .model import Claim, ConsolidationConfig, layer_of


@dataclasses.dataclass(frozen=True)
class Probe:
    episode: str
    query: str
    scope: str
    need: str


def consistent_with(claims: Sequence[Claim], ep: Any) -> bool | None:
    """True: a claim was exercised with its outcome and none was violated; False: one was violated; None: the
    episode did not touch any of the claims (or there is no claim)."""
    used = False
    for c in claims:
        outs = [o.outcome for o in ep.observations if key_matches(c.key, o.key)]
        if not outs:
            continue
        if not any(c.allows(x) for x in outs):
            return False
        used = True
    return True if used else None


def _top(view: KnowledgeView, p: Probe, k: int) -> list[str]:
    return [h.id for h in view.search(p.query, scope=p.scope, k=k, kinds=CATALOG_KINDS)]


def build_probes(E: EvidenceStore, view: KnowledgeView, cfg: ConsolidationConfig,
                 claims_fn: Callable[[Entry], Sequence[Claim]], full_score: float = 1.0) -> tuple[list[Probe], dict]:
    probes: list[Probe] = []
    stats = {"successful_episodes": 0, "served": 0, "unjudged": 0, "inconsistent": 0, "not_retrievable_before": 0,
             "fallback_served": 0}
    cache: dict[tuple[str, str], list[str]] = {}
    for ep in reversed(E.episodes()):
        if ep.score is None or ep.score < full_score - 1e-9 or not ep.instruction.strip():
            continue
        stats["successful_episodes"] += 1
        key = (ep.instruction, ep.scope)
        if key not in cache:
            cache[key] = [h.id for h in view.search(ep.instruction, scope=ep.scope, k=cfg.retention_k,
                                                    kinds=CATALOG_KINDS)]
        served = ep.served
        if not served:
            served = cache[key]
            stats["fallback_served"] += 1
        for i in served:
            e = view.peek(i)
            if e is None:
                continue
            stats["served"] += 1
            ok = consistent_with(claims_fn(e), ep)
            if ok is None:
                stats["unjudged"] += 1
                continue
            if not ok:
                stats["inconsistent"] += 1
                continue
            if i not in cache[key]:
                stats["not_retrievable_before"] += 1
                continue
            p = Probe(ep.id, ep.instruction, ep.scope, i)
            if p not in probes:
                probes.append(p)
        if len(probes) >= cfg.max_probes:
            break
    stats["probes"] = len(probes)
    return probes, stats


def stand_ins(view: KnowledgeView, need: str) -> list[str]:
    out = [need]
    cur = view.resolve(need)
    if cur not in out:
        out.append(cur)
    frontier, depth = [cur], 0
    while frontier and depth < 4:
        nxt = []
        for i in frontier:
            e = view.peek(i)
            for p in (e.link("parent") if e is not None else []):
                r = view.resolve(p)
                if r not in out:
                    out.append(r)
                    nxt.append(r)
        frontier, depth = nxt, depth + 1
    return out


def check(view: KnowledgeView, probes: Iterable[Probe], cfg: ConsolidationConfig) -> dict[str, Any]:
    """Retention of ``probes`` in ``view``: {"probes", "retained", "lost": [...], "quarantined": [...]}."""
    lost, quarantined, n, kept = [], [], 0, 0
    tops: dict[tuple[str, str], list[str]] = {}
    for p in probes:
        n += 1
        key = (p.query, p.scope)
        if key not in tops:
            tops[key] = _top(view, p, cfg.retention_k)
        alts = stand_ins(view, p.need)
        if any(a in tops[key] for a in alts):
            kept += 1
            continue
        e = view.peek(view.resolve(p.need))
        row = {"episode": p.episode, "need": p.need, "stands_for": alts[1:], "scope": p.scope}
        if e is not None and layer_of(e) == "Q":
            quarantined.append(row)
        else:
            # "replaced": what stands for the needed entry is not retrieved; "displaced": the entry itself is
            # still served knowledge but other entries now rank above it at this k
            row["cause"] = "displaced" if (len(alts) == 1 and e is not None and e.status != "retired") else "replaced"
            lost.append(row)
    return {"probes": n, "retained": kept, "lost": lost, "quarantined": quarantined,
            "lost_replaced": sum(1 for x in lost if x["cause"] == "replaced"),
            "lost_displaced": sum(1 for x in lost if x["cause"] == "displaced"),
            "retention": round(kept / n, 4) if n else 1.0}
