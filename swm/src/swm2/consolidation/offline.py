"""Run consolidation v2 offline on a COPY of a saved system and summarize what it did.

    python -m swm2.consolidation.offline <saved system root> <output dir>

The saved system is copied to ``<output dir>/system`` (its knowledge repository with its git history, its episode
traces); the original is only read. Writes ``<output dir>/offline_report.json`` (and the run report under
``<output dir>/system/consolidation/``). No LLM, no network.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from swm2.knowledge.repository import Repository
from swm2.knowledge.view import KnowledgeView

from .api import active_set, confidence_distribution, consolidate, layer_counts
from .evidence import FAMILY_PREFIX, EvidenceStore, family_of
from .engine import Engine
from .model import CLAIM_KINDS, Claim, ConsolidationConfig, claims_of, is_abstraction, layer_of, scopes_overlap, sw_peek


def claims_conflict(a: Claim, b: Claim) -> bool:
    """Two claims give one action -- or an action and its whole family -- different outcomes."""
    if a.allows(b.outcome) or b.allows(a.outcome):
        return False
    if a.key == b.key:
        return True
    for x, y in ((a, b), (b, a)):
        if x.key.startswith(FAMILY_PREFIX) and not y.key.startswith(FAMILY_PREFIX) \
                and family_of(y.key) == x.key[len(FAMILY_PREFIX):]:
            return True
    return False


def contradictory_pairs(view: KnowledgeView, E: EvidenceStore, include_conditional: bool = False) -> list[dict[str, Any]]:
    """Pairs of served (not retired) entries whose claims conflict in overlapping scope, condition and time. A claim
    marked conditional (``meta.swm3.conditional``: holds in some episodes only) is not counted unless asked."""
    rows = []
    for i in view.ids(CLAIM_KINDS, ("hypothesis", "confirmed", "contradicted")):
        e = view.peek(i)
        if is_abstraction(e) and sw_peek(e)["abstraction"].get("type") == "varies":
            continue  # "the outcome varies" contradicts nothing
        cs = [c for c in claims_of(e, E) if include_conditional or not Engine.is_conditional(e, c)]
        if cs:
            rows.append((e, cs))
    out = []
    for n, (a, ca) in enumerate(rows):
        for b, cb in rows[n + 1:]:
            hit = next(((x, y) for x in ca for y in cb if claims_conflict(x, y)), None)
            if hit is not None and scopes_overlap(a, b):
                out.append({"a": a.id, "b": b.id, "on": f"{hit[0].key}: {hit[0].outcome} vs {hit[1].key}: {hit[1].outcome}"})
    return out


def how_resolved(pair: dict[str, Any], before: KnowledgeView, after: KnowledgeView) -> str:
    a, b = after.peek(pair["a"]), after.peek(pair["b"])
    lays = {layer_of(a), layer_of(b)}
    if "Q" in lays:
        return "quarantined"
    for e in (a, b):
        if e.status == "retired":
            why = (sw_peek(e).get("history") or {}).get("reason", "")
            return "versioned" if why == "environment_changed" else "merged" if why.startswith("duplicate") else \
                "generalized" if why == "generalized" else "retired"
    if not scopes_overlap(a, b):
        return "scoped"
    return "marked_conditional"


def run(src: str | Path, out: str | Path, cfg: ConsolidationConfig | None = None) -> dict[str, Any]:
    src, out = Path(src), Path(out)
    dst = out / "system"
    if dst.exists():
        shutil.rmtree(dst)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True)
    repo = Repository.open(dst / "knowledge")
    E = EvidenceStore.from_system(dst)
    before = repo.view_at(repo.head)
    t = max((e.t for e in E.episodes()), default=0) + 1
    pairs_before = contradictory_pairs(before, E)
    rep = consolidate(repo, E, t=t, cfg=cfg, report_dir=dst / "consolidation")
    after = repo.view_at(repo.head)
    pairs_after = contradictory_pairs(after, E)
    still = {(p["a"], p["b"]) for p in pairs_after}
    resolved: dict[str, int] = {}
    detail = []
    for p in pairs_before:
        how = "unresolved" if (p["a"], p["b"]) in still else how_resolved(p, before, after)
        resolved[how] = resolved.get(how, 0) + 1
        detail.append({**p, "resolution": how})

    def statuses(v: KnowledgeView) -> dict[str, dict[str, int]]:
        d: dict[str, dict[str, int]] = {}
        for i in v.ids(CLAIM_KINDS):
            e = v.peek(i)
            d.setdefault(e.kind, {})
            d[e.kind][e.status] = d[e.kind].get(e.status, 0) + 1
        return {k: dict(sorted(x.items())) for k, x in sorted(d.items())}

    def served(v: KnowledgeView) -> dict[str, int]:
        d: dict[str, int] = {}
        for i in v.ids(CLAIM_KINDS, ("hypothesis", "confirmed", "contradicted")):
            d[v.peek(i).kind] = d.get(v.peek(i).kind, 0) + 1
        return dict(sorted(d.items()))
    examples = []
    for i in rep["changed"]:
        b, a = before.peek(i), after.peek(i)
        if b is None or a is None or b.kind not in ("fact", "rule", "mechanism"):
            continue
        cond = {k: v for k, v in (("where", a.scope.where), ("where_not", a.scope.where_not),
                                  ("paths", a.scope.paths if a.scope.paths != b.scope.paths else None)) if v}
        if layer_of(b) != layer_of(a) or cond or a.superseded_by != b.superseded_by:
            examples.append({"id": i, "brief": b.brief, "before": {"layer": layer_of(b), "status": b.status},
                             "after": {"layer": layer_of(a), "status": a.status, "confidence": a.confidence,
                                       "condition": cond or None, "superseded_by": a.superseded_by,
                                       "superseded_by_brief": after.peek(a.superseded_by).brief if a.superseded_by else None,
                                       "why": (sw_peek(a).get("log") or [{}])[-1]}})
    summary = {
        "source": str(src), "copy": str(dst), "evidence_episodes": len(E), "run_id": rep["run_id"], "status": rep["status"],
        "errors": rep.get("errors"),
        "served_by_kind": {"before": served(before), "after": served(after)},
        "status_by_kind": {"before": statuses(before), "after": statuses(after)},
        "layers_by_kind": {"before": layer_counts(before), "after": layer_counts(after)},
        "active_entries": {"before": len(active_set(before)), "after": len(active_set(after))},
        "contradictory_pairs": {"before": len(pairs_before), "after": len(pairs_after), "resolution": dict(sorted(resolved.items())),
                                "new_after": [p for p in pairs_after if (p["a"], p["b"]) not in {(q["a"], q["b"]) for q in pairs_before}],
                                "detail": detail},
        "decisions": rep["contradictions"]["by_decision"], "decision_resolutions": rep["contradictions"]["by_resolution"],
        "confidence": confidence_distribution(after),
        "abstractions": {k: rep["abstractions"][k] for k in ("by_outcome", "promoted", "rejected_reasons", "held_reasons")},
        "abstraction_proposals": rep["abstractions"]["proposals"],
        "retention": {k: rep["retention"][k] for k in ("probes", "retained", "retention", "lost", "quarantined", "probe_stats")},
        "ops_by_type": rep["ops_by_type"], "created": rep["created"],
        "learning_targets_top": rep["learning_targets"][:10], "examples": examples,
        "unconfirmed_share_of_served": {
            "before": _share(before), "after": _share(after)},
    }
    (out / "offline_report.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    return summary


def _share(v: KnowledgeView) -> float:
    ids = v.ids(("fact", "rule", "mechanism", "example"), ("hypothesis", "confirmed", "contradicted"))
    return round(sum(1 for i in ids if v.peek(i).status != "confirmed") / len(ids), 4) if ids else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    a = ap.parse_args()
    s = run(a.src, a.out)
    print(json.dumps({k: s[k] for k in ("status", "served_by_kind", "layers_by_kind", "contradictory_pairs", "decisions",
                                        "confidence", "abstractions", "retention", "ops_by_type")}, indent=1,
                     default=str)[:6000])


if __name__ == "__main__":
    main()
