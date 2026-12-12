"""Entry points: ``consolidate`` (one run = one transaction = one commit + one report), ``rollback``, ``as_of``,
``restore_entry``, and the hook the system's L3 calls when ``SWMConfig.consolidation_v2`` is on."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from swm2.knowledge.docket import promote_deferred
from swm2.knowledge.repository import Repository
from swm2.knowledge.schema import Entry, ValidationError, entry_to_files, is_within, norm_path
from swm2.knowledge.view import KnowledgeView

from .engine import Engine, Proposer, ranked_targets
from .evidence import EvidenceStore
from .model import (CLAIM_KINDS, ConsolidationConfig, env_disabled, explicit_claims, layer_of, restore, sw, sw_peek)
from .retention import check

AUTHOR = "learner/L3v2"
REPORT_FORMAT = "swm3.consolidation.report/1"
_BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.55), (0.55, 0.7), (0.7, 0.85), (0.85, 1.01))


def report_dir_of(repo: Repository, report_dir: str | Path | None = None) -> Path:
    return Path(report_dir) if report_dir is not None else repo.root.parent / "consolidation"


def layer_counts(view: KnowledgeView) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for i in view.ids():
        e = view.peek(i)
        if e.kind in CLAIM_KINDS:
            d = out.setdefault(e.kind, {})
            lay = layer_of(e)
            d[lay] = d.get(lay, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def active_set(view: KnowledgeView) -> dict[str, str]:
    """id -> digest of the entry's files, for every entry that is not retired (the served state, exactly)."""
    out = {}
    for i in view.ids():
        e = view.peek(i)
        if e.status != "retired":
            md, pj = entry_to_files(e)
            out[i] = hashlib.sha256((md + "\0" + (pj or "")).encode()).hexdigest()
    return out


def confidence_distribution(view: KnowledgeView) -> dict[str, Any]:
    vals = [(e.confidence, layer_of(e)) for e in (view.peek(i) for i in view.ids(CLAIM_KINDS))
            if e.confidence is not None and layer_of(e) in ("A", "H", "Q")]
    hist = {f"{lo:.2f}-{min(hi, 1.0):.2f}": sum(1 for v, _ in vals if lo <= v < hi) for lo, hi in _BINS}
    by_layer = {}
    for lay in ("A", "H", "Q"):
        xs = sorted(v for v, l_ in vals if l_ == lay)
        if xs:
            by_layer[lay] = {"n": len(xs), "min": xs[0], "median": xs[len(xs) // 2], "max": xs[-1],
                             "mean": round(sum(xs) / len(xs), 4)}
    return {"n": len(vals), "histogram": hist, "by_layer": by_layer}


def _next_run_id(d: Path, head: str) -> str:
    n = len(list(d.glob("run_*.json"))) + 1 if d.is_dir() else 1
    return f"cv2-{n:04d}-{head[:8]}"


def consolidate(repo: Repository, E: EvidenceStore, *, t: int | None, cfg: ConsolidationConfig | None = None,
                report_dir: str | Path | None = None, proposer: Proposer | None = None,
                extra_against: Mapping[str, Sequence[str]] | None = None, author: str = AUTHOR,
                write_report: bool = True) -> dict[str, Any]:
    """Run consolidation v2 on ``repo`` against the evidence ``E`` as ONE transaction (one commit). Returns the
    machine-readable run report (also written to ``<report_dir>/run_<run_id>.json``; default report_dir:
    ``<repo.root>/../consolidation``). ``rollback(repo, report["run_id"])`` undoes it.

    ``proposer``: optional wording proposer (e.g. an LLM wrapper). It receives the draft of each new abstraction
    and may return ``{"brief": ...}``; it never takes part in a decision. ``extra_against``: contradicting evidence
    the caller knows of (entry id -> evidence ids), e.g. mechanisms whose world-model hypothesis was refuted."""
    cfg = cfg or ConsolidationConfig()
    d = report_dir_of(repo, report_dir)
    repo.refresh()
    head_before = repo.head
    run_id = _next_run_id(d, head_before)
    before = repo.view_at(head_before)
    eng = Engine(before, E, cfg, t=t, run=run_id, proposer=proposer, extra_against=extra_against)
    eng.run()
    changed = eng.changed()
    after_view = eng.view()
    retention = check(after_view, eng.probes, cfg)
    retention["probe_stats"] = eng.probe_stats
    retention["gate"] = "off" if cfg.off("retention_gate") else "on"
    served: dict[str, int] = {}
    for ep in E.episodes():
        for i in ep.served:
            served[i] = served.get(i, 0) + 1
    report: dict[str, Any] = {
        "format": REPORT_FORMAT, "run_id": run_id, "t": t, "head_before": head_before, "commit": None,
        "status": "no_change", "config": cfg.as_dict(), "evidence": {"episodes": len(E), "source": E.source,
                                                                    "source_digest": E.source_digest},
        "operations": eng.ops, "counts": {"before": layer_counts(before), "after": layer_counts(after_view)},
        "active": {"before": len(active_set(before)), "after": len(active_set(after_view))},
        "contradictions": {"decisions": eng.contradictions, "by_resolution": _tally(eng.contradictions, "resolution"),
                           "by_decision": _tally(eng.contradictions, "decision")},
        "abstractions": {"proposals": eng.abstractions, "by_outcome": _tally(eng.abstractions, "outcome"),
                         "promoted": sum(1 for a in eng.abstractions if a.get("promoted")),
                         "rejected_reasons": _tally([a for a in eng.abstractions if a.get("outcome") == "rejected"],
                                                    "reason"),
                         "held_reasons": _tally([a for a in eng.abstractions if a.get("outcome") == "held"], "reason")},
        "confidence": confidence_distribution(after_view), "retention": retention,
        "revalidate": eng.revalidate, "learning_targets": ranked_targets(eng.targets, served)[:60],
        "changed": sorted(changed), "created": sorted(eng.created), "briefings": sorted(eng.briefings),
        "ops_by_type": _tally(eng.ops, "op"),
    }
    if changed or eng.briefings:
        try:
            with repo.transaction(f"consolidation v2 run {run_id} at t={t}", t=t, author=author) as tx:
                for i, e in changed.items():
                    tx.put(e)
                for sc, text in sorted(eng.briefings.items()):
                    tx.set_briefing(sc, text)
                promoted = promote_deferred(tx)
                if promoted:
                    report["operations"].append({"op": "promote_deferred", "ids": promoted})
                tx.note(consolidation_v2=run_id, head_before=head_before, ops=report["ops_by_type"])
            report["commit"] = tx.result.snapshot_id if tx.result else None
            report["status"] = "committed" if report["commit"] else "no_change"
        except ValidationError as exc:
            report["status"] = "failed_validation"
            report["errors"] = exc.errors[:50]
    report["head_after"] = repo.head
    if write_report:
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"run_{run_id}.json"
        path.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
        report["path"] = str(path)
    return report


def _tally(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        k = str(r.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def load_report(repo: Repository, run_id: str, report_dir: str | Path | None = None) -> dict[str, Any]:
    return json.loads((report_dir_of(repo, report_dir) / f"run_{run_id}.json").read_text())


def rollback(repo: Repository, run_id: str, *, report_dir: str | Path | None = None) -> dict[str, Any]:
    """Undo consolidation run ``run_id``.

    * The run's commit is still HEAD: the repository is restored to the commit before it (a restore commit whose
      tree equals the pre-run tree -- entries, payloads and briefings are byte-identical to before the run).
    * Other commits came after it: a targeted revert in one transaction. Every entry the run changed goes back to
      its pre-run content, every entry the run created is retired (``meta.swm3.rolled_back``; nothing is ever
      deleted), briefings the run wrote go back -- each only if nothing changed it since; what was changed since
      is left alone and listed under ``conflicts``.
    Nothing happens when the run made no commit."""
    if "rollback" in env_disabled():
        return {"run_id": run_id, "mode": "disabled"}
    rep = load_report(repo, run_id, report_dir)
    out: dict[str, Any] = {"run_id": run_id, "mode": "none", "conflicts": [], "restored": [], "retired": []}
    commit, head_before = rep.get("commit"), rep["head_before"]
    if not commit:
        return out
    repo.refresh()
    if repo.head == commit:
        repo.restore(head_before, message=f"rollback consolidation v2 run {run_id}", mode="commit")
        out.update(mode="restore", head=repo.head)
    else:
        b, a = repo.view_at(head_before), repo.view_at(commit)
        diff = repo.diff(head_before, commit)
        with repo.transaction(f"rollback consolidation v2 run {run_id} (targeted)", author="system:restore") as tx:
            for i in diff["modified"]:
                if tx.get(i).to_dict() == a.get(i).to_dict():
                    tx.put(b.get(i))
                    out["restored"].append(i)
                else:
                    out["conflicts"].append(i)
            for i in diff["added"]:
                cur = tx.get(i)
                if cur.to_dict() != a.get(i).to_dict():
                    out["conflicts"].append(i)
                    continue
                if cur.kind == "question" and cur.question is not None and cur.question.state in ("open", "deferred"):
                    cur.question.state = "dropped"
                cur.status = "retired"
                cur.superseded_by = None
                sw(cur)["rolled_back"] = {"run": run_id}
                sw(cur).pop("quarantine", None)
                tx.put(cur)
                out["retired"].append(i)
            for sc in sorted(set(a.briefings()) | set(b.briefings())):
                if a.briefing(sc) != b.briefing(sc) and tx.base.briefing(sc) == a.briefing(sc):
                    tx.set_briefing(sc, b.briefing(sc))
        out.update(mode="revert", head=repo.head)
    d = report_dir_of(repo, report_dir)
    (d / f"rollback_{run_id}.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def restore_entry(repo: Repository, entry_id: str, *, reason: str = "manual", t: int | None = None) -> Entry:
    """Take one entry out of quarantine by hand (back to H). Raises if it is not quarantined."""
    with repo.transaction(f"restore {entry_id} from quarantine", t=t, author=AUTHOR) as tx:
        e = tx.get(entry_id)
        if layer_of(e) != "Q":
            raise ValidationError([f"[{entry_id}] is not quarantined"])
        restore(e, "manual", reason)
        tx.put(e)
    return repo.get(entry_id)


def quarantined(view: KnowledgeView) -> list[str]:
    return [i for i in view.ids() if layer_of(view.peek(i)) == "Q"]


def as_of(view: KnowledgeView, t: int, *, key: str | None = None, scope: str = "", query: str | None = None,
          k: int = 10) -> list[Entry]:
    """What held at tick ``t``: the entries (current ones and closed versions; never quarantined ones) whose
    validity window [valid_from_t or first_seen_t, valid_to_t) contains ``t``. Filter by the claim's action ``key``,
    by ``scope`` and / or by a text ``query`` (ranked search over all statuses)."""
    q = norm_path(scope)
    ids = [h.id for h in view.search(query, scope=q, k=10 ** 6, statuses=None)] if query else view.ids(CLAIM_KINDS)
    out = []
    for i in ids:
        e = view.peek(i)
        if e.kind not in CLAIM_KINDS or layer_of(e) in ("Q", "retired"):
            continue
        hist = sw_peek(e).get("history") or {}
        if e.status == "retired" and hist.get("reason") != "environment_changed":
            continue  # merged duplicates and subsumed members are not versions
        lo = e.valid_from_t if e.valid_from_t is not None else e.first_seen_t
        if (lo is not None and t < lo) or (e.valid_to_t is not None and t >= e.valid_to_t):
            continue
        if key is not None and not any(c.key == key for c in explicit_claims(e)) \
                and not any(c.get("key") == key for c in (sw_peek(e).get("stats") or {}).get("claims") or []):
            continue
        if q and e.scope.paths and not any(is_within(q, p) or is_within(p, q) for p in e.scope.paths):
            continue
        out.append(view.get(i))
    return out[:k]


# ================================================================================================ system hook
def system_knowledge_pass(swm: Any, cfg: ConsolidationConfig | None = None, proposer: Proposer | None = None):
    """The knowledge pass ``Consolidator.run`` calls instead of the lexical L3 pass when
    ``SWMConfig.consolidation_v2`` is on: returns ``(commit, ops, report)``."""
    def knowledge_pass(repo: Repository, wm: Any, t: int | None):
        extra: dict[str, list[str]] = {}
        for e in repo.view.entries(statuses=("hypothesis", "confirmed")):
            hid = (e.meta or {}).get("wm_hypothesis")
            if hid and hid in wm.hyps and wm.hyps[hid].status in ("refuted", "retired"):
                cx = wm.store.ids(wm.stats[hid].A & ~wm.stats[hid].C, 5)
                if cx:
                    extra[e.id] = list(cx)
        E = EvidenceStore.from_system(swm.root)
        rep = consolidate(repo, E, t=t, cfg=cfg, report_dir=Path(swm.root) / "consolidation", proposer=proposer,
                          extra_against=extra)
        ops = [{"op": "consolidation_v2", "run_id": rep["run_id"], "status": rep["status"], "report": rep.get("path"),
                "ops_by_type": rep["ops_by_type"], "retention": {k: rep["retention"][k] for k in ("probes", "retained")}}]
        return rep["commit"], ops, {"run_id": rep["run_id"], "status": rep["status"], "report": rep.get("path"),
                                    "counts": rep["counts"], "retention": rep["retention"]["retention"]}
    return knowledge_pass
