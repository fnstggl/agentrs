"""Entry points: ``consolidate`` (one run = one transaction = one commit + one report), ``rollback``, ``as_of``,
``restore_entry``, and the hook the system's L3 calls when ``SWMConfig.consolidation_v2`` is on."""
from __future__ import annotations

import copy
import datetime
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
from .model import (CLAIM_KINDS, ConsolidationConfig, env_disabled, explicit_claims, is_experience, layer_of, restore,
                    sw, sw_peek)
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


def _digest(view: KnowledgeView) -> str:
    h = hashlib.sha256()
    for i in view.ids():
        d = view.peek(i).to_dict()
        if isinstance((d.get("meta") or {}).get("swm3"), dict):  # the operation log grows with every pass: a state
            d["meta"] = {**d["meta"], "swm3": {k: v for k, v in d["meta"]["swm3"].items() if k != "log"}}  # is its content
        h.update(json.dumps(d, sort_keys=True, default=str).encode())
    h.update(json.dumps(sorted(view.briefings().items())).encode())
    return h.hexdigest()


def probe_coverage(view: KnowledgeView, probes: Sequence[Any]) -> dict[str, Any]:
    """How much of the served set the regression gate can see: the live claim entries (fact / rule / mechanism /
    example, structured experiences aside) that at least one retention probe needs."""
    need = {p.need for p in probes}
    live = [e for e in (view.peek(i) for i in view.ids(("fact", "rule", "mechanism", "example")))
            if e.status != "retired" and not is_experience(e)]
    conf = [e for e in live if e.status == "confirmed"]
    n, k = len(live), sum(1 for e in live if e.id in need)
    kc = sum(1 for e in conf if e.id in need)
    return {"live_entries": n, "probed": k, "unprobed": n - k, "unprobed_share": round((n - k) / n, 4) if n else 0.0,
            "confirmed": len(conf), "confirmed_probed": kc,
            "confirmed_unprobed_share": round((len(conf) - kc) / len(conf), 4) if conf else 0.0}


def verification_summary(view: KnowledgeView) -> dict[str, Any]:
    """Served claim entries by what consolidation could verify (``meta.swm3.verification``)."""
    out: dict[str, list[str]] = {}
    for i in view.ids(CLAIM_KINDS, ("hypothesis", "confirmed", "contradicted")):
        e = view.peek(i)
        if is_experience(e):
            continue
        out.setdefault(str(sw_peek(e).get("verification") or "not_assessed"), []).append(i)
    return {"counts": {k: len(v) for k, v in sorted(out.items())},
            "text_claim_mismatch": out.get("text_claim_mismatch", []), "unverified_text": out.get("unverified-text", [])}


def consolidate(repo: Repository, E: EvidenceStore, *, t: int | None, cfg: ConsolidationConfig | None = None,
                report_dir: str | Path | None = None, proposer: Proposer | None = None,
                extra_against: Mapping[str, Sequence[str]] | None = None, author: str = AUTHOR,
                write_report: bool = True) -> dict[str, Any]:
    """Run consolidation v2 on ``repo`` against the evidence ``E`` as ONE transaction (one commit). Returns the
    machine-readable run report (also written to ``<report_dir>/run_<run_id>.json``; default report_dir:
    ``<repo.root>/../consolidation``). ``rollback(repo, report["run_id"])`` undoes it.

    A run is IDEMPOTENT: the engine's pass is repeated on its own result until a pass changes nothing (a fixed
    point; at most ``cfg.max_passes``), and only that fixed point is committed. Running again on unchanged
    evidence therefore finds nothing to do: status ``no_change`` and no operations (what a pass that changes
    nothing still finds -- standing conflicts, vetoes -- is listed under ``standing``). A run that reaches no fixed
    point commits nothing (status ``aborted_unstable``).

    A run whose retention of probed items ends below ``cfg.min_retention`` (default 0.95) is discarded. Up to
    ``cfg.retention_retries`` more conservative attempts follow, in which the entries behind the lost probes are held
    in place (``retention.retries`` lists them); if retention is still below the threshold the run commits nothing
    (status ``aborted_retention``; what it would have done is listed under ``aborted``).

    ``proposer``: optional wording proposer (e.g. an LLM wrapper). It receives the draft of each new abstraction
    and may return ``{"brief": ...}``; it never takes part in a decision. ``extra_against``: contradicting evidence
    the caller knows of (entry id -> evidence ids), e.g. mechanisms whose world-model hypothesis was refuted."""
    cfg = cfg or ConsolidationConfig()
    d = report_dir_of(repo, report_dir)
    repo.refresh()
    head_before = repo.head
    run_id = _next_run_id(d, head_before)
    before = repo.view_at(head_before)
    probes = None
    hold: set[str] = set()
    retries: list[dict[str, Any]] = []
    while True:
        view = before
        ops: list[dict[str, Any]] = []
        standing: list[dict[str, Any]] = []
        passes_rows: list[dict[str, Any]] = []
        targets: list[list[dict[str, Any]]] = []
        contradictions: list[dict[str, Any]] = []
        abstractions: dict[str, dict[str, Any]] = {}
        revalidate: dict[str, dict[str, Any]] = {}
        unprobed: list[dict[str, Any]] = []
        seen = [_digest(before)]
        abort: dict[str, Any] | None = None
        while True:
            eng = Engine(view, E, cfg, t=t, run=run_id, proposer=proposer, extra_against=extra_against, probes=probes,
                         hold=hold)
            if probes is None:
                probes = (eng.probes, eng.probe_stats)
            eng.run()
            moved = bool(eng.changed() or eng.briefings)
            targets.append(eng.targets)
            for c in eng.contradictions:
                if c not in contradictions:
                    contradictions.append(c)
            for a in eng.abstractions:
                key = json.dumps([a.get("type"), a.get("id") or [a.get("members"), a.get("reason")]], sort_keys=True,
                                 default=str)
                if key in abstractions:
                    abstractions[key].update({k: v for k, v in a.items() if k in ("status", "promoted")})
                else:
                    abstractions[key] = a
            for r in eng.revalidate:
                revalidate.setdefault(r["id"], r)
            passes_rows.append({"pass": len(passes_rows) + 1, "changed": len(eng.changed()), "ops": _tally(eng.ops, "op")})
            if not moved:
                standing = eng.ops
                break
            for o in eng.ops:
                if o not in ops:
                    ops.append(o)
            for u in eng.unprobed_merges:
                if u not in unprobed:
                    unprobed.append(u)
            view = KnowledgeView(dict(eng.W), {**view.briefings(), **eng.briefings}, before.config)
            dg = _digest(view)
            if dg in seen or len(passes_rows) >= cfg.max_passes:
                abort = {"reason": "no_fixed_point", "passes": len(passes_rows), "cycle": dg in seen,
                         "detail": "the pass kept changing its own result: nothing is committed"}
                break
            seen.append(dg)
        after_view = view
        retention = check(after_view, probes[0], cfg)
        if abort is None and not cfg.off("run_retention") and retention["probes"] \
                and retention["retention"] < cfg.min_retention:
            # The attempt is discarded (nothing was written). One more conservative attempt may follow: the entries
            # behind the lost probes -- and what stands for them -- are HELD (no operation may take them out of
            # serving). If that cannot be done, or does not help, the run aborts.
            rows = retention["lost"] + retention["quarantined"]
            new = {i for x in rows for i in [x["need"], *x.get("stands_for", [])]} - hold
            if new and len(retries) < cfg.retention_retries and not cfg.off("retention_gate"):
                retries.append({"retention": retention["retention"], "lost": len(rows), "held": sorted(new)})
                hold |= new
                continue
            abort = {"reason": "retention_below_threshold", "retention": retention["retention"],
                     "threshold": cfg.min_retention, "lost": rows[:20]}
        break
    retention["probe_stats"] = probes[1]
    retention["gate"] = "off" if cfg.off("retention_gate") else "on"
    retention["coverage"] = probe_coverage(before, probes[0])
    retention["threshold"] = cfg.min_retention
    retention["retries"] = retries
    retention["unprobed_changes"] = {"n": len(unprobed), "members": sum(len(u["members"]) for u in unprobed),
                                     "by_proof": _tally([{"p": u["proof"].split(":")[0].split(";")[0][:60]} for u in unprobed], "p")}
    all_targets = [x for rows in reversed(targets) for x in rows]
    abstr = list(abstractions.values())
    served: dict[str, int] = {}
    for ep in E.episodes():
        for i in ep.served:
            served[i] = served.get(i, 0) + 1
    if abort is not None:
        abort["operations"] = ops
        abort["ops_by_type"] = _tally(ops, "op")
        abort["would_change"] = sorted(i for i in after_view.ids() if i not in before
                                       or before.peek(i).to_dict() != after_view.peek(i).to_dict())
        after_view, ops = before, []
        retention_final = check(before, probes[0], cfg)
        retention.update({k: retention_final[k] for k in ("retained", "lost", "quarantined", "lost_replaced",
                                                          "lost_displaced", "retention")})
    changed = {i: after_view.peek(i) for i in after_view.ids()
               if i not in before or before.peek(i).to_dict() != after_view.peek(i).to_dict()}
    created = sorted(i for i in changed if i not in before)
    briefings = {sc: text for sc, text in after_view.briefings().items() if before.briefing(sc) != text}
    report: dict[str, Any] = {
        "format": REPORT_FORMAT, "run_id": run_id, "t": t, "head_before": head_before, "commit": None,
        "status": "no_change", "config": cfg.as_dict(),
        "evidence": {"episodes": len(E), "source": E.source, "source_digest": E.source_digest,
                     **E.learn_summary()},
        "operations": ops, "standing": standing, "passes": passes_rows,
        "counts": {"before": layer_counts(before), "after": layer_counts(after_view)},
        "active": {"before": len(active_set(before)), "after": len(active_set(after_view))},
        "contradictions": {"decisions": contradictions, "by_resolution": _tally(contradictions, "resolution"),
                           "by_decision": _tally(contradictions, "decision")},
        "abstractions": {"proposals": abstr, "by_outcome": _tally(abstr, "outcome"),
                         "promoted": sum(1 for a in abstr if a.get("promoted")),
                         "rejected_reasons": _tally([a for a in abstr if a.get("outcome") == "rejected"], "reason"),
                         "held_reasons": _tally([a for a in abstr if a.get("outcome") == "held"], "reason")},
        "confidence": confidence_distribution(after_view), "retention": retention,
        "verification": verification_summary(after_view),
        "revalidate": list(revalidate.values()), "learning_targets": ranked_targets(all_targets, served)[:60],
        "changed": sorted(changed), "created": created, "briefings": sorted(briefings),
        "ops_by_type": _tally(ops, "op"),
    }
    if abort is not None:
        report["status"] = "aborted_unstable" if abort["reason"] == "no_fixed_point" else "aborted_retention"
        report["aborted"] = abort
    elif changed or briefings:
        try:
            with repo.transaction(f"consolidation v2 run {run_id} at t={t}", t=t, author=author) as tx:
                for i, e in changed.items():
                    tx.put(e)
                for sc, text in sorted(briefings.items()):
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


_LIST_FIELDS = ("evidence_for", "evidence_against", "derived_from", "tags")


def _three_way(b: Any, a: Any, c: Any, path: str, conflicts: list[str]) -> Any:
    """Undo the change b -> a inside c (the current value, which later writes may have changed further).

    * c == a: nothing was written since -> b.
    * a == b: the run did not touch it -> c.
    * lists: what the run added (in a, not in b) is removed from c, what it removed (in b, not in a) is put back,
      everything a later write added stays -- order of c kept, restored items appended.
    * dicts: key by key (a key the run added and nobody changed since is dropped).
    * anything else that both the run and a later write changed: the later write stays and the field is listed
      in ``conflicts``."""
    if c == a:
        return copy.deepcopy(b)
    if a == b:
        return c
    if isinstance(a, list) and isinstance(c, list) and isinstance(b, (list, type(None))):
        b = b or []
        if all(not isinstance(x, (dict, list)) for x in a + b + c):
            added = [x for x in a if x not in b]
            out = [x for x in c if x not in added]
            return out + [x for x in b if x not in a and x not in out]
    if isinstance(a, dict) and isinstance(c, dict) and isinstance(b, (dict, type(None))):
        b = b or {}
        out = {}
        for k, cv in c.items():
            if k not in a:
                out[k] = cv  # written by a later commit
            elif k not in b:
                if cv != a[k]:  # added by the run and changed since: the later value stays
                    conflicts.append(f"{path}.{k}")
                    out[k] = cv
            else:
                out[k] = _three_way(b[k], a[k], cv, f"{path}.{k}", conflicts)
        for k, bv in b.items():  # removed by the run and still absent: put back
            if k not in a and k not in c:
                out[k] = copy.deepcopy(bv)
        return out
    conflicts.append(path)
    return c


def rollback(repo: Repository, run_id: str, *, report_dir: str | Path | None = None) -> dict[str, Any]:
    """Undo consolidation run ``run_id``.

    * The run's commit is still HEAD: the repository is restored to the commit before it (a restore commit whose
      tree equals the pre-run tree -- entries, payloads and briefings are byte-identical to before the run).
    * Other commits came after it: a targeted revert in one transaction.
        - an entry the run changed and nobody wrote since goes back to its pre-run content;
        - an entry the run changed and a later commit ALSO wrote is restored THREE-WAY, field by field
          (``_three_way``): everything the run added to it is taken out again (absorbed evidence, ``merged_from``
          and other links, ``meta.swm3`` marks, status / scope / validity changes), everything the run removed is
          put back, and what the later commit wrote is kept. So its evidence lists are exactly "pre-run plus what
          was added since". A field that both the run and the later commit changed to different values keeps the
          later value and is listed under ``conflicts`` (``<id>:<field>``); such entries are also listed under
          ``merged``.
        - an entry the run created is retired (``meta.swm3.rolled_back``; nothing is ever deleted) unless a later
          commit changed it (then it is left alone and listed under ``conflicts``);
        - briefings the run wrote go back, each only if nothing changed it since.
    Nothing happens when the run made no commit."""
    if "rollback" in env_disabled():
        return {"run_id": run_id, "mode": "disabled"}
    rep = load_report(repo, run_id, report_dir)
    out: dict[str, Any] = {"run_id": run_id, "mode": "none", "conflicts": [], "restored": [], "retired": [], "merged": []}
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
        saved = repo.config.get("write_policy")
        repo.config["write_policy"] = "off"  # a revert restores earlier content; it is not a learner write
        try:
            with repo.transaction(f"rollback consolidation v2 run {run_id} (targeted)", author="system:restore") as tx:
                for i in diff["modified"]:
                    cur = tx.get(i)
                    if cur.to_dict() == a.get(i).to_dict():
                        tx.put(b.get(i))
                        out["restored"].append(i)
                        continue
                    bad: list[str] = []
                    merged = _three_way(b.get(i).to_dict(), a.get(i).to_dict(), cur.to_dict(), i, bad)
                    tx.put(Entry.from_dict(merged))
                    out["merged"].append(i)
                    out["conflicts"] += [x.replace(i + ".", i + ":", 1) for x in bad]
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
        finally:
            if saved is None:
                repo.config.pop("write_policy", None)
            else:
                repo.config["write_policy"] = saved
        out.update(mode="revert", head=repo.head)
    d = report_dir_of(repo, report_dir)
    (d / f"rollback_{run_id}.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def restore_entry(repo: Repository, entry_id: str, *, reason: str = "manual", t: int | None = None,
                  who: str = "operator") -> Entry:
    """Take one entry out of quarantine by hand (back to H) and PIN it: ``meta.swm3.pin`` records who / when /
    why and the contradicting episodes known at that moment (from the entry's last accounting). Consolidation
    does not quarantine a pinned entry again until contradicting evidence arrives that the pin does not list;
    then it releases the pin (operation ``release_pin``) and applies its ordinary rules. Raises if the entry is
    not quarantined."""
    with repo.transaction(f"restore {entry_id} from quarantine", t=t, author=AUTHOR) as tx:
        e = tx.get(entry_id)
        if layer_of(e) != "Q":
            raise ValidationError([f"[{entry_id}] is not quarantined"])
        st = sw_peek(e).get("stats") or {}
        pin = {"who": who, "why": reason, "t": t,
               "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "known_contradiction": list(st.get("hard_contradiction") or []),
               "contradicting_episodes": int(st.get("hard_contradicting_episodes") or 0)}
        restore(e, "manual", reason, pin=pin)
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
