"""Retrieval quality and latency on a synthetic repository (H criterion), plus persistence / commit timings.

    PYTHONPATH=src python -m swm2.knowledge.bench [--out results.json] [--scale-domains 32]

Deterministic content (seeded); timings are wall-clock on this machine and vary run to run.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from .consolidate import find_near_duplicates, find_value_conflicts
from .repository import Repository
from .retrieval import HashingEmbedder
from .schema import Entry
from .synth import Query, generate
from .view import KnowledgeView


def _pct(xs: Sequence[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[i]


def evaluate(view: KnowledgeView, queries: Sequence[Query], *, mode: str, kinds: Sequence[str] = ("fact", "rule"),
             ks: Sequence[int] = (1, 3, 5, 10), bm25_stats: str | None = None) -> dict[str, Any]:
    """mode: 'scoped' (query + scope filter), 'unscoped' (query text only), 'scope_words' (query text plus the
    scope's words, no scope filter: a lexical baseline that knows the scope as text). ``bm25_stats``: passed to
    ``search`` for scoped queries ('scope' default, 'global' = the old whole-repository statistics)."""
    kmax = max(ks)
    prec = {k: [] for k in ks}
    rec = {k: [] for k in ks}
    rr, lat = [], []
    n_rel = []
    for q in queries:
        rel = set(q.relevant)
        if not rel:
            continue
        t0 = time.perf_counter()
        if mode == "scoped":
            hits = view.search(q.text, scope=q.scope, kinds=kinds, k=kmax, bm25_stats=bm25_stats)
        elif mode == "unscoped":
            hits = view.search(q.text, kinds=kinds, k=kmax, scope_mode="off")
        elif mode == "scope_words":
            hits = view.search(q.text + " " + q.scope.replace("/", " ").replace("_", " "), kinds=kinds, k=kmax,
                               scope_mode="off")
        else:
            raise ValueError(mode)
        lat.append((time.perf_counter() - t0) * 1000.0)
        ids = [h.id for h in hits]
        n_rel.append(len(rel))
        for k in ks:
            top = ids[:k]
            prec[k].append(sum(1 for i in top if i in rel) / k)
            rec[k].append(sum(1 for i in top if i in rel) / len(rel))
        rank = next((n + 1 for n, i in enumerate(ids) if i in rel), None)
        rr.append(1.0 / rank if rank else 0.0)
    out: dict[str, Any] = {"mode": mode, "queries": len(rr), "mean_relevant": round(statistics.mean(n_rel), 3)}
    for k in ks:
        # the ceiling of P@k is min(k, |rel|)/k; report the normalised value too
        ceil = [min(k, r) / k for r in n_rel]
        out[f"P@{k}"] = round(statistics.mean(prec[k]), 4)
        out[f"P@{k}_ceiling"] = round(statistics.mean(ceil), 4)
        out[f"R@{k}"] = round(statistics.mean(rec[k]), 4)
    out["MRR"] = round(statistics.mean(rr), 4)
    out["latency_ms_p50"] = round(_pct(lat, 50), 3)
    out["latency_ms_p95"] = round(_pct(lat, 95), 3)
    return out


def package_stats(view: KnowledgeView, queries: Sequence[Query], budget: int) -> dict[str, Any]:
    toks, lat, hit, in_scope, n_lines = [], [], [], [], []
    for q in queries:
        t0 = time.perf_counter()
        p = view.package(task=q.text, scope=q.scope, budget_tokens=budget)
        lat.append((time.perf_counter() - t0) * 1000.0)
        toks.append(p.tokens)
        rel = set(q.relevant)
        hit.append(1.0 if rel & set(p.catalog_ids) else 0.0)
        from .schema import scope_relation
        ok = [scope_relation(view.peek(i).scope, q.scope) not in (None, "excluded") for i in p.catalog_ids]
        in_scope.append(sum(ok) / len(ok) if ok else 1.0)
        n_lines.append(len(p.catalog_ids))
    return {"budget_tokens": budget, "max_tokens": max(toks), "mean_tokens": round(statistics.mean(toks), 1),
            "within_budget": all(t <= budget for t in toks), "mean_catalog_lines": round(statistics.mean(n_lines), 1),
            "relevant_in_catalog": round(statistics.mean(hit), 4),
            "catalog_scope_precision": round(statistics.mean(in_scope), 4),
            "latency_ms_p50": round(_pct(lat, 50), 3), "latency_ms_p95": round(_pct(lat, 95), 3)}


def dedup_stats(view: KnowledgeView, entries: Sequence[Entry], threshold: float = 0.6) -> dict[str, Any]:
    """Recall/precision of near-duplicate and value-conflict detection against the planted pairs."""
    planted_dup = {(e.meta["of"], e.id) for e in entries if e.meta.get("planted") == "dup"}
    planted_conf = {(e.meta["of"], e.id) for e in entries if e.meta.get("planted") == "conflict"}
    out: dict[str, Any] = {}
    for th in (threshold, 0.75):
        t0 = time.perf_counter()
        groups = find_near_duplicates(view, threshold=th)
        sec = time.perf_counter() - t0
        found = {(a, b) for g in groups for a in g.ids for b in g.ids if a != b}
        hit = sum(1 for p in planted_dup if p in found)
        good_groups = sum(1 for g in groups if any((a, b) in planted_dup for a in g.ids for b in g.ids))
        t0 = time.perf_counter()
        conf = find_value_conflicts(view, threshold=th)
        csec = time.perf_counter() - t0
        cf = {(a, b) for a, b, _ in conf} | {(b, a) for a, b, _ in conf}
        unplanted: dict[str, int] = {}
        for g in groups:
            if not any((a, b) in planted_dup for a in g.ids for b in g.ids):
                k = view.peek(g.ids[0]).kind
                unplanted[k] = unplanted.get(k, 0) + 1
        out[f"threshold_{th}"] = {
            "dup_groups": len(groups), "planted_dups": len(planted_dup), "planted_dups_found": hit,
            "unplanted_groups_by_kind": dict(sorted(unplanted.items())),
            "groups_with_a_planted_pair": good_groups, "dup_seconds": round(sec, 3),
            "value_conflict_pairs": len(conf), "planted_conflicts": len(planted_conf),
            "planted_conflicts_found": sum(1 for p in planted_conf if p in cf), "conflict_seconds": round(csec, 3)}
    return out


def build_repo(root: Path, entries: Sequence[Entry]) -> tuple[Repository, float]:
    repo = Repository.init(root)
    t0 = time.perf_counter()
    with repo.transaction("synthetic bulk load", t=0, author="bench") as tx:
        for e in entries:
            tx.put(e)
    return repo, time.perf_counter() - t0


def fresh_process_load(root: Path) -> dict[str, Any]:
    code = ("import time,sys,json;t0=time.perf_counter();from swm2.knowledge import Repository;"
            f"r=Repository.open({str(root)!r});n=len(r);t1=time.perf_counter();"
            "r.view.search('refund limit',scope='banking/cards');t2=time.perf_counter();"
            "print(json.dumps({'entries':n,'open_s':round(t1-t0,3),'first_search_s':round(t2-t1,3)}))")
    src = str(Path(__file__).resolve().parents[2])
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": src, "PATH": "/usr/bin:/bin"})
    if p.returncode != 0:
        return {"error": p.stderr[-500:]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def run(out: str | None = None, scale_domains: int = 32, seed: int = 7) -> dict[str, Any]:
    res: dict[str, Any] = {"seed": seed}
    with tempfile.TemporaryDirectory() as tmp:
        syn = generate(seed)
        repo, load_s = build_repo(Path(tmp) / "kr", syn.entries)
        v = repo.view
        st = v.stats()
        res["repository"] = {"entries": st["entries"], "active": st["active"], "by_kind": st["by_kind"],
                             "bulk_commit_s": round(load_s, 3)}
        res["fresh_process_load"] = fresh_process_load(Path(tmp) / "kr")
        qs = syn.queries
        res["retrieval"] = {m: evaluate(v, qs, mode=m) for m in ("scoped", "unscoped", "scope_words")}
        res["retrieval"]["scoped_global_stats"] = evaluate(v, qs, mode="scoped", bm25_stats="global")
        res["retrieval_leaf_queries"] = evaluate(v, [q for q in qs if q.scope.count("/") == 2], mode="scoped")
        res["retrieval_job_queries"] = evaluate(v, [q for q in qs if q.scope.count("/") == 1], mode="scoped")
        hv = KnowledgeView({i: v.peek(i) for i in v.ids()}, v.briefings(), v.config, embedder=HashingEmbedder())
        res["retrieval_hybrid_toy_embedder"] = evaluate(hv, qs[:200], mode="scoped")
        res["package"] = {str(b): package_stats(v, qs[:200], b) for b in (500, 1500, 4000)}
        # commit and snapshot timings on the loaded repository
        t0 = time.perf_counter()
        with repo.transaction("one confirm", t=500) as tx:
            tx.confirm(syn.queries[0].relevant[0], "e9999", t=500)
        res["single_commit_s"] = round(time.perf_counter() - t0, 3)
        t0 = time.perf_counter()
        old = repo.view_at(repo.history(2)[1].snapshot_id)
        res["view_at_s"] = round(time.perf_counter() - t0, 3)
        res["view_at_entries"] = len(old)
        res["near_duplicates"] = dedup_stats(v, syn.entries)
    if scale_domains:
        with tempfile.TemporaryDirectory() as tmp:
            big = generate(seed, n_domains=scale_domains, n_episodes=600, n_examples=400)
            repo, load_s = build_repo(Path(tmp) / "kr", big.entries)
            v = repo.view
            res["scale"] = {"entries": len(v), "bulk_commit_s": round(load_s, 3),
                            "fresh_process_load": fresh_process_load(Path(tmp) / "kr"),
                            "retrieval_scoped": evaluate(v, big.queries[:300], mode="scoped"),
                            "retrieval_scoped_global_stats": evaluate(v, big.queries[:300], mode="scoped",
                                                                      bm25_stats="global"),
                            "retrieval_unscoped": evaluate(v, big.queries[:300], mode="unscoped"),
                            "package_1500": package_stats(v, big.queries[:100], 1500)}
            t0 = time.perf_counter()
            with repo.transaction("one confirm", t=500) as tx:
                tx.confirm(big.queries[0].relevant[0], "e9999", t=500)
            res["scale"]["single_commit_s"] = round(time.perf_counter() - t0, 3)
            res["scale"]["near_duplicates"] = dedup_stats(v, big.entries)
    if out:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale-domains", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.out, a.scale_domains, a.seed), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
