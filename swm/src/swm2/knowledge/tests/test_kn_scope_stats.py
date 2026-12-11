"""Scope-local BM25 statistics: IDF, document count and average length come from the entries eligible at the
query scope, so entries in other scopes cannot change the ranking inside it (2026-12-10; the live H diagnosis
found that a 15x larger repository of out-of-scope entries pushed gold entries out of the catalog)."""
from __future__ import annotations

import copy
import statistics
import time

import pytest

from swm2.knowledge import KnowledgeView, Repository
from swm2.knowledge.bench import evaluate
from swm2.knowledge.synth import generate

from conftest import rule

KINDS = ("fact", "rule")


@pytest.fixture(scope="module")
def synth():
    return generate(7)


def _ranked(view, queries, **kw):
    return [[(h.id, h.score) for h in view.search(q.text, scope=q.scope, kinds=KINDS, k=10, **kw)]
            for q in queries]


def _out_of_scope_clones(entries, n):
    """``n`` copies of in-repository entries moved to a disjoint scope, with a longer body: the same terms (so
    the whole-repository IDF moves) and longer documents (so the average length moves)."""
    out = []
    for i, e in enumerate(entries[:n]):
        c = copy.deepcopy(e)
        c.id = f"zz-{i:05d}-{e.id}"[:80]
        c.scope.paths = ["zzz/" + p for p in e.scope.paths] or ["zzz"]
        c.scope.excludes = []
        c.body = (c.body + " ") * 3 + " ".join(["filler"] * (i % 40))
        out.append(c)
    return out


def test_out_of_scope_entries_do_not_change_in_scope_ranking(synth):
    base = {e.id: e for e in synth.entries}
    qs = synth.queries[:120]
    v0 = KnowledgeView(base)
    before = _ranked(v0, qs)
    before_global = _ranked(v0, qs, bm25_stats="global")
    for n in (200, 2000):
        extra = _out_of_scope_clones([e for e in synth.entries if e.kind in KINDS and e.scope.paths], n)
        v1 = KnowledgeView({**base, **{e.id: e for e in extra}})
        assert len(v1) == len(base) + n
        assert _ranked(v1, qs) == before  # same ids, same order, same scores
        # the old whole-repository statistics are not invariant (the test can see the difference)
        assert _ranked(v1, qs, bm25_stats="global") != before_global


def test_out_of_scope_commits_do_not_change_ranking_and_writes_drop_the_cache(small_repo):
    r = small_repo
    q, scope = "refund card original", "retail/returns/refund"
    before = [(h.id, h.score) for h in r.search(q, scope=scope)]
    assert before and r.view._scope_stats  # cached after the first scoped search
    with r.transaction("out of scope", t=11) as tx:
        for i in range(40):
            tx.add(rule(f"r-bank-refund-{i}", f"Refund card fees on bank cards case {i}", ["banking/cards"],
                        derived_from=["e2"], body="refund card " * (i % 7)))
    assert not r.view._scope_stats  # every write drops the cached statistics
    assert [(h.id, h.score) for h in r.search(q, scope=scope)] == before
    # an in-scope write does change the statistics, and the incremental view equals a fresh one
    with r.transaction("in scope", t=12) as tx:
        tx.add(rule("r-refund-store-credit", "Refunds over 500 go to store credit", ["retail/returns"],
                    derived_from=["e5"]))
    st = r.view.scope_stats(scope)
    assert "r-refund-store-credit" in st.members and "r-bank-refund-0" not in st.members
    fresh = Repository.open(r.root)
    assert [(h.id, h.score) for h in r.search(q, scope=scope)] == \
        [(h.id, h.score) for h in fresh.search(q, scope=scope)]


def test_eligible_set_follows_the_scoping_rule(small_repo):
    v = small_repo.view
    el = v.eligible_ids("retail/returns/exchange")
    assert "r-exchange" in el and "r-global-id" in el
    assert "r-refund-card" not in el  # excluded sub-scope
    assert "r-loan-cap" not in el  # disjoint
    assert v.eligible_ids("retail") >= {"r-exchange", "r-refund-card", "r-global-id"}  # entries below apply
    with pytest.raises(ValueError):
        v.search("refund", scope="retail", bm25_stats="local")


def test_scoped_precision_does_not_regress(synth):
    """The knowledge team's scoped benchmark (P2_knowledge.md: P@1 0.620, MRR 0.733 on 400 queries at 2.7k
    entries, whole-repository statistics). Measured 2026-12-10 with scope statistics: P@1 0.6575, MRR 0.7576."""
    v = KnowledgeView({e.id: e for e in synth.entries})
    qs = synth.queries
    new = evaluate(v, qs, mode="scoped")
    old = evaluate(v, qs, mode="scoped", bm25_stats="global")
    assert old["P@1"] == pytest.approx(0.62, abs=1e-4)  # the documented baseline is reproduced
    assert new["P@1"] >= old["P@1"] and new["MRR"] >= old["MRR"] and new["R@10"] >= old["R@10"]


def test_scope_stats_latency_at_10k_entries():
    big = generate(7, n_domains=34, n_episodes=600, n_examples=400)
    v = KnowledgeView({e.id: e for e in big.entries})
    assert len(v) >= 10_000
    _ = v.index
    qs = big.queries[:300]
    cold, warm = [], []
    for q in qs:  # the first search at a scope also computes and caches its statistics
        t0 = time.perf_counter()
        v.search(q.text, scope=q.scope, kinds=KINDS, k=10)
        cold.append((time.perf_counter() - t0) * 1000.0)
    for q in qs:
        t0 = time.perf_counter()
        v.search(q.text, scope=q.scope, kinds=KINDS, k=10)
        warm.append((time.perf_counter() - t0) * 1000.0)
    # generous regression guards (measured p50 about 0.4 ms warm, 0.6 ms cold on the dev container)
    assert statistics.median(warm) < 25.0 and statistics.median(cold) < 25.0
    assert max(cold) < 500.0
