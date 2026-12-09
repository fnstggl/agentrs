"""H criterion: scoped retrieval, bounded push package, pull tool; measured on a >= 2,000-entry repository."""
from __future__ import annotations

import json

import pytest

from swm2.knowledge import (TOOL_SPEC, BM25Index, HashingEmbedder, KnowledgeView, Repository, SettleCase, WMSession,
                            open_question, parse_tool_call, tokenize)
from swm2.knowledge.bench import evaluate, package_stats
from swm2.knowledge.synth import generate


@pytest.fixture(scope="module")
def synth():
    return generate(7)


@pytest.fixture(scope="module")
def big_view(synth):
    return KnowledgeView({e.id: e for e in synth.entries})


def test_tokenize_and_stem():
    assert tokenize("The Refunds are processed; cards' limits!") == ["refund", "process", "card", "limit"]
    assert tokenize("policies boxes status") == ["policy", "box", "status"]


def test_bm25_incremental_equals_rebuild():
    docs = {f"d{i}": {"brief": f"refund card limit {i}", "body": "word " * (i % 5)} for i in range(30)}
    a = BM25Index()
    for k, v in docs.items():
        a.add(k, v)
    a.add("d3", {"brief": "changed text about loans"})
    a.remove("d7")
    b = BM25Index()
    for k, v in docs.items():
        if k == "d7":
            continue
        b.add(k, {"brief": "changed text about loans"} if k == "d3" else v)
    q = tokenize("refund loans limit")
    sa, sb = a.scores(q), b.scores(q)
    assert sa.keys() == sb.keys() and all(abs(sa[k] - sb[k]) < 1e-9 for k in sa)


def test_scope_filter_excludes_and_situations(small_repo):
    r = small_repo
    ids = lambda hits: [h.id for h in hits]  # noqa: E731
    assert "r-refund-card" in ids(r.search("refund card", scope="retail/returns/refund"))
    assert "r-refund-card" not in ids(r.search("refund card", scope="retail/returns/exchange"))  # scope_not
    assert ids(r.search("loan limit", scope="retail")) == []  # disjoint scope
    assert ids(r.search("loan limit", scope="retail", scope_mode="boost")) == ["r-loan-cap"]
    assert "r-global-id" in ids(r.search("verify identity", scope="banking/cards/anything"))  # global applies
    assert ids(r.search("jewelry fraud desk", scope="banking/cards", context={"category": "books"})) == []
    assert ids(r.search("jewelry fraud desk", scope="banking/cards", context={"category": "jewelry"})) == \
        ["f-overseas"]
    rec = r.recall("retail/returns")
    assert [h.id for h in rec][:2] == ["r-refund-card", "r-exchange"]  # exact scope before the more specific one
    assert "r-exchange" in [h.id for h in r.recall("retail")]
    assert "no entry named" in r.read("r-nope") and "close matches" in r.read("refund")


def test_synthetic_repository_scale_and_quality(synth, big_view):
    """>= 2,000 entries; scoped search must beat unscoped search by a wide margin (deterministic content)."""
    v = big_view
    assert len(v) >= 2000 and len(v.ids(kinds=("fact", "rule"))) >= 2000
    qs = synth.queries[:300]
    scoped = evaluate(v, qs, mode="scoped")
    unscoped = evaluate(v, qs, mode="unscoped")
    words = evaluate(v, qs, mode="scope_words")
    assert scoped["P@1"] >= 0.5 and scoped["MRR"] >= 0.6
    assert scoped["P@1"] >= unscoped["P@1"] + 0.3 and scoped["P@1"] > words["P@1"]
    assert scoped["R@10"] >= 0.7
    assert scoped["latency_ms_p50"] < 25.0  # generous: this is a regression guard, not a benchmark


@pytest.mark.parametrize("budget", [120, 300, 800, 1500, 4000])
def test_package_is_bounded(big_view, synth, budget):
    for q in synth.queries[:25]:
        p = big_view.package(task=q.text, scope=q.scope, budget_tokens=budget)
        assert p.tokens <= budget
        assert len(p.catalog_ids) < 200 and len(p.catalog_ids) < len(big_view) / 10
    st = package_stats(big_view, synth.queries[:40], budget)
    assert st["within_budget"] and st["catalog_scope_precision"] == 1.0
    if budget >= 800:
        assert st["relevant_in_catalog"] >= 0.9


def test_package_custom_token_counter_and_sections(small_repo):
    r = small_repo
    with r.transaction("brief", t=11) as tx:
        tx.set_briefing("", "Global: verify identity first.")
        tx.set_briefing("retail", "Retail: refunds go to the original card.")
        tx.set_briefing("retail/returns", "Returns: exchanges are a separate flow. " * 3)
        open_question(tx, "Do wallet refunds count as original card?", scope="retail/returns",
                      settle=[SettleCase(description="a wallet-paid return", probe="refund to wallet")],
                      working_default="treat wallet as card", priority=0.9)
    words = lambda s: len(s.split())  # noqa: E731
    p = r.package(task="refund to card", scope="retail/returns/refund", budget_tokens=400, token_counter=words)
    assert p.tokens <= 400 and words(p.text) == p.tokens
    assert p.briefing_scopes == ["", "retail", "retail/returns"]
    assert p.text.index("Global:") < p.text.index("Retail:") < p.text.index("Returns:")
    assert "settled by: a wallet-paid return" in p.sections["open"]
    assert p.catalog_ids[0] == "r-refund-card"
    assert "r-loan-cap" not in p.catalog_ids  # other domain
    tiny = r.package(task="refund", scope="retail/returns", budget_tokens=60)
    assert tiny.tokens <= 60


def test_wm_session_tools(small_repo):
    r = small_repo
    s = WMSession(r, scope="retail/returns/refund")
    assert "[r-refund-card]" in s.call("search", {"query": "refund card"})
    assert s.call("search", {}) .startswith("empty search")
    out = s.call("search", {"query": "loan limit"})
    assert out.startswith("(nothing in scope") and "r-loan-cap" in out
    assert "does NOT apply" not in s.call("read", {"id": "r-exchange"})
    assert "scope retail/returns (not: retail/returns/exchange)" in s.call("read", {"id": "r-refund-card"})
    assert s.call("read", {"id": "../etc/passwd"}) == "invalid entry id"
    assert "[r-refund-card]" in s.call("recall", {})
    assert s.call("docket", {}) == "no open questions"
    assert s.call("history", {"id": "r-refund-card"}) == "no history"
    assert "Repository now:" in s.call("list", {})
    assert "no name 'act'" in s.call("act", {})
    assert s.tool_result('{"name": "read", "args": {"id": "r-exchange"}}').startswith("[r-exchange]")
    assert s.tool_result({"name": "search", "query": "original card"}).startswith("[r-refund-card]")
    assert parse_tool_call("not json") == ("", {})
    capped = WMSession(r, max_calls=2)
    capped.call("list")
    capped.call("list")
    assert capped.call("list").startswith("wm call limit reached")
    assert TOOL_SPEC["function"]["name"] == "wm" and json.dumps(TOOL_SPEC)


def test_wm_example_lookup(repo):
    from swm2.knowledge import Entry
    with repo.transaction("ex") as tx:
        tx.add(Entry(id="e41", kind="episode", brief="episode 41: refund to card, reward 1"))
        tx.add(Entry(id="x-refund-e41", kind="example", brief="Worked example: refund to the original card",
                     body="input: ...\noutcome: reward 1\nDecisive: card named\nSkeleton: refund()\nFeedback: ok",
                     derived_from=["e41"]))
    out = WMSession(repo).call("example", {"address": "e41"})
    assert "[e41]" in out and "[x-refund-e41]" in out


def test_embedding_hook_is_used_and_cached(small_repo):
    calls = []
    emb = HashingEmbedder(64)

    def counting(texts):
        calls.append(len(texts))
        return emb(texts)

    r = Repository.open(small_repo.root, embedder=counting)
    hits = r.search("refunds original card", scope="retail/returns/x")
    assert hits and hits[0].id == "r-refund-card"
    n = sum(calls)
    r.search("refunds original card", scope="retail/returns/x")
    assert sum(calls) == n  # query and entry vectors are cached by content hash
    r.search("card refund rules", scope="retail/returns/x")
    assert sum(calls) == n + 1  # only the new query text is embedded


def test_package_cuts_oversized_briefing_with_seam(small_repo):
    r = small_repo
    with r.transaction("huge briefing") as tx:
        tx.set_briefing("retail/returns", "Returns briefing sentence. " * 2000)
    p = r.package(task="refund", scope="retail/returns", budget_tokens=1000)
    assert p.tokens <= 1000 and "[briefing cut to fit the budget" in p.text
    assert p.catalog_ids  # the catalog still gets its share


def test_learner_index_marks_stale_entries(small_repo):
    from swm2.knowledge import learner_index
    r = small_repo
    with r.transaction("confirm", t=90) as tx:
        tx.confirm("r-exchange", "e90", t=90)
        tx.confirm("r-refund-card", "e5", t=5)
    idx = learner_index(r.view, now_t=100, scope="retail")
    lines = idx.splitlines()
    assert lines[0].startswith("[r-global-id] t=? hypothesis")  # never confirmed: first
    assert lines[1].startswith("[r-refund-card] t=5 (unverified for 95 ticks)")
    assert lines[2].startswith("[r-exchange] t=90 hypothesis")
    assert "r-loan-cap" not in idx
