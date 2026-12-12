"""Round-2 write hygiene and evidence policy (hygiene.py, merge_duplicate, contradiction_question): each rule is
shown refusing and accepting. Real repositories in tmp dirs; no LLM."""
from __future__ import annotations

import json
import subprocess

import pytest
from conftest import rule

from swm2.knowledge import (EpisodeIndex, Repository, Scope, ValidationError, claim_signature, close_question,
                            contradiction_question, find_near_duplicates, identifier_tokens, merge_duplicate,
                            outcome_claim, outcome_gate, promotion_check, unresolved_contradictions, widens,
                            write_duplicates)
from swm2.knowledge.hygiene import POLICY_DEFAULTS, WritePolicy, policy_of
from swm2.knowledge.schema import Entry

SCORES = {"ep0001": 1.0, "ep0002": 1.0, "ep0003": 0.5, "ep0004": 0.0}


def episodes(tx, scope="shop/refunds", scores=SCORES):
    for ep, sc in scores.items():
        tx.add(Entry(id=f"e-{ep}", kind="episode", status="confirmed", brief=f"Episode {ep}: score {sc}",
                     scope=Scope(paths=[scope]), derived_from=[f"shop:{ep}:feedback", f"shop:{ep}"],
                     payload={"evidence_id": f"shop:{ep}"}, payload_type="test.episode/1",
                     meta={"score": sc, "reward": sc}))


@pytest.fixture
def er(tmp_path) -> Repository:
    r = Repository.init(tmp_path / "kr")
    with r.transaction("episodes", t=1, author="learner/L0") as tx:
        episodes(tx)
    return r


# ------------------------------------------------------------------------------------------------ R2.2 identifiers
def test_identifiers_in_briefs_are_found():
    s = ("Refund for order 001ab000003XYZ9 seen in shop:ep0003:4, hash 9f3c2a1b7e, ticket SUP-1234, "
         "#4521, id 123e4567-e89b-12d3-a456-426614174000, phone 0123456789")
    toks = [t for t, _ in identifier_tokens(s)]
    for x in ("001ab000003XYZ9", "shop:ep0003:4", "9f3c2a1b7e", "SUP-1234", "#4521",
              "123e4567-e89b-12d3-a456-426614174000", "0123456789"):
        assert x in toks, (x, toks)
    assert [t for t, _ in identifier_tokens("both scored 0 (ep0005, ep0021)")] == ["ep0005", "ep0021"]
    # an episode named in a form no pattern knows is found through the repository's episode list
    assert identifier_tokens("as seen in run-alpha", known=["run-alpha"]) == [("run-alpha", "episode reference")]


def test_transferable_briefs_have_no_identifiers():
    for s in ("POST /v2/refunds needs order_id and amount; it returns 201 and an empty body",
              "Refunds above 500 USD need a supervisor (policy dated 2026-01-07)",
              "The orders API is v61.0; sha256 digests are base64 encoded; status 401 means not connected",
              "Use the refundId field, not the orderId field, when cancelling"):
        assert identifier_tokens(s) == [], s


def test_transaction_policy_refuses_identifier_briefs_unless_episode_scoped(tmp_path):
    r = Repository.init(tmp_path / "kr", config={"write_policy": "enforce"})
    with r.transaction("eps", t=1, author="learner/L0") as tx:
        episodes(tx)
    with pytest.raises(ValidationError) as ei:
        with r.transaction("bad", t=2) as tx:
            tx.add(rule("r-x", "Order 001ab000003XYZ9 was refunded twice in ep0003", ["shop/refunds"]))
    assert "identifiers" in str(ei.value) and "episode_scoped" in str(ei.value)
    with r.transaction("episode-scoped", t=2) as tx:
        tx.add(rule("r-x", "Order 001ab000003XYZ9 was refunded twice in ep0003",
                    scope=Scope(paths=["shop/refunds"], where={"episode": ["shop:ep0003"]})))
        tx.add(rule("r-y", "A refund issued twice is reversed by the second call", ["shop/refunds"]))
    assert "r-x" in r and "r-y" in r


# ------------------------------------------------------------------------------------------------ R2.2 duplicates
def test_claim_signature_normalises_morphology_verbs_and_ids():
    a, va = claim_signature("Refund tasks are graded on the written refund record (ep0004 scored 0)")
    b, vb = claim_signature("refunds: the grader scores what was created, reading alone scores nothing")
    assert "@outcome" in a and "@outcome" in b and "@write" in a and "@write" in b and "@read" in b
    assert "ep0004" not in " ".join(a) and "refund" in a and "refund" in b
    assert va == frozenset({"0"}) and "@not" in b


def test_signature_finder_finds_what_the_lexical_finder_misses(er):
    with er.transaction("dups", t=2) as tx:
        # the same claim, once as a fact and once as a rule, in other words for the same verbs
        tx.add(rule("f-refund-graded", "Refunds are graded on the credit note written, not on order totals",
                    ["shop/refunds"], kind="fact", evidence_for=["shop:ep0001:2"]))
        tx.add(rule("r-refund-graded", "Refund grading scores the created credit note, not the order total",
                    ["shop/refunds"], evidence_for=["shop:ep0002:5"]))
        tx.add(rule("r-unrelated", "Exchanges need the original receipt", ["shop/refunds"]))
        # an incidental number in the brief: a candidate, never merged on its own (numbers are values)
        tx.add(rule("r-refund-graded-stat", "Refunds are graded on the written credit note, not order totals "
                    "(seen 3 times)", ["shop/refunds"], evidence_for=["shop:ep0003:5"]))
    old = find_near_duplicates(er.view, threshold=0.3)
    assert old == []  # fact vs rule, different words for one verb, an incidental number: the old finder sees nothing
    new = find_near_duplicates(er.view, threshold=0.75, method="signature")
    assert [g.ids for g in new] == [["f-refund-graded", "r-refund-graded"]]
    c = write_duplicates(er.view, er.get("r-refund-graded-stat"), policy_of(er))
    assert {x.id for x in c} == {"f-refund-graded", "r-refund-graded"} and not any(x.same_values for x in c)


def test_write_duplicates_tiers_and_distinct_claims(er):
    with er.transaction("base", t=2) as tx:
        tx.add(rule("r-limit", "Refunds above 500 USD need a supervisor approval first", ["shop/refunds"]))
        tx.add(rule("r-receipt", "Exchanges need the original receipt", ["shop/refunds"]))
    pol = policy_of(er)
    same = rule("new", "Refund above 500 USD needs supervisor approval first", ["shop/refunds"])
    c = write_duplicates(er.view, same, pol)
    assert c[0].id == "r-limit" and c[0].similarity >= pol.dedup_merge_threshold and c[0].same_values
    conflict = rule("new", "Refunds above 900 USD need a supervisor approval first", ["shop/refunds"])
    c = write_duplicates(er.view, conflict, pol)
    assert c[0].id == "r-limit" and not c[0].same_values  # same claim, other value: never merged silently
    other = rule("new", "Gift cards cannot be refunded to a bank account", ["shop/refunds"])
    assert write_duplicates(er.view, other, pol) == []
    elsewhere = rule("new", "Refunds above 500 USD need a supervisor approval first", ["banking/loans"])
    assert write_duplicates(er.view, elsewhere, pol) == []  # disjoint scope


def test_merge_duplicate_keeps_provenance_and_history(er):
    with er.transaction("base", t=2) as tx:
        tx.add(rule("r-limit", "Refunds above 500 USD need supervisor approval", ["shop/refunds"],
                    derived_from=["shop:ep0001:3"], evidence_for=["shop:ep0001:3"], tags=["refund"]))
    with er.transaction("dup", t=5) as tx:
        new = rule("r-limit-2", "Refund above 500 USD needs supervisor approval", ["shop/refunds"],
                   derived_from=["shop:ep0002:7", "shop:ep0002"], evidence_for=["shop:ep0002:7"], tags=["approval"])
        merge_duplicate(tx, new, "r-limit", similarity=0.9, note="test")
    k, c = er.get("r-limit"), er.get("r-limit-2")
    assert k.evidence_for == ["shop:ep0001:3", "shop:ep0002:7"] and set(k.derived_from) >= set(new.derived_from)
    assert k.link("merged_from") == ["r-limit-2"] and k.tags == ["refund", "approval"]
    assert k.meta["merged_writes"][0]["brief"] == new.brief and k.status == "hypothesis"
    assert c.status == "retired" and c.superseded_by == "r-limit" and c.brief == new.brief  # copy kept
    assert er.journal()[-1]["ops"][-1]["consolidation"] == "merge_at_write"
    log = subprocess.run(["git", "-C", str(er.root), "log", "--format=%s", "--", "entries/rule/r-limit-2.md"],
                         capture_output=True, text=True).stdout
    assert log.strip() == "dup"
    idx = EpisodeIndex(er.view)
    assert idx.episodes(k.evidence_for) == ["shop:ep0001", "shop:ep0002"]


# ------------------------------------------------------------------------------------------------ R2.3 evidence
def test_episode_index_maps_steps_feedback_and_entry_ids(er):
    idx = EpisodeIndex(er.view)
    assert [idx.episode_of(x) for x in ("shop:ep0003:4", "shop:ep0003:feedback", "shop:ep0003", "e-ep0003", "e9")] \
        == ["shop:ep0003"] * 4 + ["e9"]
    assert idx.score("shop:ep0003") == 0.5 and idx.full("shop:ep0001") and not idx.full("shop:ep0004")
    assert "ep0003" in idx.local_ids() and "e-ep0003" in idx.local_ids()


def test_promotion_needs_two_episodes_not_steps(er):
    with er.transaction("a", t=2) as tx:
        tx.add(rule("r-a", "Refunds post a credit note", ["shop/refunds"],
                    evidence_for=[f"shop:ep0001:{i}" for i in range(9)]))
    e = er.get("r-a")
    why = promotion_check(er.view, e)
    assert len(why) == 1 and "1 distinct episode" in why[0]
    e.evidence_for.append("shop:ep0002:1")
    assert promotion_check(er.view, e) == []
    strict = WritePolicy.from_config({"min_support_episodes": 3})
    assert promotion_check(er.view, e, strict)  # the threshold is configuration


def test_contradiction_becomes_one_question_and_blocks_promotion(er):
    with er.transaction("a", t=2) as tx:
        tx.add(rule("r-a", "Refunds post a credit note", ["shop/refunds"], status="confirmed",
                    evidence_for=["shop:ep0001:1", "shop:ep0002:1"]))
    with er.transaction("contra", t=3) as tx:
        tx.contradict("r-a", ["shop:ep0003:2"], demote=True)
        q1 = contradiction_question(tx, ["r-a"], supporting={"r-a": ["shop:ep0001:1", "shop:ep0002:1"]},
                                    contradicting=["shop:ep0003:2"])
    with er.transaction("contra again", t=4) as tx:
        tx.contradict("r-a", ["shop:ep0004:6"])
        q2 = contradiction_question(tx, ["r-a"], supporting={"r-a": []}, contradicting=["shop:ep0004:6"])
    assert q1.id == q2.id  # one question, updated
    q = er.get(q1.id)
    assert q.question.state == "open" and q.question.about == ["r-a"]
    assert [c.label for c in q.question.candidates] == ["holds", "fails"]
    assert q.meta["contradiction"]["contradicting"] == ["shop:ep0003:2", "shop:ep0004:6"]
    assert {"shop:ep0001:1", "shop:ep0003:2", "shop:ep0004:6"} <= set(q.derived_from)
    e = er.get("r-a")
    assert unresolved_contradictions(er.view, e) == [q1.id] and promotion_check(er.view, e)
    with er.transaction("settle", t=5) as tx:
        close_question(tx, q1.id, resolution="holds for card refunds", settled_by=["shop:ep0002:1"])
    assert unresolved_contradictions(er.view, er.get("r-a")) == []
    assert promotion_check(er.view, er.get("r-a")) == []


def test_transaction_policy_gates_promotion(tmp_path):
    r = Repository.init(tmp_path / "kr", config={"write_policy": "enforce"})
    with r.transaction("eps", t=1, author="learner/L0") as tx:
        episodes(tx)
        tx.add(rule("r-a", "Refunds post a credit note", ["shop/refunds"], evidence_for=["shop:ep0001:1"]))
    with pytest.raises(ValidationError) as ei:
        with r.transaction("promote", t=2) as tx:
            tx.confirm("r-a", ["shop:ep0001:2", "shop:ep0001:3"], promote=True)
    assert "cannot be confirmed" in str(ei.value) and "distinct episode" in str(ei.value)
    assert r.get("r-a").status == "hypothesis"
    with r.transaction("promote", t=2) as tx:
        tx.confirm("r-a", ["shop:ep0002:1"], promote=True)
    assert r.get("r-a").status == "confirmed"
    assert POLICY_DEFAULTS["write_policy"] == "off"  # default: the raw API behaves as before


def test_widening(er):
    job = Scope(paths=["shop/refunds"])
    assert widens(Scope(), job) and widens(Scope(paths=["shop"]), job) and widens(Scope(paths=["bank/x"]), job)
    assert not widens(Scope(paths=["shop/refunds/cards"]), job) and not widens(job, job)
    assert widens(Scope(paths=["shop"]), Scope(paths=["shop"], excludes=["shop/gifts"]))
    assert widens(job, Scope(paths=["shop/refunds"], where={"region": ["eu"]}))
    assert not widens(Scope(paths=["shop/refunds"], where={"region": ["eu"]}), job)


# ------------------------------------------------------------------------------------------------ R2.4 helpers
def test_outcome_claims_and_gate(er):
    assert outcome_claim(rule("x", "Refund tasks are graded on the refund record", kind="rule"))
    assert outcome_claim(rule("x", "Worked: read order, refund, then email", kind="example"))
    assert outcome_claim(rule("x", "Procedure: read order -> check status -> refund -> email", kind="rule"))
    assert outcome_claim(rule("x", "POST /refunds returns 201 with an empty body", kind="fact")) == []
    idx = EpisodeIndex(er.view)
    assert outcome_gate(["shop:ep0001", "shop:ep0002"], idx)[0]          # full-score only
    assert not outcome_gate(["shop:ep0003"], idx)[0]                      # part-scored only
    assert not outcome_gate(["shop:ep0004", "shop:ep0003"], idx)[0]      # failed + part-scored
    ok, detail = outcome_gate(["shop:ep0001", "shop:ep0004"], idx)        # contrast on the same scope
    assert ok and "contrast" in detail
    assert not outcome_gate(["shop:ep0009"], idx)[0]                      # no logged outcome


def test_contrast_needs_the_same_scope(tmp_path):
    r = Repository.init(tmp_path / "kr")
    with r.transaction("eps", t=1, author="learner/L0") as tx:
        episodes(tx, scores={"ep0001": 1.0})
        episodes(tx, scope="bank/loans", scores={"ep0007": 0.0})
    idx = EpisodeIndex(r.view)
    assert not outcome_gate(["shop:ep0001", "shop:ep0007"], idx)[0]


def test_policy_thresholds_are_configuration(tmp_path):
    r = Repository.init(tmp_path / "kr", config={"min_support_episodes": 1, "dedup_merge_threshold": 0.9})
    pol = policy_of(r)
    assert pol.min_support_episodes == 1 and pol.dedup_merge_threshold == 0.9 and pol.max_unresolved_contradictions == 0
    r2 = Repository.init(tmp_path / "kr2")
    assert "min_support_episodes" not in json.loads((r2.root / "repo.json").read_text())  # bytes unchanged
    assert policy_of(r2) == WritePolicy()


def test_optional_embedding_tier_sees_paraphrases(tmp_path):
    """Two wordings of one lesson with almost no shared vocabulary: the signature alone misses them; with an
    embedder on the repository and dedup_embed_weight > 0 they become candidates. (A stand-in embedder that maps
    both wordings to one direction -- it tests the hook, not any embedding model.)"""
    calls = []

    def embedder(texts):
        calls.append(len(texts))
        return [[1.0, 0.0] if ("refund" in t.lower() or "money back" in t.lower()) else [0.0, 1.0] for t in texts]

    a = Entry(id="r-a", kind="rule", brief="Refunds are only issued after the parcel is back in the warehouse",
              scope=Scope(paths=["shop/refunds"]), evidence_for=["shop:ep0001:1"])
    b = Entry(id="new", kind="rule", brief="Customers get their money back once returned goods arrive",
              scope=Scope(paths=["shop/refunds"]))
    for weight, found in ((0.0, False), (0.6, True)):
        r = Repository.init(tmp_path / f"kr{weight}", config={"dedup_embed_weight": weight}, embedder=embedder)
        with r.transaction("a", t=1) as tx:
            tx.add(a)
        cands = write_duplicates(r.view, b)
        assert bool(cands) is found, (weight, cands)
    assert calls  # the embedder was called only for the weighted repository
    assert policy_of(r).dedup_embed_weight == 0.6 and POLICY_DEFAULTS["dedup_embed_weight"] == 0.0
