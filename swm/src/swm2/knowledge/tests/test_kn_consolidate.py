"""G criterion: consolidation primitives keep provenance, supersede instead of deleting, keep exceptions."""
from __future__ import annotations

import pytest
from conftest import rule

from swm2.knowledge import (Entry, KnowledgeView, Scope, SettleCase, ValidationError, compression_report,
                            deduplicate, docket, find_near_duplicates, find_value_conflicts, merge,
                            merge_candidates, record_contradiction, resolve_contradiction)
from swm2.knowledge.synth import generate


@pytest.fixture
def cards(repo):
    """Four sibling leaf rules that say the same thing (one with a different cap), plus a near-duplicate."""
    with repo.transaction("seed", t=5) as tx:
        for ent, ev in (("debit", ["e1", "e2"]), ("credit", ["e3"]), ("prepaid", ["e4"]), ("virtual", ["e5"])):
            tx.add(rule(f"r-{ent}-replace", f"Replacing a {ent} card needs manager approval",
                        [f"banking/cards/{ent}"], derived_from=ev, evidence_for=ev, status="confirmed",
                        first_seen_t=int(ev[0][1:]), last_confirmed_t=10 + int(ev[0][1:])))
        tx.add(rule("r-debit-replace-dup", "Replacing a debit card needs manager approval (seen again)",
                    ["banking/cards/debit"], derived_from=["e9"], evidence_for=["e9"], last_confirmed_t=30,
                    first_seen_t=9))
        tx.add(rule("r-debit-limit", "The debit card limit is 500 USD per day", ["banking/cards/debit"],
                    derived_from=["e6"]))
        tx.add(rule("r-debit-limit-b", "The debit card limit is 1000 USD per day", ["banking/cards/debit"],
                    derived_from=["e7"]))
    return repo


def test_find_and_deduplicate(cards):
    r = cards
    groups = find_near_duplicates(r.view, threshold=0.6)
    assert [g.ids for g in groups] == [["r-debit-replace", "r-debit-replace-dup"]]
    g = groups[0]
    assert g.keep == "r-debit-replace"  # more evidence
    with r.transaction("dedup", t=40) as tx:
        rep = deduplicate(tx, g.ids, keep=g.keep, note="same claim")
    keep, gone = r.get("r-debit-replace"), r.get("r-debit-replace-dup")
    assert gone.status == "retired" and gone.superseded_by == "r-debit-replace" and gone.valid_to_t == 40
    assert keep.derived_from == ["e1", "e2", "e9"] and keep.evidence_for == ["e1", "e2", "e9"]
    assert keep.last_confirmed_t == 30 and keep.first_seen_t == 1 and keep.link("merged_from") == [gone.id]
    assert rep.before["active"] == 2 and rep.after["active"] == 1 and rep.after["tokens"] < rep.before["tokens"]
    assert rep.merged == [{"into": "r-debit-replace", "from": ["r-debit-replace-dup"]}]
    assert rep.provenance_preserved and "provenance preserved" in rep.summary()
    assert (r.root / "entries" / "rule" / "r-debit-replace-dup.md").exists()  # superseded, not deleted


def test_value_conflicts_are_not_duplicates(cards):
    pairs = find_value_conflicts(cards.view, threshold=0.6)
    assert [(a, b) for a, b, _ in pairs] == [("r-debit-limit", "r-debit-limit-b")]
    assert all("r-debit-limit" not in g.ids for g in find_near_duplicates(cards.view, threshold=0.6))


def test_merge_with_exception(cards):
    r = cards
    cands = merge_candidates(r.view, threshold=0.6, min_size=3)
    assert len(cands) == 1 and cands[0].parent_scope == "banking/cards"
    assert {"r-debit-replace", "r-credit-replace", "r-prepaid-replace", "r-virtual-replace"} <= set(cands[0].ids)
    ids = ["r-debit-replace", "r-credit-replace", "r-prepaid-replace", "r-virtual-replace"]
    general = rule("r-card-replace", "Replacing any card needs manager approval", ["banking/cards"],
                   status="confirmed", body="Generalised from four card types.")
    exception = rule("r-virtual-replace-self", "Virtual cards can be replaced without approval",
                     ["banking/cards/virtual"], derived_from=["e8"], status="hypothesis")
    with r.transaction("merge", t=50) as tx:
        rep = merge(tx, ids, general, exceptions=["r-prepaid-replace", exception], note="same rule for all cards")
    g = r.get("r-card-replace")
    assert set(g.derived_from) == {"e1", "e2", "e3", "e4", "e5", "e8"}  # provenance union incl. exceptions
    assert g.link("merged_from") == ["r-debit-replace", "r-credit-replace", "r-virtual-replace"]
    assert g.link("exceptions") == ["r-prepaid-replace", "r-virtual-replace-self"]
    assert g.scope.excludes == ["banking/cards/prepaid", "banking/cards/virtual"]
    assert g.first_seen_t == 1 and g.last_confirmed_t == 15
    for i in ("r-debit-replace", "r-credit-replace", "r-virtual-replace"):
        e = r.get(i)
        assert e.status == "retired" and e.superseded_by == "r-card-replace"
    assert r.get("r-prepaid-replace").link("parent") == ["r-card-replace"]
    assert r.get("r-prepaid-replace").status == "confirmed"
    assert rep.before["active"] == 4 and rep.after["active"] == 3
    assert rep.exceptions_kept == ["r-prepaid-replace", "r-virtual-replace-self"]
    assert rep.merged == [{"into": "r-card-replace",
                           "from": ["r-credit-replace", "r-debit-replace", "r-virtual-replace"]}]
    assert rep.provenance_preserved
    # retrieval now: the general rule at debit, the exception (not the general rule) at prepaid / virtual
    top = lambda scope: [h.id for h in r.search("replace card approval", scope=scope, kinds=("rule",))]  # noqa
    assert top("banking/cards/debit")[0] == "r-card-replace"
    assert "r-card-replace" not in top("banking/cards/prepaid") and top("banking/cards/prepaid")[0] == \
        "r-prepaid-replace"
    assert top("banking/cards/virtual")[0] == "r-virtual-replace-self"
    assert "exceptions: [r-prepaid-replace]" in r.read("r-card-replace")


def test_compression_report_between_snapshots():
    syn = generate(3, n_domains=2, n_episodes=20, n_examples=10, n_mechanisms=4, n_skills=4, n_questions=2)
    from swm2.knowledge import Repository
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = Repository.init(d + "/kr")
        with r.transaction("bulk", t=0) as tx:
            for e in syn.entries:
                tx.put(e)
        before = r.head
        with r.transaction("dedup all", t=100) as tx:
            for g in find_near_duplicates(tx, threshold=0.6):
                deduplicate(tx, g.ids, keep=g.keep)
        rep = compression_report(r.view_at(before), r.view, op="dedup all")
        assert rep.merged and rep.provenance_preserved and not rep.retired
        assert rep.after["active"] == rep.before["active"] - len(rep.superseded)
        assert rep.after["catalog_tokens"] < rep.before["catalog_tokens"]
        assert "merged" in rep.summary()


def test_compression_report_flags_lost_provenance():
    a = rule("r-a", "A", ["x"], derived_from=["e1"])
    b = rule("r-b", "B", ["x"], derived_from=["e2"])
    before = KnowledgeView({"r-a": a, "r-b": b})
    a2 = a.copy()
    a2.status, a2.superseded_by = "retired", "r-b"
    rep = compression_report(before, KnowledgeView({"r-a": a2, "r-b": b}))
    assert not rep.provenance_preserved and rep.lost_provenance == {"r-a": ["e1"]}


def test_contradiction_record_and_resolution(cards):
    r = cards
    with r.transaction("conflict", t=60) as tx:
        c = record_contradiction(tx, ["r-debit-limit", "r-debit-limit-b"],
                                 evidence={"r-debit-limit": ["e6"], "r-debit-limit-b": ["e7", "e11"]},
                                 demote=["r-debit-limit"], note="e11 accepted 800 USD",
                                 settle=[SettleCase(description="a debit purchase between 500 and 1000 USD",
                                                    scope="banking/cards/debit", probe="approve 750 USD")])
    cid = c.id
    ce = r.get(cid)
    assert ce.kind == "contradiction" and ce.contradiction.entries == ["r-debit-limit", "r-debit-limit-b"]
    assert ce.contradiction.evidence["r-debit-limit-b"] == ["e7", "e11"] and ce.contradiction.question
    assert r.get("r-debit-limit").link("conflicts") == [cid] and r.get("r-debit-limit").status == "contradicted"
    items = docket(r.view, scope="banking/cards/debit")
    assert [it.id for it in items] == [ce.contradiction.question]  # the question stands for the conflict
    assert "conflict (open)" in r.read(cid)
    with r.transaction("resolved", t=70) as tx:
        resolve_contradiction(tx, cid, winner="r-debit-limit-b", resolution="limit raised to 1000", evidence=["e12"],
                              as_drift=True)
    lo, win, ce = r.get("r-debit-limit"), r.get("r-debit-limit-b"), r.get(cid)
    assert lo.status == "retired" and lo.superseded_by == "r-debit-limit-b" and lo.valid_to_t == 70
    assert win.status == "confirmed" and "e12" in win.evidence_for and win.drift[-1].before == "r-debit-limit"
    assert ce.contradiction.state == "resolved" and ce.status == "retired"
    q = r.get(ce.contradiction.question)
    assert q.question.state == "settled" and q.status == "retired"
    assert docket(r.view, scope="banking/cards/debit") == []
    with pytest.raises(ValidationError):
        with r.transaction("again") as tx:
            resolve_contradiction(tx, cid, resolution="x")


def test_open_contradiction_without_question_is_on_the_docket(cards):
    with cards.transaction("c", t=61) as tx:
        c = record_contradiction(tx, ["r-debit-limit", "r-debit-limit-b"])
    items = docket(cards.view, scope="banking/cards/debit/x")
    assert [it.id for it in items] == [c.id] and items[0].kind == "contradiction" and items[0].settle


def test_merge_validation(cards):
    with pytest.raises(ValidationError):
        with cards.transaction("bad") as tx:
            merge(tx, ["r-debit-replace"], rule("r-g", "G", ["banking/cards"]), exceptions=["r-credit-replace"])
    with pytest.raises(ValidationError):
        with cards.transaction("bad2") as tx:
            deduplicate(tx, ["r-debit-replace", Entry(id="x", kind="rule", brief="x").id])
