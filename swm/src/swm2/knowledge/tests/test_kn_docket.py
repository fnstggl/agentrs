from __future__ import annotations

import json

import pytest
from conftest import rule

from swm2.knowledge import (Candidate, SettleCase, ValidationError, advance, close_question, docket,
                            open_question, settleable)
from swm2.knowledge.docket import as_dicts


@pytest.fixture
def dk(repo):
    with repo.transaction("seed", t=1) as tx:
        tx.add(rule("r-wallet", "Wallet refunds count as original card", ["retail/returns"], status="hypothesis"))
        tx.add(rule("r-card-only", "Only card refunds count", ["retail/returns"], status="hypothesis"))
        open_question(tx, "Do wallet refunds count as the original card?", id="q-wallet", scope="retail/returns",
                      settle=[SettleCase(description="a wallet-paid return refunded to the wallet",
                                         scope="retail/returns", where={"payment": "wallet"},
                                         probe="refund to wallet", outcomes={"yes": "wallet ok", "no": "card only"})],
                      candidates=[Candidate("yes", entry_id="r-wallet"), Candidate("no", entry_id="r-card-only")],
                      about=["r-wallet", "r-card-only"], working_default="refund to card", priority=0.9)
        open_question(tx, "Is the overseas cap per day or per purchase?", id="q-cap", scope="banking/cards",
                      settle=[SettleCase(description="two overseas purchases on one day",
                                         scope="banking/cards/credit", where={"region": "overseas"})],
                      priority=0.4)
        open_question(tx, "Does any job accept faxes?", id="q-fax", scope="",
                      settle=[SettleCase(description="a customer offering a fax")], priority=0.2)
    return repo


def test_docket_order_scope_and_links(dk):
    assert [i.id for i in docket(dk.view)] == ["q-wallet", "q-cap", "q-fax"]
    assert [i.id for i in docket(dk.view, scope="retail/returns/refund")] == ["q-wallet", "q-fax"]
    assert [i.id for i in docket(dk.view, scope="banking")] == ["q-cap", "q-fax"]
    assert dk.get("r-wallet").link("questions") == ["q-wallet"]
    line = docket(dk.view, scope="retail")[0].line(full=True)
    assert "working default: refund to card" in line and "(do: refund to wallet)" in line
    assert json.dumps(as_dicts(docket(dk.view)))


def test_settleable_matches_situation(dk):
    m = settleable(dk.view, scope="retail/returns/refund", context={"payment": "wallet"})
    assert m[0].question_id == "q-wallet" and m[0].scope_fit == "here" and m[0].satisfied == ["payment"]
    assert not any(x.question_id == "q-wallet" for x in settleable(dk.view, scope="retail/returns",
                                                                    context={"payment": "card"}))
    unk = settleable(dk.view, scope="retail/returns", context={})
    w = next(x for x in unk if x.question_id == "q-wallet")
    assert w.unknown == ["payment"] and w.score == pytest.approx(0.9 * 0.5)
    below = settleable(dk.view, scope="banking", context={"region": "overseas"})
    c = next(x for x in below if x.question_id == "q-cap")
    assert c.scope_fit == "below" and c.score == pytest.approx(0.4 * 0.6)
    assert json.dumps(as_dicts(below))


def test_advance_and_close(dk):
    with dk.transaction("block 2", t=24) as tx:
        advance(tx, "q-wallet", candidates={"no": "excluded"}, evidence=["e20"], working_default="wallet is fine",
                note="e20: wallet refund scored 1")
    q = dk.get("q-wallet")
    assert [c.status for c in q.question.candidates] == ["open", "excluded"]
    assert q.question.candidates[1].evidence == ["e20"] and "e20" in q.derived_from and "scored 1" in q.body
    with dk.transaction("settle", t=30) as tx:
        tx.confirm("r-wallet", "e25", promote=True)
        tx.supersede("r-card-only", "r-wallet", evidence=["e25"], drift=False)
        close_question(tx, "q-wallet", resolution="wallet refunds count", settled_by=["e20", "e25"])
    q = dk.get("q-wallet")
    assert q.status == "retired" and q.question.state == "settled" and q.question.closed_t == 30
    assert [i.id for i in docket(dk.view)] == ["q-cap", "q-fax"]
    assert "q-wallet" in dk  # kept, with its resolution
    assert "resolution: wallet refunds count" in dk.read("q-wallet")
    with pytest.raises(ValidationError):
        with dk.transaction("x") as tx:
            advance(tx, "q-wallet", priority=0.1)
    with pytest.raises(ValidationError):
        with dk.transaction("y") as tx:
            close_question(tx, "q-cap", resolution="?", state="maybe")


def test_open_question_requires_settle(repo):
    with pytest.raises(ValidationError, match="settle"):
        with repo.transaction("q") as tx:
            open_question(tx, "Why?", scope="a", settle=[])


def test_open_lines_and_package(dk):
    with dk.transaction("open line", t=5) as tx:
        tx.add(rule("r-fee", "Card replacement fee is 10 USD", ["banking/cards"],
                    open="whether the fee is waived for gold customers -- settled by a gold replacement"))
    items = docket(dk.view, scope="banking/cards", include_open_lines=True)
    assert "r-fee" in [i.id for i in items]
    p = dk.package(task="card replacement fee", scope="banking/cards/credit", budget_tokens=800)
    assert "[q-cap]" in p.sections["open"] and "[r-fee] whether the fee is waived" in p.sections["open"]
    assert p.question_ids[0] == "q-cap"


# ------------------------------------------------------------------------------------------ overflow policy
def _q(tx, n, prio, **kw):
    return open_question(tx, f"question {n}?", id=f"q-{n}", scope="a", priority=prio,
                         settle=[SettleCase(description=f"a case for {n}")], **kw)


def _states(r):
    return {i: r.view.peek(i).question.state for i in r.view.ids(kinds=("question",), statuses=None)}


def test_defer_ranks_by_priority_and_keeps_the_overflow(tmp_path):
    from swm2.knowledge import Repository, promote_deferred
    r = Repository.init(tmp_path / "kr", config={"docket_max_open": 3})
    with r.transaction("q", t=1) as tx:
        for n, p in (("a", 0.9), ("b", 0.5), ("c", 0.3)):
            _q(tx, n, p)
    with r.transaction("over cap", t=2) as tx:
        e = _q(tx, "d", 0.4, overflow="defer")  # outranks c: c is deferred, d opens
    assert e.question.state == "open"
    assert _states(r) == {"q-a": "open", "q-b": "open", "q-c": "deferred", "q-d": "open"}
    c = r.get("q-c")
    assert c.status == "hypothesis" and c.meta["deferred"]["t"] == 2 and "capacity" in c.meta["deferred"]["reason"]
    note = [op for op in r.journal()[-1]["ops"] if op["op"] == "note"][0]["docket_overflow"]
    assert note["action"] == "defer" and note["deferred"] == ["q-c"]  # recorded, not silent
    with r.transaction("lower", t=3) as tx:
        e = _q(tx, "e", 0.1, overflow="defer")  # ranks last: the newcomer itself is deferred
    assert e.question.state == "deferred" and _states(r)["q-e"] == "deferred"
    with r.transaction("tie", t=4) as tx:
        _q(tx, "f", 0.4, overflow="defer")  # same priority as d: the existing (older) question keeps its slot
    assert _states(r)["q-f"] == "deferred"
    # deferred questions are kept but not served
    assert [i.id for i in docket(r.view)] == ["q-a", "q-b", "q-d"]
    assert not {m.question_id for m in settleable(r.view, scope="a")} & {"q-c", "q-e", "q-f"}
    assert "[q-c]" not in r.package(task="question", scope="a", budget_tokens=800).sections["open"]
    full = docket(r.view, include_deferred=True)
    assert [(i.id, i.state) for i in full] == [("q-a", "open"), ("q-b", "open"), ("q-d", "open"), ("q-f", "deferred"),
                                               ("q-c", "deferred"), ("q-e", "deferred")]
    assert "question (deferred" in r.read("q-c")
    # closing frees a slot; promote_deferred refills it with the best-ranked deferred question
    with r.transaction("settle b", t=5) as tx:
        close_question(tx, "q-b", resolution="settled")
        assert promote_deferred(tx) == ["q-f"]  # 0.4 beats c (0.3) and e (0.1)
    assert [i.id for i in docket(r.view)] == ["q-a", "q-d", "q-f"]
    assert r.get("q-f").meta["deferred"]["promoted_t"] == 5
    with r.transaction("drop a deferred one", t=6) as tx:  # deferred questions can be advanced and closed
        advance(tx, "q-e", evidence=["e9"])
        close_question(tx, "q-e", resolution="no longer relevant", state="dropped")
    assert _states(r)["q-e"] == "dropped"
    assert sum(1 for s in _states(r).values() if s == "open") == 3


def test_merge_contradiction_questions_about_the_same_entries(tmp_path):
    from swm2.knowledge import Repository, record_contradiction, resolve_contradiction
    r = Repository.init(tmp_path / "kr", config={"docket_max_open": 2})
    case = [SettleCase(description="an observation where the values differ")]
    with r.transaction("seed", t=1) as tx:
        for x in "abcdexy":
            tx.add(rule(f"r-{x}", f"Limit {x} is some value", ["banking/cards"]))
    with r.transaction("contradictions", t=2) as tx:
        c1 = record_contradiction(tx, ["r-a", "r-b"], settle=case, overflow="merge")
        c2 = record_contradiction(tx, ["r-c", "r-d"], settle=case, overflow="merge")  # below the cap: opens
    q1, q2 = c1.contradiction.question, c2.contradiction.question
    with r.transaction("same entries", t=3) as tx:
        c3 = record_contradiction(tx, ["r-b", "r-e"], evidence={"r-e": ["e5"]}, settle=case, overflow="merge")
    assert c3.contradiction.question == q1  # merged into the open question about r-b
    q = r.get(q1)
    assert q.question.state == "open" and [c.entry_id for c in q.question.candidates] == ["r-a", "r-b", "r-e"]
    assert q.question.about == ["r-a", "r-b", "r-e"] and "e5" in q.derived_from
    assert q.meta["merged_questions"][0]["question"] == "Which holds: r-b or r-e?"
    assert r.get("r-e").link("questions") == [q1] and len(q.question.settle) == 1
    assert [it.id for it in docket(r.view, scope="banking/cards")] == sorted([q1, q2])  # still 2 open, 1 per issue
    with r.transaction("unrelated", t=4) as tx:
        c4 = record_contradiction(tx, ["r-x", "r-y"], settle=case, overflow="merge")
    q4 = r.get(c4.contradiction.question)
    assert q4.question.state == "deferred"  # no question about r-x / r-y: ranked, ties keep the existing ones
    assert c4.id not in [it.id for it in docket(r.view, scope="banking/cards")]  # kept, not served
    assert sum(1 for s in _states(r).values() if s == "open") == 2
    with r.transaction("resolve", t=5) as tx:  # resolving the record closes its deferred question too
        resolve_contradiction(tx, c4.id, winner="r-x", resolution="x holds", evidence=["e9"])
    assert r.get(q4.id).question.state == "settled"


def test_merge_into_deferred_question_swaps_when_it_outranks(tmp_path):
    from swm2.knowledge import Repository
    r = Repository.init(tmp_path / "kr", config={"docket_max_open": 1})
    with r.transaction("seed", t=1) as tx:
        tx.add(rule("r-a", "A", ["a"]))
        tx.add(rule("r-b", "B", ["a"]))
        _q(tx, "1", 0.5, about=["r-a"])
    with r.transaction("over", t=2) as tx:
        assert _q(tx, "2", 0.4, about=["r-b"], overflow="merge").question.state == "deferred"
    with r.transaction("urgent", t=3) as tx:
        m = _q(tx, "3", 0.9, about=["r-b"], overflow="merge")
    assert m.id == "q-2" and m.question.priority == 0.9 and m.question.state == "open"
    assert _states(r) == {"q-1": "deferred", "q-2": "open"}
    assert "q-3" not in r


def test_overflow_policy_from_config_and_validation(tmp_path):
    from swm2.knowledge import Repository
    r = Repository.init(tmp_path / "kr", config={"docket_max_open": 1, "docket_overflow": "defer"})
    with r.transaction("q", t=1) as tx:
        _q(tx, "a", 0.5)
        assert _q(tx, "b", 0.2).question.state == "deferred"  # repo.json policy applies by default
    with pytest.raises(ValidationError, match="overflow policy"):
        with r.transaction("bad", t=2) as tx:
            _q(tx, "c", 0.2, overflow="drop")
    with pytest.raises(ValidationError, match="docket full"):
        with r.transaction("explicit error", t=3) as tx:
            _q(tx, "d", 0.9, overflow="error")


def test_many_contradictions_never_overflow_or_vanish(tmp_path):
    """The integration's L3 case: 40 conflicting pairs under the default cap of 24."""
    from swm2.knowledge import Repository, record_contradiction
    r = Repository.init(tmp_path / "kr")
    case = [SettleCase(description="an observation where the values differ")]
    with r.transaction("seed", t=1) as tx:
        for n in range(60):
            tx.add(rule(f"r-{n:02d}", f"Fee {n} is some value", ["shop"]))
    pairs = [(f"r-{2 * n:02d}", f"r-{2 * n + 1:02d}") for n in range(30)]
    pairs += [(f"r-{2 * n:02d}", f"r-{(2 * n + 3) % 60:02d}") for n in range(10)]  # overlap earlier questions
    with r.transaction("L3", t=2) as tx:
        recs = [record_contradiction(tx, list(p), settle=case, priority=0.5 + 0.01 * (i % 7), overflow="merge")
                for i, p in enumerate(pairs)]
    st = _states(r)
    assert len(recs) == 40 and all(r.get(c.id).contradiction.question in st for c in recs)
    assert sum(1 for s in st.values() if s == "open") == 24 and set(st.values()) == {"open", "deferred"}
    assert len(st) == 30  # 10 overlapping pairs merged into the questions about the same entries
