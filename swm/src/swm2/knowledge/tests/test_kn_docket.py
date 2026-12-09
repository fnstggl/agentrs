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
