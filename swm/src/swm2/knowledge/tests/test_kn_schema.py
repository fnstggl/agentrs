from __future__ import annotations

import dataclasses

import pytest
from conftest import rule

from swm2.knowledge.schema import (Candidate, ContradictionInfo, DriftEvent, Entry, FormatError, Question, Scope,
                                   SettleCase, common_ancestor, entry_from_files, entry_to_files, norm_path,
                                   scope_closeness, scope_relation, situation_match, validate_entry)


def full_entry() -> Entry:
    return Entry(
        id="m-balance.effect_v2", kind="mechanism", brief='"Quoted" start: refund adds to balance — ünïcode',
        body="line one\n\n  indented\r\nwindows line\nlast line with trailing spaces   \n",
        scope=Scope(paths=["Banking/Refunds", "retail/returns"], excludes=["banking/refunds/chargeback"],
                    when="customer asks for money back", not_when="exchanges",
                    where={"Region": "EU", "channel": ["phone", "Portal"]}, where_not={"tier": "gold"}),
        status="contradicted", confidence=0.35, first_seen_t=3, last_confirmed_t=41, valid_from_t=3, valid_to_t=None,
        drift=[DriftEvent(t=40, before="e12", after="e41", evidence=["e12", "e41"], note="threshold moved")],
        derived_from=["e12", "e41"], evidence_for=["e41"], evidence_against=["e44"],
        open="whether split payments behave the same -- settled by a split-paid return",
        tags=["refund", "balance"], links={"related": ["r-x"], "examples": ["x-1"]}, owner="wm",
        payload_type="wm.mechanism/v1", payload={"pre": ["exists"], "post": {"balance": "+amount"}, "n": 3.5},
        meta={"author": "learner", "nested": {"a": [1, 2]}})


def test_round_trip_full_entry():
    e = full_entry()
    md, pj = entry_to_files(e)
    back = entry_from_files(md, pj)
    assert dataclasses.asdict(back) == dataclasses.asdict(e)
    # header is readable hermit-style lines
    assert "last_confirmed_t: 41" in md and 'derived_from: ["e12", "e41"]' in md
    assert md.split("\n")[0] == "id: m-balance.effect_v2"


@pytest.mark.parametrize("body", ["", "x", "x\n", "\n", "\n\nx\n\n", "a: b\n\nc"])
def test_round_trip_bodies(body):
    e = rule("r-a", "A brief", ["a/b"], body=body)
    assert dataclasses.asdict(entry_from_files(*entry_to_files(e))) == dataclasses.asdict(e)


def test_round_trip_question_and_contradiction():
    q = Entry(id="q-1", kind="question", brief="Does X hold?", scope=Scope(paths=["a"]),
              question=Question(question="Does X hold for split payments?",
                                settle=[SettleCase(description="a split-paid return", scope="a/b",
                                                   where={"payment": "split"}, probe="refund to card",
                                                   outcomes={"yes": "X holds", "no": "X is card-only"})],
                                candidates=[Candidate(label="yes", statement="X holds", entry_id="r-a")],
                                working_default="assume X", about=["r-a"], priority=0.8, opened_t=5))
    c = Entry(id="c-1", kind="contradiction", brief="Conflict", status="confirmed",
              contradiction=ContradictionInfo(entries=["r-a", "r-b"], evidence={"r-a": ["e1"], "r-b": ["e2"]}))
    for e in (q, c):
        assert validate_entry(e) == []
        assert dataclasses.asdict(entry_from_files(*entry_to_files(e))) == dataclasses.asdict(e)


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: setattr(e, "brief", "x" * 301), "max 300"),
    (lambda e: setattr(e, "brief", "two\nlines"), "one line"),
    (lambda e: setattr(e, "brief", ""), "brief is required"),
    (lambda e: setattr(e, "id", "bad/id"), "bad id"),
    (lambda e: setattr(e, "id", "../escape"), "bad id"),
    (lambda e: setattr(e, "kind", "note"), "unknown kind"),
    (lambda e: setattr(e, "status", "supported"), "unknown status"),
    (lambda e: setattr(e, "superseded_by", "r-b"), "must have status 'retired'"),
    (lambda e: setattr(e, "derived_from", ["e1", "e1"]), "duplicates"),
    (lambda e: setattr(e, "confidence", 1.5), "confidence"),
    (lambda e: setattr(e, "scope", Scope(paths=["a/b"], excludes=["c/d"])), "not strictly inside"),
    (lambda e: setattr(e, "scope", Scope(paths=["a b"])), "bad scope path"),
    (lambda e: (setattr(e, "first_seen_t", 9), setattr(e, "last_confirmed_t", 3)), "last_confirmed_t <"),
    (lambda e: setattr(e, "meta", {"x": (1, 2)}), "meta must be a JSON object"),
    (lambda e: setattr(e, "links", {"rel": ["r-a"]}), "points at itself"),
])
def test_validation_errors(mutate, needle):
    e = rule("r-a", "A brief", ["a/b"])
    assert validate_entry(e) == []
    mutate(e)
    errs = validate_entry(e)
    assert any(needle in x for x in errs), errs


def test_reference_kinds_need_payload_and_questions_need_settle():
    m = Entry(id="m-1", kind="mechanism", brief="an effect")
    assert any("opaque payload" in x for x in validate_entry(m))
    m.payload, m.payload_type = {"a": 1}, "wm/v1"
    assert validate_entry(m) == [] and m.owner == "wm"
    s = Entry(id="s-1", kind="skill", brief="a program", payload={"source": "pass"}, payload_type="skills/v1")
    assert validate_entry(s) == [] and s.owner == "skills"
    q = Entry(id="q-1", kind="question", brief="?", question=Question(question="?"))
    assert any("settle" in x for x in validate_entry(q))
    q.question.settle = [SettleCase(description="x" * 3001)]
    assert any("max 3000" in x for x in validate_entry(q))
    t = Entry(id="x-1", kind="example", brief="ex", payload=(1, 2), payload_type="t")
    assert any("payload must be JSON" in x for x in validate_entry(t))


def test_format_errors():
    md, _ = entry_to_files(rule("r-a", "A", ["a"]))
    with pytest.raises(FormatError):
        entry_from_files(md.replace("kind: rule", "kindd: rule"))
    with pytest.raises(FormatError):
        entry_from_files("id: r-a\nkind: rule\n")  # no blank line
    e = Entry(id="x-1", kind="example", brief="ex", payload={"a": 1}, payload_type="t")
    md, pj = entry_to_files(e)
    with pytest.raises(FormatError):
        entry_from_files(md, pj.replace("1", "2"))
    with pytest.raises(FormatError):
        entry_from_files(md, None)


def test_scope_relations():
    s = Scope(paths=["retail/returns"], excludes=["retail/returns/exchange"])
    assert scope_relation(s, "retail/returns") == "exact"
    assert scope_relation(s, "retail/returns/refund") == "general"
    assert scope_relation(s, "retail") == "specific"
    assert scope_relation(s, "retail/returns/exchange/x") == "excluded"
    assert scope_relation(s, "banking") is None
    assert scope_relation(s, "") == "any"
    assert scope_relation(Scope(), "anything/at/all") == "global"
    assert scope_closeness(s, "retail/returns") > scope_closeness(s, "retail/returns/refund") \
        > scope_closeness(s, "retail/returns/refund/card")
    assert norm_path(" Retail > Returns/ ") == "retail/returns" and norm_path("*") == ""
    assert common_ancestor(["a/b/c", "a/b/d", "a/b"]) == "a/b" and common_ancestor(["a", "b"]) == ""


def test_situation_match():
    s = Scope(where={"category": "jewelry", "region": ["overseas", "EU"]}, where_not={"tier": "gold"})
    assert situation_match(s, None)
    assert situation_match(s, {"category": "Jewelry"})  # region unknown -> not excluded
    assert not situation_match(s, {"category": "books"})
    assert situation_match(s, {"category": "jewelry", "region": "eu"})
    assert not situation_match(s, {"category": "jewelry", "tier": "gold"})


def test_dict_round_trip_for_other_processes():
    import json
    e = full_entry()
    d = json.loads(json.dumps(e.to_dict()))
    assert dataclasses.asdict(Entry.from_dict(d)) == dataclasses.asdict(e)
    q = Entry(id="q-1", kind="question", brief="?", question=Question(question="?", settle=[
        SettleCase(description="case")], candidates=[Candidate(label="a")]))
    assert dataclasses.asdict(Entry.from_dict(json.loads(json.dumps(q.to_dict())))) == dataclasses.asdict(q)
