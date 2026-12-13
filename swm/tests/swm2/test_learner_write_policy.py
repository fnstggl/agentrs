"""Round-2 write policy in the learner write tools (swm2.learner.tools; R2.2 hygiene, R2.3 evidence by episode,
R2.4 outcome-gated lessons): each rule refusing and accepting, through the real tools on a real repository in a
tmp dir. Procedure writes (procedure_tools) go through the same Writer and the same checks. No LLM."""
from __future__ import annotations

import types

import pytest

from swm2.knowledge import Entry, Repository, Scope
from swm2.learner import tools as T
from swm2.learner.tools import LearnContext, knowledge_tools

SCOPE = "shop/refunds"
SCORES = {"ep0001": 1.0, "ep0002": 1.0, "ep0003": 0.5, "ep0004": 0.0, "ep0005": 1.0}


@pytest.fixture
def lc(tmp_path):
    repo = Repository.init(tmp_path / "kr")
    with repo.transaction("episodes", t=0, author="learner/L0") as tx:
        for ep, sc in SCORES.items():
            tx.add(Entry(id=f"e-{ep}", kind="episode", status="confirmed", brief=f"Episode {ep}: score {sc}",
                         scope=Scope(paths=[SCOPE]), derived_from=[f"shop:{ep}:feedback", f"shop:{ep}"],
                         payload={"evidence_id": f"shop:{ep}"}, payload_type="test.episode/1",
                         meta={"score": sc, "reward": sc}))

    def resolve(eid):
        return eid.split(":")[1] in SCORES if eid.startswith("shop:") else eid in repo.view
    return LearnContext(repo=repo, wm=types.SimpleNamespace(hyps={}), resolve=resolve, level="L2", t=5,
                        episode="shop:ep0003", scope=SCOPE, session_id="test")


def tools(lc):
    return {t.name: (lambda a, t=t: t.handler(None, a)) for t in knowledge_tools(lc)}


def ev(ep, *steps):
    return [f"shop:{ep}:{s}" for s in (steps or (1,))]


def added_id(r):
    assert r.ok, r.observation
    return r.observation.split("[", 1)[1].split("]", 1)[0]


# ------------------------------------------------------------------------------------------------ R2.2 identifiers
def test_ids_in_brief_refused_unless_episode_scoped(lc):
    k = tools(lc)
    bad = k["kn_add"]({"kind": "fact", "brief": "Order 001ab000003XYZ9 was refunded twice in ep0003",
                       "evidence": ev("ep0003")})
    assert not bad.ok and bad.observation.startswith("not written [ids]") and "001ab000003XYZ9" in bad.observation
    assert len(lc.repo.view.ids(kinds=("fact",))) == 0
    ok = k["kn_add"]({"kind": "fact", "brief": "Order 001ab000003XYZ9 was refunded twice in ep0003",
                      "evidence": ev("ep0003"), "episode_scoped": True})
    e = lc.repo.view.peek(added_id(ok))
    assert e.scope.where == {"episode": ["shop:ep0003"]}
    ok2 = k["kn_add"]({"kind": "fact", "brief": "A refund issued twice is reversed by the second call",
                       "evidence": ev("ep0003")})
    assert ok2.ok, ok2.observation


# ------------------------------------------------------------------------------------------------ R2.2 duplicates
def test_restatement_merged_with_provenance(lc):
    k = tools(lc)
    first = added_id(k["kn_add"]({"kind": "rule", "brief": "Refunds above 500 USD need supervisor approval",
                                  "evidence": ev("ep0001", 2), "tags": ["refund"]}))
    lc.episode, lc.t = "shop:ep0002", 6
    r = k["kn_add"]({"kind": "fact", "brief": "Refund above 500 USD needs supervisor approval",
                     "evidence": ev("ep0002", 4)})
    assert r.ok and r.observation.startswith(f"merged into [{first}]") and "2 distinct episodes" in r.observation
    kept = lc.repo.view.peek(first)
    assert kept.evidence_for == ["shop:ep0001:2", "shop:ep0002:4"] and "shop:ep0002" in kept.derived_from
    copy_id = kept.link("merged_from")[0]
    c = lc.repo.view.peek(copy_id)
    assert c.status == "retired" and c.superseded_by == first and c.brief.startswith("Refund above")
    assert len(lc.commits) == 2  # one commit per write, the merge included


def test_probable_duplicate_asks_the_learner(lc):
    k = tools(lc)
    first = added_id(k["kn_add"]({"kind": "rule", "brief": "Refunds above 500 USD need supervisor approval first",
                                  "evidence": ev("ep0001")}))
    head = lc.repo.head
    near = {"kind": "rule", "brief": "Refunds above 900 USD need supervisor approval first", "evidence": ev("ep0002")}
    r = k["kn_add"](near)
    assert not r.ok and r.observation.startswith("not written [duplicate]") and f"[{first}]" in r.observation
    assert "different numbers" in r.observation and lc.repo.head == head
    ok = k["kn_add"]({**near, "distinct_from": [first]})
    assert ok.ok and lc.repo.view.peek(added_id(ok)).link("related") == [first]
    same = k["kn_add"]({"kind": "rule", "brief": "Supervisors approve big refunds", "evidence": ev("ep0005"),
                        "same_as": first})
    assert same.ok and same.observation.startswith(f"merged into [{first}]")


# ------------------------------------------------------------------------------------------------ R2.3
def test_promotion_counts_episodes_and_waits(lc):
    k = tools(lc)
    eid = added_id(k["kn_add"]({"kind": "fact", "brief": "Refunds post a credit note",
                                "evidence": ev("ep0001", 1, 2, 3, 4, 5, 6, 7, 8, 9)}))
    r = k["kn_confirm"]({"id": eid, "evidence": ev("ep0001", 10), "promote": True})
    assert r.ok and "NOT promoted" in r.observation and "1 distinct episode" in r.observation
    e = lc.repo.view.peek(eid)
    assert e.status == "hypothesis" and e.meta["promotion"]["state"] == "pending" and e.n_for == 10
    r = k["kn_confirm"]({"id": eid, "evidence": ev("ep0002")})  # a second episode: the pending request applies
    assert r.ok and "status confirmed" in r.observation and lc.repo.view.peek(eid).status == "confirmed"


def test_contradiction_one_question_both_sides(lc):
    k = tools(lc)
    eid = added_id(k["kn_add"]({"kind": "fact", "brief": "Refunds post a credit note", "evidence": ev("ep0001")}))
    k["kn_confirm"]({"id": eid, "evidence": ev("ep0002"), "promote": True})
    assert lc.repo.view.peek(eid).status == "confirmed"
    r1 = k["kn_contradict"]({"id": eid, "evidence": ev("ep0004", 3)})
    r2 = k["kn_contradict"]({"id": eid, "evidence": ev("ep0003", 2)})
    assert r1.ok and r2.ok
    e = lc.repo.view.peek(eid)
    assert e.status == "contradicted"  # never a confirmed entry against open counter-evidence
    qs = [q for q in e.links["questions"]]
    assert len(qs) == 1, qs
    q = lc.repo.view.peek(qs[0])
    assert q.question.state == "open" and q.meta["contradiction"]["supporting"][eid] == ["shop:ep0001:1", "shop:ep0002:1"]
    assert q.meta["contradiction"]["contradicting"] == ["shop:ep0004:3", "shop:ep0003:2"]
    r = k["kn_confirm"]({"id": eid, "evidence": ev("ep0005"), "promote": True})
    assert "NOT promoted" in r.observation and "unresolved contradiction" in r.observation
    k["kn_close_question"]({"id": qs[0], "resolution": "holds for card refunds", "evidence": ev("ep0005")})
    r = k["kn_confirm"]({"id": eid, "evidence": ev("ep0005", 2), "promote": True})
    assert "status confirmed" in r.observation


def test_widening_needs_two_episodes(lc):
    k = tools(lc)
    wide = {"kind": "fact", "brief": "Every API answers 401 when its service is not connected",
            "scope_paths": ["*"], "evidence": ev("ep0001")}
    r = k["kn_add"](wide)
    assert not r.ok and r.observation.startswith("not written [scope]")
    assert k["kn_add"]({**wide, "evidence": ev("ep0001") + ev("ep0002")}).ok
    narrow = added_id(k["kn_add"]({"kind": "fact", "brief": "Card refunds settle in three days",
                                   "evidence": ev("ep0001")}))
    r = k["kn_supersede"]({"old_id": narrow, "brief": "Refunds settle in three days",
                           "scope_paths": ["shop"], "evidence": ev("ep0005")})
    assert not r.ok and r.observation.startswith("not written [scope]")
    r = k["kn_supersede"]({"old_id": narrow, "brief": "Refunds settle in three days",
                           "scope_paths": ["shop"], "evidence": ev("ep0005") + ev("ep0002")})
    assert r.ok, r.observation


# ------------------------------------------------------------------------------------------------ R2.4
def test_outcome_lessons_need_full_score_or_contrast(lc):
    k = tools(lc)
    graded = {"kind": "rule", "brief": "Refund tasks are graded on the written credit note, not on reads"}
    r = k["kn_add"]({**graded, "evidence": ev("ep0003")})  # part-scored only
    assert not r.ok and r.observation.startswith("not written [outcome]")
    # [outcome] refusal now directs toward behavioral facts, not questions
    assert "kn_open_question" not in r.observation
    assert "behavioral fact" in r.observation or "restate" in r.observation
    r = k["kn_add"]({**graded, "evidence": ev("ep0004") + ev("ep0003")})  # failed + part-scored
    assert not r.ok and "[outcome]" in r.observation
    assert k["kn_add"]({**graded, "evidence": ev("ep0004") + ev("ep0001")}).ok  # contrast
    ex = {"kind": "example", "brief": "Worked example: read the order, refund it, email the customer"}
    assert not k["kn_add"]({**ex, "evidence": ev("ep0003")}).ok
    assert k["kn_add"]({**ex, "evidence": ev("ep0001")}).ok  # full score
    # L2 no longer opens questions; kn_open_question is blocked at the tool level
    q = k["kn_open_question"]({"question": "Are refund tasks graded on the credit note?", "settle": "a full-score "
                               "refund episode", "evidence": ev("ep0003"), "priority": 7})
    assert not q.ok and "L2 does not open questions" in q.observation
    obs = added_id(k["kn_add"]({"kind": "fact", "brief": "POST /refunds returns 201 with an empty body",
                                "evidence": ev("ep0004")}))  # an observation may come from any episode
    assert obs


def test_confirming_an_outcome_lesson_with_a_failed_episode_is_refused(lc):
    with lc.repo.transaction("legacy", t=1, author="learner/L2") as tx:  # written before the policy existed
        tx.add(Entry(id="r-legacy", kind="rule", brief="Refund tasks are graded on the written credit note",
                     scope=Scope(paths=[SCOPE]), evidence_for=ev("ep0003"), derived_from=["shop:ep0003"]))
    k = tools(lc)
    head = lc.repo.head
    r = k["kn_confirm"]({"id": "r-legacy", "evidence": ev("ep0004")})  # part-scored + failed: no full-score episode
    assert not r.ok and r.observation.startswith("not written [outcome]") and lc.repo.head == head
    r = k["kn_confirm"]({"id": "r-legacy", "evidence": ev("ep0001")})  # a full-score episode on the same scope
    assert r.ok, r.observation
    assert lc.repo.view.peek("r-legacy").evidence_for == ev("ep0003") + ev("ep0001")


def test_docket_full_merges_instead_of_refusing(lc):
    # L0 can still open questions (direct call to open_question); L2's kn_open_question tool is blocked.
    # This test verifies L0 question-opening still works and docket overflow merges/defers correctly.
    from swm2.knowledge import SettleCase, open_question
    with lc.repo.transaction("cap", t=1, author="learner/L0") as tx:
        for i in range(24):
            open_question(tx, f"Question number {i} about refunds?", scope=SCOPE, priority=0.9,
                          settle=[SettleCase(description="an episode")])
    with lc.repo.transaction("one-more", t=2, author="learner/L0") as tx:
        q = open_question(tx, "Does the refund API accept partial amounts?", scope=SCOPE, priority=0.1,
                          settle=[SettleCase(description="a partial refund")], overflow="defer")
    assert q.question is not None and q.question.state == "deferred"
    # L2 kn_open_question tool is blocked regardless of docket state
    k = tools(lc)
    r = k["kn_open_question"]({"question": "Another question from L2", "settle": "some observation"})
    assert not r.ok and "L2 does not open questions" in r.observation


# ------------------------------------------------------------------------------------------------ procedures
def test_procedure_writes_go_through_the_same_policy(lc):
    pt = pytest.importorskip("swm2.learner.procedure_tools")
    proc = {t.name: t for t in pt.procedure_tools(lc)}["kn_write_procedure"]

    def write(**a):
        return proc.handler(None, a)
    bad = write(brief="After 001ab000003XYZ9 is read, refund it", trigger="reads >= 1 and writes == 0",
                evidence=ev("ep0001"), id="p-a")
    assert not bad.ok and "[ids]" in bad.observation and "p-a" not in lc.repo.view
    graded = write(brief="Refunds are graded on writes: write once the order is known",
                   trigger="reads >= 2 and writes == 0", evidence=ev("ep0004"), id="p-b")
    assert not graded.ok and "[outcome]" in graded.observation
    ok = write(brief="Write the refund once the order is known", trigger="reads >= 2 and writes == 0",
               evidence=ev("ep0001"), id="p-c")
    assert ok.ok, ok.observation
    dup = write(brief="Write refunds once the order is known", trigger="reads >= 3 and writes == 0",
                evidence=ev("ep0002"), id="p-d")
    assert not dup.ok and "[duplicate]" in dup.observation and "[p-c]" in dup.observation
    other = write(brief="Email the customer after every refund", trigger="writes >= 1", evidence=ev("ep0002"),
                  id="p-e")
    assert other.ok, other.observation
    r = tools(lc)["kn_confirm"]({"id": "p-c", "evidence": ev("ep0001", 4), "promote": True})
    assert "NOT promoted" in r.observation  # evidence counted by episode for procedures too
    r = tools(lc)["kn_confirm"]({"id": "p-c", "evidence": ev("ep0002"), "promote": True})
    assert "status confirmed" in r.observation


def test_public_helper_names_and_aliases():
    assert T._Writer is T.Writer and T._scope is T.scope_of and T._ids is T.ids_of
    assert T._obj is T.obj_schema and T._one_line is T.one_line
    assert T.ids_of(["a", " ", "b"]) == ["a", "b"] and T.one_line("a\n b") == "a b"
