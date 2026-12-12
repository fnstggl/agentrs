"""Pipeline mechanics on a bare harness (repository with the write policy enforced, synthetic API episodes)."""
import json

import pytest
from swm.llm import ChatResult, Usage
from xp_helpers import PEOPLE, Harness, ep_fix, ep_note, ep_task, lookup, raw, instruction, account, call

from swm2.experience import POINTS, VERSION, experience_id, experiences_for, extract, render
from swm2.experience.audit import audit, main as audit_main
from swm2.experience.extract import (SKIP_FAILED_NO_CAUSE, SKIP_FAILED_NO_ERRORS, reusable_part)
from swm2.experience.store import job_id
from swm2.knowledge.hygiene import identifier_tokens


class Crash(BaseException):
    """A simulated kill: not an Exception, so nothing in the pipeline handles it."""


def crash_at(point, fired):
    def fault(name):
        if name == point and not fired:
            fired.append(name)
            raise Crash(name)
    return fault


# ------------------------------------------------------------------------------------------------ extraction
def test_positive_experience_is_structured_and_parameterized(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    p = e.payload
    assert e.kind == "example" and e.payload_type == "swm3.experience/1" and p["polarity"] == "positive"
    assert p["env"] == "crm" and p["services"] == ["fakecrm"] and "tasks" in p["entities"]
    keys = [s["key"] for s in p["pattern"]]
    assert keys == ["get_fakecrm/v3/contacts", "post_fakecrm/v3/tasks"]  # the lookup the write needs, then the write
    assert p["exploration"]["keys"] == {"get_fakecrm/v3/accounts/{id}": 1, "search_api": 1}  # noise, counted only
    write = p["pattern"][1]
    cid = write["args"]["body"]["contact_id"]
    assert cid.startswith("<id_") and write["args"]["body"]["priority"] == "HIGH"  # constant kept, id slotted
    slot = p["slots"][cid[1:-1]]
    assert slot == {"type": "id", "from": {"step": 0, "field": "results[].id"}}  # value flow: bound to the lookup
    assert cid[1:-1] in p["pattern"][0]["yields"]
    email = p["pattern"][0]["args"]["params"]["email"]
    assert p["slots"][email[1:-1]] == {"type": "email", "from": "instruction"}
    assert p["slots"][write["args"]["body"]["due"][1:-1]]["type"] == "date"
    assert p["consequences"]["score"] == 1.0 and write["returns"] == ["id", "status"]
    assert p["sources"][0]["episode"] == "crm:ep0001" and p["sources"][0]["transitions"] == ["crm:ep0001:1", "crm:ep0001:3"]
    assert p["support"] == 1 and e.status == "hypothesis" and e.evidence_for == ["crm:ep0001"]


def test_near_duplicates_one_record_support_two_and_association(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b", extra=[account(PEOPLE["c"])]))  # other ids, names, dates; one more exploratory read
    (e,) = h.exps()
    assert e.payload["support"] == 2 and [s["episode"] for s in e.payload["sources"]] == ["crm:ep0001", "crm:ep0002"]
    assert e.status == "confirmed"  # two distinct full-score episodes: the promotion check passes
    (a,) = h.xp.files.associations()
    assert a == {"episode_id": "crm:ep0002", "experience_id": e.id, "reason": "same_pattern_signature",
                 "signature": e.payload["signature"]}
    assert h.xp.files.outcome("crm:ep0002")["results"][0]["outcome"] == "associated"


def test_different_write_pattern_two_records(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_note(2, "a"))
    assert len(h.exps()) == 2 and not h.xp.files.associations()
    assert len({e.payload["signature"] for e in h.exps()}) == 2


def test_no_identifier_leaks_into_pattern_brief_or_rendering(tmp_path):
    h = Harness(tmp_path)
    for n, (kind, who) in enumerate([(ep_task, "a"), (ep_task, "b"), (ep_note, "c")], 1):
        h.run(kind(n, who))
    h.run(ep_fix(4, "c", 1.0))
    concrete = [v for p in PEOPLE.values() for v in p.values()] + [w for p in PEOPLE.values() for w in p["name"].split()]
    assert len(h.exps()) == 2  # the corrected run made the same writes as the task runs: one record, support 3
    for e in h.exps():
        public = "\n".join([e.brief, render(e.payload, 2000), json.dumps(reusable_part(e.payload))])
        for v in concrete:
            assert v not in public, (e.id, v)
        assert "ep000" not in e.brief and not identifier_tokens(e.brief)
        assert not identifier_tokens(e.payload["goal"])
        for hit in experiences_for(h.repo, "create a follow-up task for a contact", "crm/deals", 5):
            assert all(v not in render(hit, 300) for v in concrete)


def test_failed_episode_with_error_then_fix_is_a_labelled_negative(tmp_path):
    h = Harness(tmp_path)
    out = extract(ep_fix(1, "a", 0.5))
    (c,) = out["experiences"]
    assert out["polarity"] == "negative" and c["polarity"] == "negative" and c["cause"] == "error_fix"
    assert [s["role"] for s in c["pattern"]] == ["fails", "works"]
    pf = c["pitfalls"][0]
    assert pf["error"]["code"] == 422 and PEOPLE["a"]["contact"] not in pf["error"]["message"]
    assert pf["fix"]["kind"] == "args_changed" and pf["fix"]["added"] == ["body.contact_id"] \
        and pf["fix"]["removed"] == ["body.contact"]
    # alone, a failed episode may not back an ``example`` (outcome gate): the experience is held, not dropped
    h.run(ep_fix(1, "a", 0.5))
    assert not h.exps() and len(h.xp.files.held()) == 1
    r = h.xp.files.outcome("crm:ep0001")["results"][0]
    assert (r["polarity"], r["outcome"], r["reason"]) == ("negative", "held", "outcome_gate_needs_full_score_contrast")
    # a full-score episode with the same error -> fix is the contrast the gate asks for: the hold is released
    h.run(ep_fix(2, "b", 1.0))
    (neg,) = h.exps("negative")
    assert neg.id == experience_id(c["signature"]) and "negative" in neg.tags and neg.brief.startswith("Pitfall")
    assert [(s["episode"], s["role"]) for s in neg.payload["sources"]] == [("crm:ep0001", "origin")]
    assert [(s["episode"], s["role"]) for s in neg.payload["contrast"]] == [("crm:ep0002", "contrast")]
    assert neg.evidence_for == ["crm:ep0001", "crm:ep0002"]
    assert not h.xp.files.held() and h.xp.files.outcome("crm:ep0001")["results"][0]["outcome"] == "created"
    (pos,) = h.exps("positive")  # polarity separates records: the full-score run has its own positive experience
    assert pos.id != neg.id and pos.payload["pitfalls"][0]["signature"] == c["signature"]


def test_failed_episode_without_causal_information_is_skipped_with_reason(tmp_path):
    h = Harness(tmp_path)
    p = PEOPLE["a"]
    h.run(raw(1, instruction(p), [lookup(p), account(p)], 0.3))  # nothing errored: no cause to learn from
    denied = call("GET", "billing/invoices", ok=False, obs={"error": {"code": 401, "message": "not connected"}})
    h.run(raw(2, instruction(p), [lookup(p), denied, account(p)], 0.0))  # a failed read, never corrected, not last
    assert not h.exps() and not h.xp.files.held()
    assert h.xp.files.outcome("crm:ep0001")["skip_reason"] == SKIP_FAILED_NO_ERRORS
    assert h.xp.files.outcome("crm:ep0002")["skip_reason"] == SKIP_FAILED_NO_CAUSE
    assert [j["state"] for j in h.jobs()] == ["done", "done"]
    term = call("POST", "tasks", body={"contact_id": p["contact"]}, ok=False, obs={"error": {"code": 500, "message": "x"}})
    (c,) = extract(raw(3, instruction(p), [lookup(p), term], 0.0))["experiences"]  # an identifiable terminal failure
    assert c["cause"] == "terminal_failure" and c["pitfalls"][0]["terminal"]


# ------------------------------------------------------------------------------------------------ durability
@pytest.mark.parametrize("point", POINTS)
def test_kill_at_every_step_boundary_completes_exactly_once(tmp_path, point):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    fired = []
    h2 = h.restart(fault=crash_at(point, fired))
    r2 = ep_task(2, "b")
    h2.l0(r2)
    with pytest.raises(Crash):
        h2.xp.record(r2)
        h2.xp.drain()
    assert fired == [point]
    h3 = h.restart()  # a new process
    h3.xp.recover()
    (e,) = h3.exps()
    assert e.payload["support"] == 2 and [s["episode"] for s in e.payload["sources"]] == ["crm:ep0001", "crm:ep0002"]
    assert e.evidence_for == ["crm:ep0001", "crm:ep0002"]
    assert [(j["episode_id"], j["state"]) for j in h3.jobs()] == [("crm:ep0001", "done"), ("crm:ep0002", "done")]
    assert len(h3.xp.files.associations()) == 1 and h3.xp.files.outcome("crm:ep0002")["results"][0]["outcome"] == "associated"
    assert audit(tmp_path, h3.repo)["ok"]
    head = h3.repo.head
    assert h3.restart().xp.recover()["done"] == [] and h3.repo.head == head  # nothing left to do


def test_duplicate_events_create_no_duplicate_record(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.run(r)
    head = h.repo.head
    assert h.xp.record(r) == {"episode": "crm:ep0001", "duplicate": True, "jobs_created": []}
    assert h.xp.drain()["done"] == []
    assert h.xp._extract_job(r)["results"] == [{"experience_id": h.exps()[0].id, "outcome": "created"}]  # redelivery
    job = h.jobs()[0]
    assert job["id"] == job_id("crm:ep0001", "extract", VERSION) and len(h.jobs()) == 1
    job.update(state="pending")  # a completion event that was lost: the job runs again
    h.xp.files.save_job(job)
    assert h.xp.drain()["done"] == [job["id"]]
    (e,) = h.exps()
    assert e.payload["support"] == 1 and len(e.payload["sources"]) == 1 and h.repo.head == head


def test_failed_job_is_retryable_with_attempts_and_reason(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.xp.record(r)  # L0 has not written the episode entry: the outcome gate cannot see a full score
    assert h.xp.drain()["failed"]
    (job,) = h.jobs()
    assert (job["state"], job["attempts"], job["retryable"]) == ("failed", 1, True) and "outcome" in job["reason"]
    assert not h.exps()  # the gate was not bypassed
    h.l0(r)
    assert h.xp.drain()["done"] == [job["id"]] and len(h.exps()) == 1 and h.jobs()[0]["attempts"] == 2


def test_done_job_is_reopened_when_the_repository_was_moved_back(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    head = h.repo.head
    h.run(r)
    assert len(h.exps()) == 1
    h.repo.restore(head, mode="reset")  # what SWMv2 does on resume when a task was killed before its checkpoint
    h2 = h.restart()
    assert not h2.exps()
    rep = h2.xp.recover()
    assert len(rep["reopened"]) == 1 and len(h2.exps()) == 1 and h2.exps()[0].payload["support"] == 1


def test_records_of_unknown_episodes_are_parked_or_adopted(tmp_path):
    for mode, sub in ((False, "park"), (True, "adopt")):
        h = Harness(tmp_path / sub)
        h.xp.record(ep_task(1, "a"))  # killed before L0 and before the checkpoint: the system does not know ep0001
        h2 = Harness(tmp_path / sub, recover_orphans=mode)
        h2.xp._known = lambda ev: False
        rep = h2.xp.recover()
        if not mode:
            assert len(rep["parked"]) == 1 and not h2.jobs() and not h2.exps()
            assert len(list((tmp_path / sub / "experience" / "orphans").glob("ep0001.*.json"))) == 1
        else:
            (ev,) = rep["adopted"]
            (e,) = h2.exps()
            assert ev.startswith("crm:ep0001-k") and e.evidence_for == [ev] and h2.xp.resolves(ev + ":1")
            assert not h2.xp.resolves("crm:ep0001") and h2.repo.get("e-" + ev.split(":")[1]).meta["recovered"]
            assert h2.restart(recover_orphans=True).xp.recover()["adopted"] == []


# ------------------------------------------------------------------------------------------------ enrichment
class FakeLearner:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        text = self.answers.pop(0)
        return ChatResult(text if isinstance(text, str) else json.dumps(text), "", Usage(calls=1), {}, [])


GOOD = {"goal": "Create a follow-up task for a contact found by email",
        "applies_when": [{"claim": "The contact is looked up by email before the task is created",
                          "evidence": ["crm:ep0001:1", "crm:ep0001:3"]}], "exceptions": []}
BAD = {
    "not_json": "Sure! Here is the enrichment you asked for.",
    "wrong_shape": {"goal": "Create a task", "applies_when": "always"},
    "unknown_evidence": {**GOOD, "applies_when": [{"claim": "The contact is looked up by email", "evidence": ["crm:ep0001:99"]}]},
    "no_evidence": {**GOOD, "applies_when": [{"claim": "The contact is looked up by email", "evidence": []}]},
    "exception_without_failure": {**GOOD, "exceptions": [{"claim": "The tasks call fails for a contact",
                                                         "evidence": ["crm:ep0001:3"]}]},
    "ungrounded_claim": {**GOOD, "applies_when": [{"claim": "Invoices older than ninety days require manager approval",
                                                   "evidence": ["crm:ep0001:3"]}]},
    "action_not_cited": {**GOOD, "applies_when": [{"claim": "The contact email goes to post_fakecrm/v3/notes",
                                                   "evidence": ["crm:ep0001:1"]}]},
    "identifier": {**GOOD, "goal": "Create a follow-up task for the contact dana.whitfield@northwind.example"},
    "ungrounded_goal": {**GOOD, "goal": "Reconcile quarterly ledger balances across subsidiaries"},
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_malformed_or_unsupported_enrichment_is_rejected_and_minimum_record_kept(tmp_path, name):
    llm = FakeLearner(BAD[name], GOOD)
    h = Harness(tmp_path, enrich=True, learner_llm=llm)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    job = next(j for j in h.jobs() if j["kind"] == "enrich")
    assert llm.calls == 1 and (job["state"], job["attempts"], job["retryable"]) == ("failed", 1, True)
    assert job["reason"].startswith("EnrichmentRejected")
    assert "enrichment" not in e.payload and e.payload["support"] == 1 and "Applies when" not in e.body
    assert next(j for j in h.jobs() if j["kind"] == "extract")["state"] == "done"
    h.xp.drain()  # the retry gets a supported answer
    (e2,) = h.exps()
    assert llm.calls == 2 and e2.payload["enrichment"]["goal"] == GOOD["goal"] and "Applies when" in e2.body
    assert e2.payload["enrichment"]["source"] == "crm:ep0001" and e2.brief == e.brief
    assert {k: v for k, v in e2.payload.items() if k != "enrichment"} == e.payload
    assert next(j for j in h.jobs() if j["kind"] == "enrich")["state"] == "done"
    assert h.xp.drain()["done"] == [] and llm.calls == 2


def test_enrichment_waits_for_a_learner_and_gives_up_after_its_attempts(tmp_path):
    h = Harness(tmp_path, enrich=True)  # no learner LLM
    h.run(ep_task(1, "a"))
    job = next(j for j in h.jobs() if j["kind"] == "enrich")
    assert (job["state"], job["attempts"], job["reason"]) == ("pending", 0, "no_learner_llm") and len(h.exps()) == 1
    llm = FakeLearner(*["nope"] * 5)
    h2 = h.restart(learner_llm=llm)
    for _ in range(5):
        h2.xp.drain()
    job = next(j for j in h2.jobs() if j["kind"] == "enrich")
    assert llm.calls == 3 and (job["state"], job["attempts"], job["retryable"]) == ("failed", 3, False)
    assert "enrichment" not in h2.exps()[0].payload


def test_enrichment_has_its_own_call_budget(tmp_path):
    llm = FakeLearner(*["nope"] * 9)
    h = Harness(tmp_path, enrich=True, learner_llm=llm, enrich_calls_per_drain=1)
    for n, kind in ((1, ep_task), (2, ep_note)):
        r = kind(n, "a")
        h.l0(r)
        h.xp.record(r)
    h.xp.drain()
    assert llm.calls == 1 and sorted(j["reason"][:19] for j in h.jobs() if j["kind"] == "enrich") == \
        ["EnrichmentRejected:", "enrich_budget_spent"]


# ------------------------------------------------------------------------------------------------ serving, audit
def test_experiences_for_scores_and_render_fits_budget(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    h.run(ep_note(3, "c"))
    hits = experiences_for(h.repo, "Create a follow-up task for a contact", "crm/deals", 2)
    assert len(hits) == 2 and hits[0].score > hits[1].score and hits[0].support == 2
    # audit round 2 (XP2-R2): relevance ("lexical") is reported with its two parts, structure and keywords
    assert "post_fakecrm/v3/tasks" in render(hits[0], 400) and set(hits[0].components) == {
        "lexical", "structure", "keywords", "scope", "support"}
    assert experiences_for(h.repo, "Create a follow-up task", "billing/invoices", 5) == []  # disjoint scope
    for budget in (400, 120, 60, 25):
        assert len(render(hits[0], budget)) // 4 <= budget
    text = render(hits[0], 400)
    assert text.startswith("Goal: ") and "Steps:" in text and "<id_" in text and "from step 1" in text


def test_audit_invariant(tmp_path, capsys):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    h.run(raw(3, "Reply done.", [], 1.0))  # full score without any action: an explicit skip
    rep = audit(tmp_path)
    assert rep["ok"] and rep["full_score_episodes"] == 3
    assert rep["accounted"] == {"own": 1, "association": 1, "skip": 1} and rep["skips_by_reason"] == {"no_successful_actions": 1}
    assert audit_main([str(tmp_path)]) == 0
    # a full-score episode that nothing accounts for
    r4 = ep_note(4, "c")
    h.l0(r4)
    h.xp.record(r4)
    bad = audit(tmp_path)
    assert not bad["ok"] and bad["violations"] == [
        {"episode": "crm:ep0004", "problem": "job_not_done", "state": "pending", "reason": ""},
        {"episode": "crm:ep0004", "problem": "unaccounted", "own": [], "association": [], "skip_reason": None}]
    assert audit_main([str(tmp_path)]) == 1
    h.xp.drain()
    assert audit(tmp_path)["ok"]
    # an association the store cannot show a record for
    (tmp_path / "experience" / "associations").joinpath(
        next(p.name for p in (tmp_path / "experience" / "associations").iterdir())).unlink()
    assert [v["problem"] for v in audit(tmp_path)["violations"]] == ["association_record_missing"]
    capsys.readouterr()
