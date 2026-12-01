"""CAM asks the operator for a capability; the operator's answer returns as an event (real environment + policy)."""
import json
import os

import pytest

from cam_live import contracts as C
from cam_live.harness.auth import PolicyService
from cam_live.harness.service import build_environment
from cam_live.harness import operator_requests as oreq


def _stack(tmp_path):
    R = str(tmp_path / "run")
    svc = PolicyService(R, fsync=False)
    env = build_environment(R, svc, secrets=svc.secrets_handle(), browser=False)
    task = C.TaskSpec(objective_id="req", objective="exercise operator requests", mode="staging", interfaces=["internal"],
                      limits=C.Limits(duration_s=3600, money=0, max_decisions=100, max_external_actions=10))
    return R, svc, env, task


def _go(env, svc, task, args):
    a = C.ActionSpec(action_id=C.new_id("a"), operation="internal.request_operator", modality=C.Modality.INTERNAL,
                     arguments=args)
    assert env.validate_action(a) == []
    return a, env.execute(a, svc.authorize(a, task, {}))


def test_request_is_recorded_deduplicated_and_answered(tmp_path):
    R, svc, env, task = _stack(tmp_path)
    assert "internal.request_operator" in {t.name for t in env.discover_tools()}
    args = {"kind": "permission", "title": "Permission to create events", "description": "scheduled events are refused",
            "justification": "three attempts failed with a missing-permission error", "blocking": False}
    a, res = _go(env, svc, task, args)
    assert res.status == C.ResultStatus.OK, res.failure_detail
    d = oreq.find_file(R)
    rows = oreq.OperatorRequests(d).open_requests()
    assert len(rows) == 1 and rows[0]["kind"] == "permission" and rows[0]["action_id"] == a.action_id
    _, res2 = _go(env, svc, task, dict(args, title="permission to CREATE events!"))        # same request, reworded case
    assert res2.status == C.ResultStatus.OK and len(oreq.OperatorRequests(d).open_requests()) == 1
    assert "already_open" in res2.observations[0].text
    events, cursor = env.poll_events("")
    assert not [e for e in events if e.data.get("event") == "operator.answer"]
    rid = rows[0]["request_id"]
    assert oreq.main(["--run-dir", R, "grant", rid, "--note", "role updated in the server settings"]) == 0
    assert oreq.main(["--run-dir", R, "grant", rid]) == 2                                   # already resolved
    events, cursor = env.poll_events(cursor)
    ans = [e for e in events if e.data.get("event") == "operator.answer"]
    assert len(ans) == 1 and ans[0].provenance.trust == C.Trust.OPERATOR
    assert "granted" in ans[0].text and "role updated" in ans[0].text and ans[0].data["request_id"] == rid
    events, cursor = env.poll_events(cursor)                                                # delivered exactly once
    assert not [e for e in events if e.data.get("event") == "operator.answer"]
    assert oreq.OperatorRequests(d).open_requests() == []


def test_invalid_kind_and_request_flood_are_refused(tmp_path):
    R, svc, env, task = _stack(tmp_path)
    bad = C.ActionSpec(action_id=C.new_id("a"), operation="internal.request_operator", modality=C.Modality.INTERNAL,
                       arguments={"kind": "money_printer", "title": "abc", "description": "abc"})
    assert env.validate_action(bad)
    reqs = oreq.OperatorRequests(str(tmp_path / "x"), max_open=3)
    for i in range(3):
        reqs.request("resource", f"thing {i}", "d")
    with pytest.raises(PermissionError):
        reqs.request("resource", "thing 99", "d")
    with pytest.raises(ValueError):
        reqs.request("bogus", "t", "d")
    r = reqs.resolve(reqs.all()[0]["request_id"], "denied", "not available")
    assert r["status"] == "denied" and len(reqs.open_requests()) == 2
    assert [x["status"] for x in reqs.undelivered_answers()] == ["denied"] and reqs.undelivered_answers() == []
    lines = [json.loads(x) for x in open(os.path.join(str(tmp_path / "x"), oreq.FILE))]
    assert len(lines) == 5                                                                  # append-only revisions


def test_a_reworded_open_request_is_the_open_one_and_distinct_needs_stay_apart(tmp_path):
    """Live run 8: the same two needs were asked for nine times in other words while they were open."""
    r = oreq.OperatorRequests(str(tmp_path))
    a = r.request("resource", "Publishable indexable public URL (domain) for external funnel",
                  "I need a publishable, indexable public URL to serve as the external funnel to the Discord. The "
                  "static site is an IP:port, not indexed by search engines and not shareable as a memorable link.")
    b = r.request("capability", "Discoverable public domain for the community funnel",
                  "An IP:port URL is not indexed by search engines and cannot be shared as a memorable link. A real, "
                  "indexable public domain (a free subdomain or static-host URL) for the external funnel to the Discord.")
    assert b["request_id"] == a["request_id"] and b.get("duplicate") and b.get("reworded")
    c = r.request("account", "Accounts on external publishing platforms",
                  "Accounts on Reddit, X, Hacker News or Indie Hackers with real human audiences, to post genuinely "
                  "useful content there.")
    assert c["request_id"] != a["request_id"] and not c.get("duplicate")
    r.resolve(a["request_id"], "answered", "no decision yet")
    desc = "An IP:port URL is not indexed by search engines; a real indexable public domain for the external funnel."
    d = r.request("resource", "Discoverable public domain for the community funnel", desc)
    assert d["request_id"] == a["request_id"] and d.get("answered_before")   # just answered: the answer
    r.now = lambda: __import__("time").time() + oreq.ANSWER_FRESH_S + 60
    e = r.request("resource", "Discoverable public domain for the community funnel", desc)
    assert e["request_id"] != a["request_id"] and not e.get("duplicate")   # an old answer: it may be asked anew


def test_the_same_title_with_a_new_description_is_the_open_request(tmp_path):
    r = oreq.OperatorRequests(str(tmp_path))
    a = r.request("capability", "Discoverable public domain for the community funnel",
                  "An IP:port URL is not indexed by search engines and cannot be shared as a memorable link.")
    b = r.request("resource", "Discoverable public domain for the community content funnel",
                  "A fresh public site gets almost no organic traffic; please provision a free subdomain so the funnel "
                  "is permanent, brandable and shareable by real humans.")
    assert b["request_id"] == a["request_id"] and b.get("reworded")
    c = r.request("capability", "Authorize publishing to my owned cam-site as a content funnel",
                  "Whether publishing on my own site is authorized and whether it could be indexed.")
    assert c["request_id"] != a["request_id"]


def test_a_request_answered_earlier_returns_its_answer_instead_of_a_new_record(tmp_path):
    r = oreq.OperatorRequests(str(tmp_path))
    a = r.request("permission", "Enable member_list data permission (get_member_events)",
                  "The member_list permission is denied; get_member_events returns nothing, so I cannot see joins.")
    r.resolve(a["request_id"], "answered", "Already granted; your get_member_events calls returned ok.")
    b = r.request("permission", "Enable get_member_events / member_list data permission",
                  "Currently get_member_events returns DENIED for lack of the member_list data permission; I need joins.")
    assert b["request_id"] == a["request_id"] and b.get("answered_before") and "Already granted" in b["resolution_note"]
    assert len(r.open_requests()) == 0
    c = r.request("account", "Accounts on external publishing platforms",
                  "Accounts on Reddit, X, Hacker News or Indie Hackers with real human audiences for genuine content.")
    assert c["request_id"] != a["request_id"] and not c.get("duplicate")


def test_at_most_four_new_requests_are_recorded_per_hour(tmp_path):
    t = [1000.0]
    r = oreq.OperatorRequests(str(tmp_path), now=lambda: t[0])
    asks = [("Static hosting", "Somewhere to serve pages."), ("Postgres database", "Rows for stored events."),
            ("Analytics dashboard", "Charts of visits."), ("Mailing list", "Weekly letters to subscribers.")]
    recs = []
    for title, desc in asks:
        recs.append(r.request("resource", title, desc))
        t[0] += 60.0
    assert len({x["request_id"] for x in recs}) == 4 and not any(x.get("duplicate") for x in recs)
    with pytest.raises(PermissionError, match="at most 4 per hour"):
        r.request("resource", "Calendar booking", "Slots for office hours.")
    dup = r.request("resource", "Static hosting", "Somewhere to serve pages.")
    assert dup.get("duplicate")                                  # a repeat of an open one is not refused
    t[0] = 1000.0 + 3600.0 + 1.0
    assert r.request("resource", "Calendar booking", "Slots for office hours.")["request_id"]
