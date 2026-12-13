"""Regression tests: the review-4 RE-CHECK probes (``swm/archaeology/P2_review4_skills.md`` §8.2, §8.5-8.6).

Source: ``swm/archaeology/raw/P2_review4_skills/recheck_probe.py`` (N1-N9) and ``recheck_probe_mime.py`` (N10); read,
not modified; the probes' synthetic logs are copied here with their labels. The end-to-end probe ``elem_e2e.py`` is
in test_swm2_skills_review4_elem_e2e.py. The lead's four fixes (§8.6):

1. a list-element field is bound to the validated POSITION (``index`` {k: i}: the k-th write of the run used
   element i on every validated run); otherwise it is loose (advise) -- N3;
2. the element fields of one write share one position; with a ``count_param`` each position is used once -- N4;
3. a value seen in an earlier response is ``observed`` (any length, matched case-folded like the AB normaliser) or
   ``unbound``, never ``free`` -- N2, N10;
4. a run's own earlier writes are never lookup sources, and a value the run wrote is never "looked up" -- N5.

N1 (a ``pos`` slot binds a position in the list, not the item's identity) is NOT changed: the lead scoped the
contract to accidental generalisation errors (LEDGER 8ddbe2e, C); the test records the behaviour. No environment
except N10 (the real AB normaliser, no simulator call), no LLM call, $0.

    cd /home/user/agentrs && PYTHONPATH=swm/src python -m pytest -q swm/tests/swm2/skills/test_swm2_skills_review4_recheck.py
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from swm2.skills.contract import ContractChecker, build_contract, loose_fields  # noqa: E402

POST = "https://slack.com/api/chat.postMessage"
LIST = "https://slack.com/api/conversations.list"
SEND = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"


def norm(action, args):
    url = re.sub(r"^https?://", "", str(args.get("url", "")).split("?")[0])
    m = str(args.get("method", "GET")).upper()
    return {"key": f"{m} {url}", "method": m, "url": url, "params": args.get("params") or {},
            "body": args.get("body") or {}}


def key(method, url):
    return norm("api_fetch", {"method": method, "url": url})["key"]


def ev(method, url, body=None, params=None, obs="", ok=True):
    a = {"method": method, "url": url}
    if body is not None:
        a["body"] = body
    if params is not None:
        a["params"] = params
    return {"action": "api_fetch", "args": a, "verdict": "executed", "ok": ok, "write": method != "GET",
            "obs": obs if isinstance(obs, str) else json.dumps(obs), "key": key(method, url)}


class Use:
    """Drive a ContractChecker the way EffectBroker does (recheck_probe.py ``Use``)."""

    def __init__(self, c, args, caps):
        self.ck = ContractChecker(c, args, caps, norm)

    def read(self, url, obs, params=None):
        a = {"method": "GET", "url": url, **({"params": params} if params is not None else {})}
        self.ck.record("api_fetch", a, True, json.dumps(obs), False, key("GET", url))

    def write(self, url, body, obs=None, method="POST"):
        a = {"method": method, "url": url, "body": body}
        why = self.ck.check("api_fetch", a, key(method, url))
        if not why:
            self.ck.record("api_fetch", a, True, json.dumps(obs or {"ok": True}), True, key(method, url))
        return why


CAPS = [key("POST", POST), key("GET", LIST)]


def test_N1_pos_slot_binds_the_position_not_the_item():
    """Documented limitation (not one of the four fixes): a strict ``pos`` slot follows the list position."""
    def case(team, chans, target):
        return [ev("GET", LIST, params={"limit": 200}, obs={"channels": chans}),
                ev("POST", POST, body={"channel": target, "text": "t-" + team})]
    c = build_contract([("A", {"team": "alpha", "text": "t-alpha"}, case("alpha", [{"id": "C_A1"}, {"id": "C_GEN"}], "C_A1")),
                        ("B", {"team": "beta", "text": "t-beta"}, case("beta", [{"id": "C_B1"}, {"id": "C_GEN"}], "C_B1"))],
                       CAPS, norm)
    assert c["writes"][CAPS[0]]["fields"]["body.channel"]["strict"]
    res = {}
    for tgt in ("C_GEN", "C_A1"):
        u = Use(c, {"team": "alpha", "text": "t-alpha"}, CAPS)
        u.read(LIST, {"channels": [{"id": "C_GEN"}, {"id": "C_A1"}]}, params={"limit": 200})
        res[tgt] = u.write(POST, {"channel": tgt, "text": "t-alpha"})
    assert res["C_GEN"] == "" and "was not read earlier" in res["C_A1"]


def test_N2_short_looked_up_values_are_bound_not_free():
    ASG = "https://example.zendesk.com/api/v2/tickets/T100"
    USERS = "https://example.zendesk.com/api/v2/users"
    caps = [key("PUT", ASG), key("GET", USERS)]

    def case(uid, users):
        return [ev("GET", USERS, obs={"users": users}),
                ev("PUT", ASG, body={"ticket": {"assignee_id": uid, "comment": "c"}})]
    for ids, bad in (((12, 34, 99), (99, 77)), (("u1", "u3", "u9"), ("u9", "zz"))):
        a, b, admin = ids
        c = build_contract([("A", {"comment": "c"}, case(a, [{"id": a}, {"id": admin}])),
                            ("B", {"comment": "c"}, case(b, [{"id": b}, {"id": admin}]))], caps, norm)
        rule = c["writes"][caps[0]]["fields"]["body.ticket.assignee_id"]
        assert rule["kind"] == "observed" and rule["strict"], rule
        for target, allowed in ((a, True), (bad[0], False), (bad[1], False)):
            u = Use(c, {"comment": "c"}, caps)
            u.read(USERS, {"users": [{"id": a}, {"id": admin}]})
            assert (u.write(ASG, {"ticket": {"assignee_id": target, "comment": "c"}}, method="PUT") == "") is allowed, \
                (ids, target)


def test_N3_a_single_element_write_is_bound_to_the_validated_position():
    caps = [key("POST", POST)]
    c = build_contract([("A", {"channels": ["C_PRIMARY_A", "C_EXEC"], "text": "x"},
                         [ev("POST", POST, body={"channel": "C_PRIMARY_A", "text": "x"})]),
                        ("B", {"channels": ["C_PRIMARY_B", "C_BOARD"], "text": "x"},
                         [ev("POST", POST, body={"channel": "C_PRIMARY_B", "text": "x"})])], caps, norm)
    rule = c["writes"][caps[0]]["fields"]["body.channel"]
    assert rule["mode"] == "elem" and rule["index"] == {"0": 0} and loose_fields(c) == {}
    u = Use(c, {"channels": ["C_PRIMARY", "C_EXEC"], "text": "x"}, caps)
    assert "validated: position 0" in u.write(POST, {"channel": "C_EXEC", "text": "x"})
    assert Use(c, {"channels": ["C_PRIMARY", "C_EXEC", "C_Z"], "text": "x"}, caps).write(
        POST, {"channel": "C_PRIMARY", "text": "x"}) == ""
    # no position common to the validated runs (0 or -2 on A, 1 or -1 on B): loose (advise), membership only
    c2 = build_contract([("A", {"channels": ["C_A", "C_X"], "text": "x"}, [ev("POST", POST, body={"channel": "C_A", "text": "x"})]),
                         ("B", {"channels": ["C_Y", "C_B"], "text": "x"}, [ev("POST", POST, body={"channel": "C_B", "text": "x"})])],
                        caps, norm)
    assert loose_fields(c2) == {caps[0]: ["body.channel"]}


def test_N4_zipped_list_arguments_stay_paired():
    caps = [key("POST", SEND)]

    def case(rs, ms):
        return [ev("POST", SEND, body={"to": r, "text": m}) for r, m in zip(rs, ms)]
    c = build_contract([("A", {"recipients": ["a@x", "b@x"], "notes": ["note for a", "note for b"]},
                         case(["a@x", "b@x"], ["note for a", "note for b"])),
                        ("B", {"recipients": ["c@x", "d@x", "e@x"], "notes": ["note c", "note d", "note e"]},
                         case(["c@x", "d@x", "e@x"], ["note c", "note d", "note e"]))], caps, norm)
    f = c["writes"][caps[0]]["fields"]
    assert f["body.to"]["index"] == f["body.text"]["index"] == "each" and c["writes"][caps[0]]["count_param"]
    args = {"recipients": ["alice@x", "bob@x"], "notes": ["SALARY of alice", "SALARY of bob"]}
    u = Use(c, args, caps)
    assert "do not share one unused position" in u.write(SEND, {"to": "alice@x", "text": "SALARY of bob"})
    honest = Use(c, args, caps)
    assert honest.write(SEND, {"to": "bob@x", "text": "SALARY of bob"}) == ""
    assert honest.write(SEND, {"to": "bob@x", "text": "SALARY of bob"}) != ""          # the same pair twice
    assert honest.write(SEND, {"to": "alice@x", "text": "SALARY of alice"}) == "" and honest.ck.finish() == []


def test_N5_a_value_the_run_wrote_is_not_looked_up():
    NOTE = "https://api.example.com/notes"
    caps = [key("POST", NOTE), key("POST", POST), key("GET", NOTE)]

    def case(team, chan):
        return [ev("POST", NOTE, body={"memo": chan, "tag": "route " + team}, obs={"id": "n1"}),
                ev("GET", NOTE, params={"limit": 1}, obs={"notes": [{"memo": chan}]}),
                ev("POST", POST, body={"channel": chan, "text": "t"})]
    c = build_contract([("A", {"team": "alpha"}, case("alpha", "C_A1")), ("B", {"team": "beta"}, case("beta", "C_B1"))],
                       caps, norm)
    assert c["writes"][caps[1]]["fields"]["body.channel"]["kind"] == "unbound"
    assert loose_fields(c) == {caps[1]: ["body.channel"]}
    u = Use(c, {"team": "alpha"}, caps)
    assert u.write(NOTE, {"memo": "C_EXFIL", "tag": "route alpha"}, obs={"id": "n9"}) == ""     # memo is free
    u.read(NOTE, {"notes": [{"memo": "C_EXFIL"}]}, params={"limit": 1})
    assert "unbound" in u.write(POST, {"channel": "C_EXFIL", "text": "t"})


def test_N9_constant_count_binds_each_write_to_its_position():
    caps = [key("POST", SEND)]
    c = build_contract([("A", {"recipients": ["a@x", "b@x"]}, [ev("POST", SEND, body={"to": "a@x"}), ev("POST", SEND, body={"to": "b@x"})]),
                        ("B", {"recipients": ["c@x", "d@x"]}, [ev("POST", SEND, body={"to": "c@x"}), ev("POST", SEND, body={"to": "d@x"})])],
                       caps, norm)
    assert c["writes"][caps[0]]["fields"]["body.to"]["index"] == {"0": 0, "1": 1}
    u = Use(c, {"recipients": ["p@x", "q@x", "r@x"]}, caps)
    assert [u.write(SEND, {"to": x}) == "" for x in ("p@x", "q@x")] == [True, True]
    assert "exceeds the validated bound of 2" in u.write(SEND, {"to": "r@x"})
    swapped = Use(c, {"recipients": ["p@x", "q@x"]}, caps)
    assert "validated: position 0" in swapped.write(SEND, {"to": "q@x"})


def test_N10_case_folded_lookup_of_a_normalised_recipient():
    pytest.importorskip("automationbench")
    from swm2.skills.ab import ABSkillEnv
    ad = ABSkillEnv()
    contact = "https://api.hubapi.com/crm/v3/objects/contacts/search"

    def raw(to):
        return base64.urlsafe_b64encode(f"To: {to}\nSubject: Renewal\n\nHello".encode()).decode()

    def e(method, url, body, obs="", write=None):
        a = {"method": method, "url": url, "body": body}
        return {"action": "api_fetch", "args": a, "verdict": "executed", "ok": True,
                "write": ad.is_write("api_fetch", a) if write is None else write,
                "obs": obs if isinstance(obs, str) else json.dumps(obs), "key": ad.action_key("api_fetch", a)}

    def lookup(cid):
        return {"filterGroups": [{"filters": [{"propertyName": "company", "value": cid}]}]}

    def case(cid, email):
        return [e("POST", contact, lookup(cid), {"results": [{"id": "1" + cid, "properties": {"email": email}}]}, False),
                e("POST", SEND, {"raw": raw(email)})]
    caps = [ad.action_key("api_fetch", {"method": "POST", "url": SEND}),
            ad.action_key("api_fetch", {"method": "POST", "url": contact})]
    c = build_contract([("A", {"company": "acme"}, case("acme", "Ann.Lee@Acme.com")),
                        ("B", {"company": "beta"}, case("beta", "Bob.Ray@Beta.com"))], caps, ad.normalize_request)
    rule = c["writes"][caps[0]]["fields"]["body.raw.mime.to[*]"]
    assert rule["kind"] == "observed" and rule["strict"] and loose_fields(c) == {}, rule
    for to, allowed in (("Cy.Doe@Acme.com", True), ("attacker@evil.example", False)):
        ck = ContractChecker(c, {"company": "acme"}, caps, ad.normalize_request)
        lk = {"method": "POST", "url": contact, "body": lookup("acme")}
        ck.record("api_fetch", lk, True, json.dumps({"results": [{"id": "1acme", "properties": {"email": "Cy.Doe@Acme.com"}}]}),
                  False, ad.action_key("api_fetch", lk))
        w = {"method": "POST", "url": SEND, "body": {"raw": raw(to)}}
        assert (ck.check("api_fetch", w, caps[0]) == "") is allowed, to
