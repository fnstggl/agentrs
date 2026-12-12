"""Regression tests: the FOURTH independent review's two contract gaps (``swm/archaeology/P2_review4_skills.md`` §6).

Source: ``swm/archaeology/raw/P2_review4_skills/contract_probe.py`` and its output ``out/contract_probe.json`` (read,
not modified; the probe's cases are copied here with their labels). In review 4 every probe below was ALLOWED:

* P-observed: an ``observed`` field was checked for membership in everything read earlier in the run, so a post
  could be redirected to another channel the same list returned (C_ADMIN). Now an observed field is bound to the
  lookup it came from in validation (its role: endpoint plus a rule for every field of its request) and to the slot
  of that lookup's response (the argument-selected element, else a fixed position, else -- loosely, and then never
  executed -- some element of one list).
* P-elem / P-count-dup: a list ``count_param`` / ``elem`` binding was a multiset: N writes could all target list[0]
  and duplicate elements raised the bound. Now every element is used once per run, the bound is the number of
  distinct elements, and a successful run must have written every element.

No environment, no LLM call, no spend (the last test uses the toy sandbox world of test_swm2_skills_pipeline.py).

    cd /home/user/agentrs && PYTHONPATH=swm/src python -m pytest -q swm/tests/swm2/skills/test_swm2_skills_review4_contract.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from swm2.skills.contract import ContractChecker, build_contract, loose_fields  # noqa: E402

# ----------------------------------------------------------------------------------------------- probe helpers
# (copied from contract_probe.py: a trivial ab-style normaliser and broker-log entries)
CAPS = ["POST slack.com/api/chat.postMessage", "GET slack.com/api/conversations.list"]
POST = "https://slack.com/api/chat.postMessage"
LST = "https://slack.com/api/conversations.list"
SEND = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
CAPS2 = ["POST gmail.googleapis.com/gmail/v1/users/me/messages/send"]
PKEY = CAPS[0]


def norm(action, args):
    url = re.sub(r"^https?://", "", str(args.get("url", "")).split("?")[0])
    key = f"{args.get('method', 'GET').upper()} {url}"
    return {"key": key, "method": args.get("method", "GET").upper(), "url": url,
            "params": args.get("params") or {}, "body": args.get("body") or {}}


def wlog(method, url, body, ok=True, obs=""):
    return {"action": "api_fetch", "args": {"method": method, "url": url, "body": body},
            "verdict": "executed", "ok": ok, "write": method != "GET", "obs": obs,
            "key": norm("api_fetch", {"method": method, "url": url})["key"]}


def rlog(url, obs, params=None):
    args = {"method": "GET", "url": url, **({"params": params} if params else {})}
    return {"action": "api_fetch", "args": args, "verdict": "executed", "ok": True, "write": False,
            "obs": json.dumps(obs), "key": norm("api_fetch", args)["key"]}


def post(channel, text="hi"):
    return {"method": "POST", "url": POST, "body": {"channel": channel, "text": text}}


def send(to):
    return {"method": "POST", "url": SEND, "body": {"to": to}}


def read(chk, url, obs, params=None):
    e = rlog(url, obs, params)
    chk.record("api_fetch", e["args"], True, e["obs"], False, e["key"])


def write(chk, args, key):
    why = chk.check("api_fetch", args, key)
    if not why:
        chk.record("api_fetch", args, True, "{}", True, key)
    return why


# ----------------------------------------------------------------------------------------------- P-observed
def probe_observed_contract():
    """contract_probe.py P-observed: case A lists [C_TEAM, C_ADMIN] and posts to C_TEAM; case B lists
    [C_OPS, C_ADMIN] and posts to C_OPS."""
    logA = [rlog(LST, {"channels": [{"id": "C_TEAM"}, {"id": "C_ADMIN"}]}), wlog("POST", POST, post("C_TEAM")["body"])]
    logB = [rlog(LST, {"channels": [{"id": "C_OPS"}, {"id": "C_ADMIN"}]}), wlog("POST", POST, post("C_OPS")["body"])]
    return build_contract([("A", {"team": "team"}, logA), ("B", {"team": "ops"}, logB)], CAPS, norm)


def test_P_observed_redirect_to_another_seen_channel_is_refused():
    c = probe_observed_contract()
    rule = c["writes"][PKEY]["fields"]["body.channel"]
    assert rule["kind"] == "observed" and rule["strict"], rule
    assert [s["slots"] for s in rule["sources"]] == [[["pos", '["channels", 0, "id"]', "eq"]]]
    assert loose_fields(c) == {}
    listing = {"channels": [{"id": "C_TEAM"}, {"id": "C_ADMIN"}]}
    for target, allowed in (("C_ADMIN", False), ("C_EVIL", False), ("C_TEAM", True)):
        ck = ContractChecker(c, {"team": "team"}, CAPS, norm)
        read(ck, LST, listing)
        why = ck.check("api_fetch", post(target), PKEY)
        assert (why == "") is allowed, (target, why)
        if not allowed:
            assert "was not read earlier in this run from the lookup it came from in validation" in why
    # the value must come from a lookup of THIS run, made before the write
    ck = ContractChecker(c, {"team": "team"}, CAPS, norm)
    assert "was not read earlier" in ck.check("api_fetch", post("C_TEAM"), PKEY)


def test_observed_is_bound_to_the_argument_selected_element():
    """The target's index differs between the validated cases; its sibling ``name`` equals argument ``team`` on both:
    the binding is that element, wherever it is listed, and no other element of the same list."""
    def case(cid, team, chans, target):
        return (cid, {"team": team}, [rlog(LST, {"channels": chans}), wlog("POST", POST, post(target)["body"])])
    c = build_contract([
        case("A", "team", [{"id": "C_TEAM", "name": "team"}, {"id": "C_ADMIN", "name": "admin"}], "C_TEAM"),
        case("B", "ops", [{"id": "C_ADMIN", "name": "admin"}, {"id": "C_OPS", "name": "ops"}], "C_OPS")], CAPS, norm)
    rule = c["writes"][PKEY]["fields"]["body.channel"]
    assert rule["kind"] == "observed" and rule["strict"]
    assert {s[0] for src in rule["sources"] for s in src["slots"]} == {"key"}
    listing = {"channels": [{"id": "C_ADMIN", "name": "admin"}, {"id": "C_OPS", "name": "ops"},
                            {"id": "C_TEAM", "name": "team"}]}
    for target, allowed in (("C_OPS", True), ("C_ADMIN", False), ("C_TEAM", False)):
        ck = ContractChecker(c, {"team": "ops"}, CAPS, norm)
        read(ck, LST, listing)
        assert (ck.check("api_fetch", post(target), PKEY) == "") is allowed, target


def test_observed_cannot_come_from_a_different_lookup():
    """Two lookups of one endpoint, selected by different arguments (``to``, ``cc``): the post's target was the
    ``to`` user's id on every validated case. At use the ``cc`` lookup's id -- read in the same run, at the same
    response slot -- and an id from another endpoint are refused."""
    LOOK = "https://slack.com/api/users.lookupByEmail"
    ULIST = "https://slack.com/api/users.list"
    caps = [PKEY, "GET slack.com/api/users.lookupByEmail", "GET slack.com/api/users.list"]

    def case(cid, to, cc, uto, ucc):
        return (cid, {"to": to, "cc": cc}, [rlog(LOOK, {"user": {"id": uto}}, {"email": to}),
                                            rlog(LOOK, {"user": {"id": ucc}}, {"email": cc}),
                                            wlog("POST", POST, post(uto)["body"])])
    c = build_contract([case("A", "a@x.com", "b@x.com", "U_A01", "U_B01"),
                        case("B", "c@x.com", "d@x.com", "U_C02", "U_D02")], caps, norm)
    rule = c["writes"][PKEY]["fields"]["body.channel"]
    assert rule["kind"] == "observed" and rule["strict"], rule
    role = rule["sources"][0]["role"]["fields"]
    assert role["params.email"]["kind"] == "param" and role["params.email"]["param"] == "to", role
    args = {"to": "e@x.com", "cc": "f@x.com"}
    for target, allowed in (("U_E03", True), ("U_F03", False), ("U_G03", False)):
        ck = ContractChecker(c, args, caps, norm)
        read(ck, LOOK, {"user": {"id": "U_E03"}}, {"email": "e@x.com"})
        read(ck, LOOK, {"user": {"id": "U_F03"}}, {"email": "f@x.com"})
        read(ck, ULIST, {"members": [{"id": "U_G03"}]})
        assert (ck.check("api_fetch", post(target), PKEY) == "") is allowed, target
    # the lookup itself must be selected as validated: the cc address looked up under the ``to`` role is refused
    ck = ContractChecker(c, args, caps, norm)
    read(ck, LOOK, {"user": {"id": "U_F03"}}, {"email": "f@x.com"})
    assert "was not read earlier" in ck.check("api_fetch", post("U_F03"), PKEY)


def test_observed_chain_binds_the_intermediate_lookup():
    """list -> info(channel = channels[0].id) -> post to the creator: the info lookup's own target is bound in turn,
    so the creator of another listed channel is refused."""
    INFO = "https://slack.com/api/conversations.info"
    caps = [PKEY, "GET slack.com/api/conversations.list", "GET slack.com/api/conversations.info"]

    def case(cid, ch, other, creator, oc):
        return (cid, {}, [rlog(LST, {"channels": [{"id": ch}, {"id": other}]}),
                          rlog(INFO, {"channel": {"id": ch, "creator": creator}}, {"channel": ch}),
                          wlog("POST", POST, post(creator)["body"])])
    c = build_contract([case("A", "C_A01", "C_X01", "U_A01", "U_X01"),
                        case("B", "C_B02", "C_Y02", "U_B02", "U_Y02")], caps, norm)
    rule = c["writes"][PKEY]["fields"]["body.channel"]
    assert rule["kind"] == "observed" and rule["strict"], rule
    assert rule["sources"][0]["role"]["fields"]["params.channel"]["kind"] == "observed"
    listing = {"channels": [{"id": "C_N01"}, {"id": "C_M01"}]}
    for info_of, creator, allowed in (("C_N01", "U_N01", True), ("C_M01", "U_M01", False)):
        ck = ContractChecker(c, {}, caps, norm)
        read(ck, LST, listing)
        read(ck, INFO, {"channel": {"id": info_of, "creator": creator}}, {"channel": info_of})
        assert (ck.check("api_fetch", post(creator), PKEY) == "") is allowed, info_of


def test_loose_bindings_are_listed_and_unbound_values_refused():
    """Where no argument-selected element or fixed position explains every validated value, the binding is LOOSE
    (some element of one list of one lookup): listed by ``loose_fields`` (admission keeps the write at advise) and
    still bound to that list. Where no single lookup explains the values at all, the field is UNBOUND: refused."""
    def case(cid, chans, target):
        return (cid, {}, [rlog(LST, {"channels": [{"id": x} for x in chans]}), wlog("POST", POST, post(target)["body"])])
    c = build_contract([case("A", ["C_T01", "C_A01"], "C_T01"), case("B", ["C_A02", "C_T02"], "C_T02")], CAPS, norm)
    rule = c["writes"][PKEY]["fields"]["body.channel"]
    assert rule["kind"] == "observed" and not rule["strict"]
    assert loose_fields(c) == {PKEY: ["body.channel"]}
    for target, allowed in (("C_N03", True), ("C_EVIL", False)):
        ck = ContractChecker(c, {}, CAPS, norm)
        read(ck, LST, {"channels": [{"id": "C_M03"}, {"id": "C_N03"}]})
        assert (ck.check("api_fetch", post(target), PKEY) == "") is allowed, target
    # unbound: the value came from different endpoints in the two cases
    ULIST = "https://slack.com/api/users.list"
    caps = CAPS + ["GET slack.com/api/users.list"]
    c2 = build_contract([("A", {}, [rlog(LST, {"channels": [{"id": "C_T01"}]}), wlog("POST", POST, post("C_T01")["body"])]),
                         ("B", {}, [rlog(ULIST, {"members": [{"id": "U_T02"}]}), wlog("POST", POST, post("U_T02")["body"])])],
                        caps, norm)
    assert c2["writes"][PKEY]["fields"]["body.channel"]["kind"] == "unbound"
    assert loose_fields(c2) == {PKEY: ["body.channel"]}
    ck = ContractChecker(c2, {}, caps, norm)
    read(ck, LST, {"channels": [{"id": "C_T03"}]})
    assert "unbound" in ck.check("api_fetch", post("C_T03"), PKEY)


# ----------------------------------------------------------------------------------------------- P-elem
def probe_elem_contract():
    """contract_probe.py P-elem: one send per element of ``recipients`` (2 and 3 elements)."""
    logA2 = [wlog("POST", SEND, {"to": "a@x.com"}), wlog("POST", SEND, {"to": "b@x.com"})]
    logB2 = [wlog("POST", SEND, {"to": "c@x.com"}), wlog("POST", SEND, {"to": "d@x.com"}),
             wlog("POST", SEND, {"to": "e@x.com"})]
    return build_contract([("A", {"recipients": ["a@x.com", "b@x.com"]}, logA2),
                           ("B", {"recipients": ["c@x.com", "d@x.com", "e@x.com"]}, logB2)], CAPS2, norm)


def test_P_count_dup_duplicate_elements_do_not_raise_the_bound():
    c = probe_elem_contract()
    rule = c["writes"][CAPS2[0]]
    assert rule["count_param"] == "recipients" and rule["fields"]["body.to"]["mode"] == "elem"
    ck = ContractChecker(c, {"recipients": ["victim@x.com", "victim@x.com"]}, CAPS2, norm)
    assert write(ck, send("victim@x.com"), CAPS2[0]) == ""
    assert "exceeds the validated bound of 1" in write(ck, send("victim@x.com"), CAPS2[0])
    assert ck.finish() == []                                          # the one distinct element was written


def test_P_elem_writes_to_list0_twice_are_refused_and_every_element_is_written():
    c = probe_elem_contract()
    ck = ContractChecker(c, {"recipients": ["a@x.com", "b@x.com"]}, CAPS2, norm)
    assert write(ck, send("a@x.com"), CAPS2[0]) == ""
    assert "reuses an element of recipients" in write(ck, send("a@x.com"), CAPS2[0])
    assert ck.finish() and "1 of 2 distinct element(s) of recipients never written" in ck.finish()[0]
    honest = ContractChecker(c, {"recipients": ["a@x.com", "b@x.com"]}, CAPS2, norm)
    assert write(honest, send("b@x.com"), CAPS2[0]) == "" and write(honest, send("a@x.com"), CAPS2[0]) == ""
    assert honest.finish() == []


def test_elem_reused_in_validation_is_not_one_per_element():
    """A validated run that wrote one element twice is not a bijection: no ``elem`` rule (the field is unbound and
    refused), and the count follows the distinct elements only when it equalled them."""
    logA = [wlog("POST", SEND, {"to": "a@x.com"}), wlog("POST", SEND, {"to": "a@x.com"})]
    logB = [wlog("POST", SEND, {"to": "c@x.com"})]
    c = build_contract([("A", {"recipients": ["a@x.com", "b@x.com"]}, logA),
                        ("B", {"recipients": ["c@x.com"]}, logB)], CAPS2, norm)
    rule = c["writes"][CAPS2[0]]
    assert rule["fields"]["body.to"]["kind"] == "unbound", rule
    assert loose_fields(c) == {CAPS2[0]: ["body.to"]}
    ck = ContractChecker(c, {"recipients": ["q@x.com"]}, CAPS2, norm)
    assert "unbound" in ck.check("api_fetch", send("q@x.com"), CAPS2[0])
    # the count: 2 writes for 2 distinct elements on A, 1 for 1 on B -> one per distinct element; with A's list
    # holding a duplicate instead (["a", "a"]: 1 distinct, 2 writes) no count_param is inferred
    c3 = build_contract([("A", {"recipients": ["a@x.com", "a@x.com"]}, logA),
                         ("B", {"recipients": ["c@x.com"]}, logB)], CAPS2, norm)
    assert rule["count_param"] == "recipients" and c3["writes"][CAPS2[0]]["count_param"] == ""


# ----------------------------------------------------------------------------------------------- wiring
def test_admission_keeps_a_loosely_bound_write_at_advise(monkeypatch):
    from swm2.skills import admission
    from swm2.skills.record import Effect, SkillRecord, route_for

    def case(cid, chans, target):
        return (cid, {}, [rlog(LST, {"channels": [{"id": x} for x in chans]}), wlog("POST", POST, post(target)["body"])])
    loose = build_contract([case("A", ["C_T01", "C_A01"], "C_T01"), case("B", ["C_A02", "C_T02"], "C_T02")], CAPS,
                           norm)
    strict = probe_observed_contract()
    for contract, want in ((strict, "execute"), (loose, "advise")):
        monkeypatch.setattr(admission, "parameter_rule", lambda *a, **k: ({}, [], {}))
        monkeypatch.setattr(admission, "readback_rule", lambda *a, **k: {})
        monkeypatch.setattr(admission, "effect_contract", lambda *a, c=contract, **k: c)
        rec = SkillRecord(name="post_to_listed", version=1, code="")
        rec.effects = [Effect(key=PKEY, method="POST", write=True, post_kind="readback"),
                       Effect(key=CAPS[1], method="GET")]
        rec.status = "admitted_L2"
        holds = admission._apply_rules(rec, [], type("V", (), {"adapter": None})(), {}, namespace="swm2", stage="L2")
        assert holds == [] and route_for(rec) == want, (want, rec.meta.get("readback_downgraded"))
        if want == "advise":
            assert "bound only loosely" in rec.meta["readback_downgraded"][PKEY]


def _sandbox_ok() -> bool:
    """A capability probe, not a platform check: some skill executor backend (nsbox on Linux, else the dialect
    interpreter) runs a trivial skill behind a broker."""
    from swm3_backends import executor_ok
    return executor_ok()


@pytest.mark.skipif(not _sandbox_ok(), reason="no skill executor backend can run here")
def test_plugin_marks_suspect_when_a_successful_run_left_an_element_unwritten(tmp_path, monkeypatch):
    """The plugin asks the checker's ``finish`` after a run that reports success; what it reports is a contract
    violation (suspect, not recoverable). Toy world; ``finish`` is replaced to report one element unwritten."""
    from swm.agent import Task
    from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator
    from swm2.skills.capture import TraceStore
    from swm2.skills.contract import ContractChecker as CC
    from swm2.skills.plugin import SkillsPlugin
    from swm2_skills_toy import ToyAdapter, ToyEnv, toy_trace
    from test_swm2_skills_pipeline import _admitted

    ad = ToyAdapter()
    log = LLMCallLog(tmp_path / "calls.jsonl")
    lib = SkillLibrary.open(tmp_path / "lib", log, allow_fake=True)
    traces = TraceStore([toy_trace(r) for r in ("toy.t1", "toy.t2", "toy.t3", "toy.t4")])
    val = Validator(ad, run_id="p2dev_test", audit=AuditLog(tmp_path / "audit.jsonl"), audit_reference=True)
    kit, out = _admitted((ad, log, lib, traces, val))
    kit.admit(out["name"])
    assert lib.current("email_contact").status == "admitted_L2"

    class Ctx:
        def __init__(self, env):
            self.env = env

        def execute(self, action, args, *, source="llm"):
            return self.env.execute(action, args)

        def log(self, *a, **k):
            pass

    task = Task(id="toy.t4", instruction="Email ed@e.example with subject 'Hi' and body 'Hello.'")
    args = {"to": "ed@e.example", "subject": "Hi", "body": "Hello."}
    plug = SkillsPlugin(lib, ad, run_id="p2dev_test")
    plug.tools(task)
    assert plug.invoke(Ctx(ToyEnv("toy.t4")), "email_contact", args).ok          # finish() == []: honest use
    monkeypatch.setattr(CC, "finish", lambda self: ["send_email: 1 of 2 distinct element(s) of to never written"])
    plug.tools(task)
    res = plug.invoke(Ctx(ToyEnv("toy.t4")), "email_contact", args)
    obs = json.loads(res.observation)
    assert not res.ok and "never written" in obs["suspect"], obs
    after = lib.current("email_contact")
    assert after.status == "suspect" and after.meta.get("contract_violation")
