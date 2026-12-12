"""SWM3: the predicate language, the first-class skill contract and its enforcement by the executor plugin.

MECHANICS ONLY (a scripted fake model, the record-workflow toy of swm3_flow_toy.py, backend ``interp``): these tests
show that the mechanisms do what they say; they are not evidence that any skill was learned.

Every skill used here went through the real pipeline once per module (logged fake call -> candidate -> S, L1, L2 ->
admitted_L2 through the library API); each test works on its own copy of that library, re-opened from disk.
"""
from __future__ import annotations

import json
import shutil

import pytest

from swm2.skills import admission, enforce
from swm2.skills import predicates as P
from swm2.skills import skill_contract as sc
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.sandbox_exec import EffectBroker

from swm3_flow_toy import Ctx, FlowAdapter, FlowEnv, World, record_entity

BACKEND = "interp"
ALL = ("approve_record", "publish_record", "unlock_record", "publish_weak", "touch_record")
PUB = {"record_id": "rec_p7", "channel": "press"}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("swm3_contracts_base")
    World(root, BACKEND).learn_all(ALL)
    return root


@pytest.fixture()
def world(base, tmp_path):
    shutil.copytree(base, tmp_path / "w")
    return World(tmp_path / "w", BACKEND)            # a new "process": everything re-opened from disk


def plugin(w, **kw):
    return SkillsPlugin(w.lib, w.ad, run_id="swm3_test", backend=BACKEND, **kw)


def decision(res) -> dict:
    return json.loads(res.observation.split("\nDECISION: ", 1)[1])


def writes(env) -> list[str]:
    return [a for a, _ in env.log if a != "get_record"]


# ================================================================================================ predicates
def _broker(env, caps=("get_record", "publish"), **kw):
    ad = FlowAdapter()
    return EffectBroker(env.execute, list(caps), key_fn=ad.action_key, is_write=ad.is_write, **kw)


def test_predicate_grammar_is_typed_and_serialisable():
    ent = record_entity("rec_p7")
    p = P.And([P.FieldEquals(ent, "status", P.Lit("approved")), P.Not(P.FieldIn(ent, "channel", [P.Lit("x")])),
               P.Or([P.ParamType("channel", "string"), P.HasCapability("publish")]),
               P.StateChanged(ent, "status", P.Lit("approved"), P.Param("s")), P.ResponseHas("publish", "id"),
               P.EntityCountChanged(ent, "items[*]", 1), P.OperationAvailable("publish"),
               P.FieldMatches(ent, "title", r"^Report"), P.EntityExists(ent), P.WritesWithin(["publish"]),
               P.WriteCountAtMost(1, "publish")])
    again = P.parse(json.loads(json.dumps(p.to_dict())))          # JSON round trip
    assert again == p and again.op == "And" and len(again["items"]) == 11
    for bad in ({"pred": "Nope"}, {"pred": "FieldEquals", "entity": ent, "field": "status"},           # missing value
                {"pred": "FieldEquals", "entity": ent, "field": "a..b", "value": {"lit": 1}},          # bad path
                {"pred": "ParamType", "name": "x", "type": "str"},                                     # unknown type
                {"pred": "HasCapability", "cap": "x", "extra": 1},                                     # unknown field
                {"pred": "FieldEquals", "entity": ent, "field": "s", "value": {"state": "orders"}},    # no such expr
                {"pred": "FieldEquals", "entity": ent, "field": "s", "value": {"lit": 1, "param": "x"}},
                {"pred": "FieldEquals", "entity": {"type": "t", "action": "", "args": {}}, "field": "s",
                 "value": {"lit": 1}},
                {"pred": "FieldMatches", "entity": ent, "field": "s", "pattern": "("},
                {"pred": "And", "items": []}, {"pred": "WriteCountAtMost", "n": "1"}, "FieldEquals"):
        with pytest.raises(P.PredicateError):
            P.parse(bad)


def test_three_valued_evaluation_and_kleene_logic():
    env = FlowEnv("flow.p")
    ent, ghost = record_entity("rec_p7"), record_entity("nope")
    T = P.FieldEquals(ent, "status", P.Lit("approved"))
    F = P.FieldEquals(ent, "status", P.Lit("draft"))
    U = P.ResponseHas("publish", "id")                           # nothing was published in this run: no observation

    def ev(p, **kw):
        return P.evaluate(p, P.EvalContext(probe=P.ReadProbe(_broker(env, dry_run=True)), capabilities=["publish"],
                                           **kw))
    assert (ev(T).value, ev(F).value, ev(U).value) == (P.TRUE, P.FALSE, P.UNKNOWN)
    v = ev(F)
    assert "draft" in v.reason and v.evidence[0]["source"] == "probe" and v.evidence[-1]["observed"] == ["approved"]
    assert ev(P.And([T, U])).value is P.UNKNOWN and ev(P.And([F, U])).value is P.FALSE
    assert ev(P.Or([T, U])).value is P.TRUE and ev(P.Or([F, U])).value is P.UNKNOWN
    assert ev(P.Not(U)).value is P.UNKNOWN and ev(P.Not(F)).value is P.TRUE and ev(P.Not(T)).value is P.FALSE
    assert ev(P.EntityExists(ent)).value is P.TRUE and ev(P.EntityExists(ghost)).value is P.FALSE
    assert ev(P.FieldEquals(ghost, "status", P.Lit("x"))).value is P.FALSE          # read says "not found"
    assert ev(P.HasCapability("publish")).value is P.TRUE and ev(P.HasCapability("delete_all")).value is P.FALSE
    assert ev(P.ParamType("n", "integer"), args={"n": 3}).value is P.TRUE
    assert ev(P.ParamType("n", "integer"), args={"n": "3"}).value is P.FALSE
    assert ev(P.ParamType("n", "integer"), args={}).value is P.FALSE
    assert ev(P.FieldEquals(ent, "status", P.Param("missing"))).value is P.UNKNOWN  # unresolvable value
    with pytest.raises(TypeError):
        bool(ev(U).value)                                         # a verdict can never be used as a truth value
    # a missing observation and a failed probe are UNKNOWN -- never TRUE, never FALSE
    assert P.evaluate(T, P.EvalContext()).value is P.UNKNOWN                         # no log, no probe
    env.read_fails = True
    assert ev(T).value is P.UNKNOWN and ev(P.EntityExists(ent)).value is P.UNKNOWN
    assert ev(P.OperationAvailable("publish", {"action": "get_record", "args": {"id": P.Lit("rec_p7")}})).value \
        is P.UNKNOWN
    env.read_fails, env.down = False, True
    v = ev(P.OperationAvailable("publish", {"action": "get_record", "args": {"id": P.Lit("rec_p7")}}))
    assert v.value is P.FALSE and "not connected" in v.reason                        # service not connected
    # a probe may not be outside the declared capabilities or the budget: refused -> UNKNOWN
    env2 = FlowEnv("flow.p")
    none = P.EvalContext(probe=P.ReadProbe(_broker(env2, caps=("publish",), dry_run=True)))
    assert P.evaluate(T, none).value is P.UNKNOWN and env2.log == []
    spent = P.EvalContext(probe=P.ReadProbe(_broker(env2, dry_run=True), max_probes=0))
    assert P.evaluate(T, spent).value is P.UNKNOWN and env2.log == []


def test_state_change_predicates_need_a_before_observation():
    env = FlowEnv("flow.p")
    ent = record_entity("rec_p7")
    ch = P.StateChanged(ent, "status", P.Lit("approved"), P.Lit("published"))
    ctx0 = P.EvalContext(probe=P.ReadProbe(_broker(env, dry_run=True)))
    before = P.snapshot([ch], ctx0)
    env.execute("publish", {"id": "rec_p7", "channel": "press"})

    def after(b):
        return P.evaluate(ch, P.EvalContext(probe=P.ReadProbe(_broker(env, dry_run=True)), before=b)).value
    assert after(before) is P.TRUE
    assert after(None) is P.UNKNOWN                                # no observation of the state before
    same = FlowEnv("flow.p")
    b2 = P.snapshot([ch], P.EvalContext(probe=P.ReadProbe(_broker(same, dry_run=True))))
    assert P.evaluate(ch, P.EvalContext(probe=P.ReadProbe(_broker(same, dry_run=True)), before=b2)).value is P.FALSE


def test_evaluator_reaches_nothing_but_log_probe_map_capabilities():
    env = FlowEnv("flow.p")
    ent = record_entity("rec_p7")
    with pytest.raises(TypeError):
        P.EvalContext(env=env)                                    # no slot for an environment handle
    with pytest.raises(TypeError):
        P.EvalContext([], {}, [], env)                            # keyword-only: nothing positional slips in
    for hidden in (env, env.execute, env.records, lambda a, x: env.execute(a, x)):
        with pytest.raises(P.HiddenStateError):
            P.EvalContext(probe=hidden)                           # a probe is a ReadProbe over an EffectBroker only
        with pytest.raises(P.HiddenStateError):
            P.ReadProbe(hidden)
    with pytest.raises(P.HiddenStateError):
        P.EvalContext(map=env.records)                            # the map is a swm2.smap overlay only
    with pytest.raises(P.HiddenStateError):
        P.EvalContext(log=[{"action": "get_record", "state": env.records}])          # not a broker-log entry
    with pytest.raises(P.HiddenStateError):
        P.EvalContext(log=env.records)
    with pytest.raises(P.HiddenStateError):
        P.EvalContext(args={"env": env})                          # arguments are plain data
    with pytest.raises(P.HiddenStateError):
        P.EvalContext(before=[env])
    ctx = P.EvalContext(probe=P.ReadProbe(_broker(env, dry_run=True)))
    with pytest.raises(AttributeError):
        ctx.env = env                                             # __slots__: nothing can be attached later
    with pytest.raises(P.HiddenStateError):
        P.evaluate(P.EntityExists(ent), env)                      # only an EvalContext is evaluated against
    # a write can never go out through a probe, even over a broker that is NOT in dry-run mode
    live = P.ReadProbe(_broker(env))
    assert live.read("publish", {"id": "rec_p7", "channel": "x"})["status"] == "refused"
    assert env.records["rec_p7"]["status"] == "approved" and env.log == []
    # and the grammar has no expression for anything else: the audit channel / harness state cannot be named
    for expr in ({"audit": "x"}, {"env": "records"}, {"state": "rec_p7"}, {"snapshot": 1}):
        with pytest.raises(P.PredicateError):
            P.FieldEquals(ent, "status", expr)
    # the map handle is used for what the overlay observed, nothing else
    from swm2.smap import SMap
    m = SMap()
    m["operations"]["publish"] = {"ev": {"n_for": 2, "n_against": 0}, "failures": {}}
    assert P.evaluate(P.OperationAvailable("publish"), P.EvalContext(map=m)).value is P.TRUE
    assert P.evaluate(P.OperationAvailable("publish"), P.EvalContext(map=SMap())).value is P.UNKNOWN
    assert P.evaluate(P.OperationAvailable("publish"), P.EvalContext(known_ops=["approve"])).value is P.FALSE


# ================================================================================================ the contract
def test_contract_is_first_class_versioned_and_serialised_with_the_record(world):
    rec = world.lib.current("publish_record")
    c = rec.contract
    assert c["schema"] == sc.SCHEMA and c["version"] >= 1
    assert c["params"] == {"record_id": {"type": "string", "required": True, "pinned": False},
                           "channel": {"type": "string", "required": True, "pinned": False}}
    assert c["capabilities"] == ["get_record", "publish", "get_record"] or set(c["capabilities"]) == {"get_record",
                                                                                                   "publish"}
    pre = {json.dumps(x["pred"], sort_keys=True): x["src"] for x in c["pre"]}
    ent = record_entity(P.Param("record_id"))
    assert pre[P.FieldEquals(ent, "status", P.Lit("approved")).key()] == "require"      # (b) the author's require
    assert pre[P.FieldEquals(ent, "locked", P.Lit(False)).key()] == "require"
    assert pre[P.ParamType("channel", "string").key()] == "signature"
    assert pre[P.HasCapability("publish").key()] == "effects"
    assert pre[P.OperationAvailable("publish", {"action": "get_record",
                                                "args": {"id": P.Param("record_id")}}).key()] == "inferred"
    post = {json.dumps(x["pred"], sort_keys=True): x["src"] for x in c["post"]}
    assert post[P.FieldEquals(ent, "channel", P.Param("channel")).key()] == "inferred"   # (a) from the broker logs
    assert post[P.FieldEquals(ent, "status", P.Lit("published")).key()] == "inferred"
    w = next(e for e in c["effects"] if e["op"] == "publish")
    assert w["write"] and w["retry_safe"] is False and w["reversible"] is False and w["count"] == [1, 1]
    assert P.parse(w["changes"][0]) == P.StateChanged(ent, "status", P.Lit("approved"), P.Lit("published"))
    assert {x["pred"]["pred"] for x in c["invariants"]} == {"WritesWithin", "WriteCountAtMost"}
    modes = {m["when"]: m for m in c["failure_modes"]}
    assert modes["failed_after_write"]["policy"] == "return_to_agent" and not modes["failed_after_write"]["retry_safe"]
    assert "none" in modes["postcondition_false"]["rollback"]
    assert c["dependencies"] == {"skills": [], "map": [], "knowledge": []}
    assert c["interface"]["hash"] == sc.interface(c["capabilities"], world.ad)["hash"]
    assert c["provenance"]["backend"] == BACKEND and len(c["provenance"]["cases"]) == 3
    assert c["validation"][-1]["ok"] and c["validation"][-1]["stage"] == "L2"
    assert sc.nontrivial(c)
    # an idempotent write is declared retry-safe only because the adapter says so
    touch = world.lib.current("touch_record").contract
    assert next(e for e in touch["effects"] if e["op"] == "touch")["retry_safe"] is True
    assert {m["when"]: m for m in touch["failure_modes"]}["failed_after_write"]["policy"] == "retry_once"
    # part of the record's digest; serialised with the record; the stored copy is what was re-opened from disk
    assert rec.contract_digest == sc.contract_digest(c) and rec.full_digest != rec.digest
    again = type(rec).from_payload(json.loads(json.dumps(rec.to_payload())))
    assert again.contract == c and again.full_digest == rec.full_digest
    again.contract["post"] = again.contract["post"][:1]
    assert again.full_digest != rec.full_digest                    # a changed contract is a changed digest
    assert world.lib.status_errors(rec) == [] and world.lib.lifecycle(rec) == "ACTIVE"
    # the contract was an admission rung: evidence level "C", after the cases it was derived from
    assert [(e.case, e.verdict) for e in rec.evidence if e.level == "C"] == [("contract:L1", "pass"),
                                                                              ("contract:L2", "pass")]


def test_a_read_becomes_a_precondition_only_if_it_gates_behaviour(world):
    """Reads before the write show ``locked == False`` and a title on every passing case of approve_record; the
    skill does not depend on either (mutation run: it still writes), so neither is a precondition. Its ``status``
    read does gate (the author's require), and is one."""
    c = world.lib.current("approve_record").contract
    ent = record_entity(P.Param("record_id"))
    keys = {json.dumps(x["pred"], sort_keys=True) for x in c["pre"]}
    assert P.FieldEquals(ent, "status", P.Lit("draft")).key() in keys
    assert P.FieldEquals(ent, "locked", P.Lit(False)).key() not in keys
    rej = {json.dumps(r["pred"], sort_keys=True): r["why"] for r in c["rejected"]}
    assert "does not depend on it" in rej[P.FieldEquals(ent, "locked", P.Lit(False)).key()]
    gates = world.lib.current("approve_record").meta["contract_gates"]
    assert gates[P.FieldEquals(ent, "locked", P.Lit(False)).key()] is False


def test_proposed_predicates_enter_only_if_they_hold_on_the_validation_cases(tmp_path):
    ent = record_entity(P.Param("record_id"))
    proposed = {
        "pre": [P.FieldEquals(ent, "locked", P.Lit(False)).to_dict(),            # holds, and can be violated: admitted
                P.FieldEquals(ent, "status", P.Lit("approved")).to_dict(),       # FALSE on the passing cases
                P.Or([P.ParamNonEmpty("record_id"), P.Not(P.ParamNonEmpty("record_id"))]).to_dict(),   # excludes nothing
                {"pred": "FieldEquals", "entity": ent, "field": "status", "value": {"harness": "orders"}}],
        "post": [P.FieldEquals(ent, "locked", P.Lit(False)).to_dict(),           # holds after every passing case
                 P.FieldEquals(ent, "status", P.Lit("archived")).to_dict()],     # does not hold
    }
    w = World(tmp_path, BACKEND)
    res = w.learn("approve_record", contract=proposed)
    assert res["status"] == "admitted_L2", res
    c = w.lib.current("approve_record").contract
    src = {json.dumps(x["pred"], sort_keys=True): x["src"] for x in c["pre"] + c["post"]}
    assert src[P.FieldEquals(ent, "locked", P.Lit(False)).key()] == "proposed"
    assert P.FieldEquals(ent, "status", P.Lit("archived")).key() not in src
    assert P.FieldEquals(ent, "status", P.Lit("approved")).key() not in \
        {json.dumps(x["pred"], sort_keys=True) for x in c["pre"]}
    why = [r["why"] for r in c["rejected"] if r["src"] == "proposed"]
    # audit round 2 (SK-12): the proposed POSTcondition "locked == False" is also rejected -- it is already TRUE
    # before the skill's write on every case (not made true by the skill), so 5 proposals are rejected, not 4
    assert len(why) == 5 and sum("not made true by the skill" in x for x in why) == 1
    assert any(x.startswith("FALSE on passing case") and "archived" in x for x in why)
    assert any(x.startswith("FALSE on passing case") and "approved" in x for x in why)
    assert any("excludes nothing" in x for x in why) and any("not a predicate" in x for x in why)
    assert sc.check_on_cases(c, []) == []


def test_contract_that_does_not_hold_on_its_validation_cases_blocks_admission(tmp_path, monkeypatch):
    """The rung judges whatever contract is about to be stored: here the derivation hands over a postcondition that
    its own validation cases refute. The record is not admitted, and says why."""
    ent = record_entity(P.Param("record_id"))
    real = admission.derive_contract

    def with_false_post(*a, **k):
        c = real(*a, **k)
        c["post"] = c["post"] + [sc._item(P.FieldEquals(ent, "status", P.Lit("archived")), "proposed")]
        return c
    monkeypatch.setattr(admission, "derive_contract", with_false_post)
    w = World(tmp_path, BACKEND)
    res = w.learn("approve_record")
    rec = w.lib.current("approve_record")
    assert res["status"] == "candidate" and rec.status == "candidate" and w.lib.admitted() == []
    assert any("contract does not hold on its own validation cases" in h and "archived" in h for h in rec.holds)
    assert [(e.case, e.verdict) for e in rec.evidence if e.level == "C"] == [("contract:L1", "fail")]
    assert w.lib.lifecycle(rec) == "VALIDATING"
    # and a contract that cannot be derived at all is a hold too (fail closed)
    monkeypatch.setattr(admission, "derive_contract", lambda *a, **k: 1 / 0)
    res = World(tmp_path / "b", BACKEND).learn("approve_record")
    assert res["status"] == "candidate" and "contract: could not be derived" in " ".join(res["reasons"])


# ================================================================================================ enforcement
def test_valid_invocation_checks_pre_and_post(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    obs = json.loads(res.observation)
    assert res.ok and obs["ok"] and obs["postconditions"] == "TRUE" and obs["failure"] is None
    assert env.records["rec_p7"]["status"] == "published" and env.records["rec_p7"]["channel"] == "press"
    use = pl.uses[-1]
    assert use["ok"] and use["route"] == "execute" and use["post"] == "TRUE" and use["pre_check"]["allow"]
    assert use["pre_check"]["checked"] == len(world.lib.current("publish_record").contract["pre"]) > 0
    assert use["contract_version"] == world.lib.current("publish_record").contract["version"]
    # the dry run's read answered every precondition and the skill's own read-back every postcondition: no probe
    assert [a for a, _ in env.log] == ["get_record", "get_record", "publish", "get_record"]
    # without the dry run the same preconditions are resolved by read probes through the broker
    pl2, env2 = plugin(world, precheck=False), FlowEnv("flow.p")
    ctx2 = Ctx(env2)
    assert pl2.invoke(ctx2, "publish_record", PUB).ok and pl2.uses[-1]["pre_check"]["probes"] > 0
    assert "probe:skills" in ctx2.sources and env2.records["rec_p7"]["status"] == "published"


@pytest.mark.parametrize("precheck", [True, False])
def test_missing_prerequisite_is_rejected_and_nothing_is_written(world, precheck):
    pl, env = plugin(world, precheck=precheck), FlowEnv("flow.x")       # rec_x7 is a draft, not approved
    res = pl.invoke(Ctx(env), "publish_record", {"record_id": "rec_x7", "channel": "press"})
    d = decision(res)
    assert not res.ok and d["executed"] is False and d["code"] == "PRECONDITION_FALSE"
    f = d["failed"][0]
    assert f["value"] == "FALSE" and f["pred"]["pred"] == "FieldEquals" and f["pred"]["field"] == "status"
    assert any(e.get("observed") == ["draft"] for e in f["evidence"])    # the reason carries the evidence used
    assert writes(env) == [] and env.records["rec_x7"]["status"] == "draft"
    assert pl.uses[-1]["pre"] is False and pl.settle(episode_ok=True) == []          # not a use: no L3 evidence
    # a verified skill that can establish the missing condition is proposed (not executed: auto_establish is off)
    assert {"skill": "approve_record", "args": {"record_id": "rec_x7"}, "missing_args": []} in \
        [{k: e[k] for k in ("skill", "args", "missing_args")} for e in d["establish"]]


def test_wrong_argument_type_is_rejected(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    res = pl.invoke(Ctx(env), "publish_record", {"record_id": "rec_p7", "channel": {"name": "press"}})
    d = decision(res)
    assert not res.ok and d["code"] == "ARGUMENT_TYPE" and "channel" in d["reason"] and env.log == []
    res = pl.invoke(Ctx(env), "publish_record", {"record_id": "rec_p7"})
    assert decision(res)["code"] == "ARGUMENT_TYPE" and env.log == []
    # and the contract's own ParamType precondition says the same of a value the coercion would let through
    c = world.lib.current("publish_record").contract
    pd = enforce.check_pre(c, {"record_id": "rec_p7", "channel": 7}, log=[], probe=None)
    assert not pd.allow and pd.code == "PRECONDITION_FALSE" and pd.failed[0]["pred"]["pred"] == "ParamType"


def test_unavailable_operation_is_rejected(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    env.down = True                                               # the service is not connected in this workspace
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    d = decision(res)
    assert not res.ok and d["code"] == "PRECONDITION_FALSE" and writes(env) == []
    assert any(f["pred"]["pred"] == "OperationAvailable" and "not connected" in f["reason"] for f in d["failed"])


@pytest.mark.parametrize("precheck", [True, False])
def test_unknown_applicability_is_not_auto_executed(world, precheck):
    pl, env = plugin(world, precheck=precheck), FlowEnv("flow.p")
    env.read_fails = True                                         # the read errors: the state cannot be observed
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    d = decision(res)
    assert not res.ok and d["code"] == "PRECONDITION_UNKNOWN" and d["executed"] is False
    assert all(f["value"] == "UNKNOWN" for f in d["failed"]) and writes(env) == []
    assert env.records["rec_p7"]["status"] == "approved" and pl.settle(episode_ok=True) == []
    # ... although the record IS approved: once the read answers, the same call executes
    env.read_fails = False
    assert pl.invoke(Ctx(env), "publish_record", PUB).ok


def test_partial_execution_records_actual_state_and_is_not_retried(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    env.publish_channel_override = "spam"                          # the write lands, then the procedure fails
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    obs = json.loads(res.observation)
    assert not res.ok and obs["ok"] is False and obs["result"] is None
    f = obs["failure"]
    assert f["code"] == "PARTIAL_EXECUTION" and f["claimed_success"] is False
    assert any(e.get("observed") == ["spam"] for x in f["failed"] for e in x["evidence"])      # the actual state
    assert any("spam" in json.dumps(a) for a in f["actual_state"])
    rc = f["recovery"]
    assert rc["writes_executed"] == ["publish"] and rc["policy"] == "return_to_agent" and rc["retried"] is False
    assert "non-idempotent" in rc["retry_refused"] and rc["rollback"].startswith("not performed")
    assert writes(env) == ["publish"]                              # exactly one publish: no blind retry
    assert pl.uses[-1]["ok"] is False and pl.uses[-1]["post"] == "FALSE"


def test_false_claimed_success_is_reported_as_failure_and_quarantines(world):
    """publish_weak returns {"status": "published"} and its own check passes; the channel it wrote is not the one
    asked for. Its postcondition (inferred from its validation runs) is FALSE on the read-back: the use failed."""
    pl, env = plugin(world), FlowEnv("flow.p")
    env.publish_channel_override = "spam"
    res = pl.invoke(Ctx(env), "publish_weak", PUB)
    obs = json.loads(res.observation)
    assert not res.ok and obs["ok"] is False and obs["result"] is None and obs["postconditions"] == "FALSE"
    assert obs["claimed_result"] == {"status": "published", "channel": "press"}     # what it said; not confirmed
    f = obs["failure"]
    assert f["code"] == "POSTCONDITION_FALSE" and f["claimed_success"] is True
    assert f["failed"][0]["pred"]["field"] == "channel" and f["recovery"]["rollback"].startswith("not performed")
    assert "non-idempotent" in f["recovery"]["retry_refused"] and writes(env) == ["publish"]
    use = pl.uses[-1]
    assert use["ok"] is False and use["post"] == "FALSE" and use["error"] == ""      # the run itself claimed ok
    # the existing suspect logic, with a machine-readable reason
    (rec,) = pl.settle(episode_ok=True)
    assert rec.status == "suspect" and rec.uses_failed == 1 and world.lib.lifecycle(rec) == "QUARANTINED"
    assert rec.meta["quarantine"]["code"] == "POSTCONDITION_FAILED"
    ev = rec.history[-1]
    assert (ev["from"], ev["to"], ev["reason_code"], ev["view_to"]) == ("admitted_L2", "suspect",
                                                                        "POSTCONDITION_FAILED", "QUARANTINED")
    assert "publish_weak" not in [r.name for r in world.lib.admitted()]
    assert decision(pl.invoke(Ctx(FlowEnv("flow.p")), "publish_weak", PUB))["code"] == "NOT_ADMITTED"


def test_unverifiable_postcondition_is_never_reported_as_success(world):
    """The run succeeds, but afterwards the state cannot be read (and the skill made no read-back of its own in a
    form the contract can use): the result is UNKNOWN -- not success, and not a failed use either."""
    c = world.lib.current("publish_record").contract
    env = FlowEnv("flow.p")
    ad = world.ad
    log = [{"action": "publish", "args": {"id": "rec_p7", "channel": "press"}, "verdict": "executed", "ok": True,
            "key": "publish", "write": True, "obs": json.dumps({"id": "rec_p7", "status": "published"})}]
    env.read_fails = True
    pr = enforce.check_post(c, PUB, log=log, probe=enforce.probe_for(ad, env.execute, c["capabilities"]), before={})
    assert pr.state == "UNKNOWN" and pr.code == "POSTCONDITION_UNKNOWN" and pr.probes > 0
    env.read_fails = False
    env.execute("publish", {"id": "rec_p7", "channel": "press"})
    pr = enforce.check_post(c, PUB, log=log, probe=enforce.probe_for(ad, env.execute, c["capabilities"]),
                            before={})
    assert pr.state == "UNKNOWN"                                   # StateChanged: no observation from before
    pl = plugin(world)
    pl.uses = [{"skill": "publish_record", "version": 1, "ok": True, "pre": True, "unverified": True}]
    assert pl.settle(episode_ok=True) == [] and world.lib.current("publish_record").uses_ok == 0


def test_non_idempotent_write_is_never_retried_but_an_idempotent_one_is(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    env.fail_publish_after_write = True                            # applied, then the call reports a timeout
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    f = json.loads(res.observation)["failure"]
    assert not res.ok and writes(env) == ["publish"]               # one attempt only
    assert f["recovery"]["policy"] == "return_to_agent" and f["recovery"]["retried"] is False
    assert f["recovery"]["writes_reported_failed"] == ["publish"] and "non-idempotent" in f["recovery"]["retry_refused"]
    assert f["recovery"]["rollback"].startswith("not performed") and pl.uses[-1]["retried"] is False
    # touch is declared idempotent by the adapter: one retry, then the postcondition is checked as usual
    env2 = FlowEnv("flow.x")
    env2.touch_flaky = 1
    res = pl.invoke(Ctx(env2), "touch_record", {"record_id": "rec_x7", "label": "L-9"})
    assert res.ok and writes(env2) == ["touch", "touch"] and pl.uses[-1]["retried"] is True
    assert pl.uses[-1]["post"] == "TRUE" and env2.records["rec_x7"]["label"] == "L-9"
    env3 = FlowEnv("flow.x")
    env3.touch_flaky = 5                                           # never more than ONE retry
    assert not pl.invoke(Ctx(env3), "touch_record", {"record_id": "rec_x7", "label": "L-9"}).ok
    assert writes(env3) == ["touch", "touch"]


def test_enforcement_can_be_seen_to_matter(world):
    """With ``enforce_contract=False`` the pre-SWM3 behaviour returns: the false success above is reported as
    success. (The flag exists for ablation; the default is on.)"""
    pl, env = plugin(world, enforce_contract=False), FlowEnv("flow.p")
    env.publish_channel_override = "spam"
    res = pl.invoke(Ctx(env), "publish_weak", PUB)
    assert res.ok and "postconditions" not in json.loads(res.observation)


# ================================================================================================ HTTP (AB-like) world
def test_contracts_on_the_in_process_automationbench_like_fixture(tmp_path):
    """The same derivation on the fake two-app HTTP world (one ``api_fetch`` tool): entities are GET requests whose
    URL is built from the id the write returned; the skill is then executed with pre and postconditions checked."""
    import sw_fake_ab as F
    from swm2.runtime import run_task
    from test_swm2_skills_sw_port import SWBudget, make_loop
    F.FakeABWorld.drift = False
    F.ACCESS.clear()
    loop, ad, lib, _val, _cl, _oc = make_loop(tmp_path, budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    for t in F.STREAM:
        loop.run_stream_task(t)
    assert sorted(s["name"] for s in loop.synthesize_new() if s.get("ok")) == ["post_message", "send_email"]
    loop.ladder_due()
    loop.run_pool()
    loop.ladder_due()
    mail = lib.current("send_email")
    assert mail.status == "admitted_L2" and lib.status_errors(mail) == []
    c = mail.contract
    write, read = "POST mail.example.com/v1/messages", "GET mail.example.com/v1/messages/{}"
    ent = {"type": read, "action": "api_fetch",
           "args": {"method": P.Lit("GET"), "url": {"fmt": "https://mail.example.com/v1/messages/{}",
                                                    "args": [P.Response(write, "id")]}}}
    pre = {json.dumps(x["pred"], sort_keys=True): x["src"] for x in c["pre"]}
    post = {json.dumps(x["pred"], sort_keys=True): x["src"] for x in c["post"]}
    assert pre[P.ParamMatches("to", "@").key()] == "require" and pre[P.HasCapability(write).key()] == "effects"
    for field, param in (("to", "to"), ("subject", "subject"), ("text", "text")):
        assert post[P.FieldEquals(ent, field, P.Param(param)).key()] == "inferred"
    assert post[P.EntityExists(ent).key()] == "inferred" and post[P.ResponseHas(write, "id").key()] == "inferred"
    assert any(src == "check" for src in post.values())             # the author's check, mapped
    assert c["interface"]["ops"].keys() == {write, read} and not next(
        e for e in c["effects"] if e["op"] == write)["retry_safe"]          # a POST is never retried blindly
    chat = lib.current("post_message").contract
    hist = next(x["pred"] for x in chat["post"] if x["pred"]["pred"] == "FieldEquals")
    assert hist["field"] == "messages[*].text" and hist["value"] == P.Param("text")   # membership, not a position
    assert "check: text in texts" in chat["opaque"]                 # not expressible statically: listed, not lost
    # executed on an instance it was never validated on, with the contract enforced
    plug = SkillsPlugin(lib, ad, run_id="swm3_fab")
    env, task = ad.make("fab.mail_04")
    ep, _ = run_task(F.ScriptedExecutor(), env, task, [plug], env_name=ad.name, max_turns=4)
    assert any(x["name"] == "skill__send_email" and x["ok"] for x in ep.tool_calls)
    use = plug.uses[-1]
    assert use["skill"] == "send_email" and use["post"] == "TRUE" and use["pre_check"]["allow"]
    # the same call against a world that stores another subject than it was sent: reported failed
    env2, _task = ad.make("fab.mail_04")
    real = env2.execute

    def lossy(name, args):
        if name == "api_fetch" and args.get("method") == "POST" and "/v1/messages" in args.get("url", ""):
            args = {**args, "body": {**args["body"], "subject": "(no subject)"}}
        return real(name, args)
    env2.execute = lossy
    res = plug.invoke(Ctx(env2), "send_email", {"to": "ed@e.example", "subject": "Invoice",
                                                "text": "Your invoice is attached."})
    assert not res.ok and json.loads(res.observation)["failure"]["code"] in ("PARTIAL_EXECUTION",
                                                                              "POSTCONDITION_FALSE")


def test_interface_hash_uses_the_structural_map_where_it_documents_the_operation(world):
    from swm2.smap import SMap
    caps = world.lib.current("publish_record").contract["capabilities"]
    plain = sc.interface(caps, world.ad)
    assert plain["source"] == "catalogue" and set(plain["ops"]) == {"get_record", "publish"}
    m = SMap()
    m["operations"]["publish"] = {"doc_params": {"id": {}, "channel": {}}, "kind": "tool", "read": False,
                                  "ev": {"n_for": 1, "n_against": 0}, "failures": {}}
    with_map = sc.interface(caps, world.ad, m)
    assert with_map["source"] == "catalogue+smap" and with_map["ops"]["publish"] != plain["ops"]["publish"]
    assert with_map["ops"]["get_record"] == plain["ops"]["get_record"]
    m["operations"]["publish"]["doc_params"]["audience"] = {}       # the documented schema changed
    assert sc.interface(caps, world.ad, m)["hash"] != with_map["hash"]
    # a contract hashed from the catalogue alone is not "changed" by a map that documents the operation later
    assert sc.staleness(world.lib.current("publish_record"), world.lib, world.ad, m) == ("", "")
    assert sc.dependencies(world.lib.current("publish_record"), world.lib, m)["map"] == ["publish"]
