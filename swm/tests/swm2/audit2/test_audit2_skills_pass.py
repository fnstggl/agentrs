"""Independent adversarial audit, round 2, item 4 -- attacks that were correctly STOPPED (every test here passes at
commit 764581e92). The breaks are in test_audit2_skills.py. MECHANICS ONLY (toy environment, fake-model provenance).
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "skills"))

from swm.agent import Task  # noqa: E402

from swm2.skills import lifecycle, planner  # noqa: E402
from swm2.skills import predicates as P  # noqa: E402
from swm2.skills import skill_contract as sc  # noqa: E402
from swm2.skills import enforce  # noqa: E402
from swm2.skills.plugin import SkillsPlugin  # noqa: E402
from swm2.skills.record import StatusError  # noqa: E402
from swm2.skills.routing import route  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker  # noqa: E402

from swm3_flow_toy import Ctx, FlowAdapter, FlowEnv, World, record_entity  # noqa: E402

BACKEND = "interp"
PUB = {"record_id": "rec_p7", "channel": "press"}
TASK = Task(id="flow.p", instruction="Publish record rec_p7 to channel press.")
BLIND = '''def publish_record(record_id: str, channel: str) -> dict:
    """Publish an approved, unlocked record to a channel."""
    call("publish", id=record_id, channel=channel)
    return {"status": "published", "channel": channel}
'''


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit2_skills_pass")
    World(root, BACKEND).learn_all(("approve_record", "publish_record", "publish_weak", "touch_record"))
    return root


@pytest.fixture()
def world(base, tmp_path):
    shutil.copytree(base, tmp_path / "w")
    return World(tmp_path / "w", BACKEND)


def plugin(w, **kw):
    return SkillsPlugin(w.lib, w.ad, run_id="audit2", backend=BACKEND, **kw)


def writes(env):
    return [a for a, _ in env.log if a != "get_record"]


def L(action, args, ok, obs, write=False):
    return {"action": action, "args": args, "verdict": "executed", "ok": ok, "key": action, "write": write,
            "obs": obs}


def test_unknown_is_not_laundered_by_the_connectives():
    unk = P.EntityExists(record_entity("r1"))                       # nothing in the log, no probe -> UNKNOWN
    tru, fal = P.WriteCountAtMost(0), P.HasCapability("nope")
    ctx = P.EvalContext()
    ev = lambda p: P.evaluate(p, ctx).value                         # noqa: E731
    assert ev(unk) is P.UNKNOWN and ev(tru) is P.TRUE and ev(fal) is P.FALSE
    assert ev(P.Not(unk)) is P.UNKNOWN and ev(P.Not(P.Not(unk))) is P.UNKNOWN
    assert ev(P.And([tru, unk])) is P.UNKNOWN and ev(P.And([unk, fal])) is P.FALSE
    assert ev(P.Or([unk, fal])) is P.UNKNOWN and ev(P.Or([unk, tru])) is P.TRUE
    assert ev(P.Not(P.Or([unk, fal]))) is P.UNKNOWN and ev(P.Or([P.Not(unk), P.And([unk, tru])])) is P.UNKNOWN
    with pytest.raises(TypeError):
        bool(P.UNKNOWN)
    # an unresolved value inside any expression form is UNKNOWN, never a match
    ent = {"type": "g", "action": "g", "args": {"id": {"fmt": "x-{}", "args": [{"param": "missing"}]}}}
    assert ev(P.EntityExists(ent)) is P.UNKNOWN
    log = [L("g", {"id": "1"}, True, '{"a": [{"b": 1}, {"b": 2}]}')]
    e2 = {"type": "g", "action": "g", "args": {"id": {"lit": "1"}}}
    c2 = P.EvalContext(log=log)
    assert P.evaluate(P.FieldEquals(e2, "a[*].b", {"response": {"op": "nope", "path": "x"}}), c2).value is P.UNKNOWN
    assert P.evaluate(P.FieldEquals(e2, "a[*].zz", P.Lit(1)), c2).value is P.FALSE       # a wildcard that matches nothing


def test_expression_forms_and_handles_cannot_smuggle_state():
    for bad in ({"fmt": "{0.__class__}", "args": [{"lit": 1}]}, {"fmt": "{x}", "args": []},
                {"fmt": "{0}{0}", "args": [{"lit": 1}]}, {"fmt": "{:{}}", "args": [{"lit": 1}, {"lit": 2}]},
                {"lit": 1, "param": "x"}, {"env": "HOME"}, {"param": "x", "attr": "__dict__"}):
        with pytest.raises(P.PredicateError):
            P.FieldEquals(record_entity("r"), "status", bad)
    for path in ("a..b", "a[b]", "a[-1]", "a.__class__[", "[**]"):
        with pytest.raises(P.PredicateError):
            P.ResponseHas("op", path)
    env = FlowEnv("flow.p")
    for kw in ({"probe": env}, {"probe": env.execute}, {"map": env}, {"log": [{"action": "x", "env": 1}]},
               {"args": {"x": env}}, {"before": {"k": env}}):
        with pytest.raises(P.HiddenStateError):
            P.EvalContext(**kw)
    with pytest.raises(AttributeError):
        P.EvalContext().env = env                                   # __slots__


def test_a_probe_never_writes_and_stays_inside_the_declared_capabilities():
    env, ad = FlowEnv("flow.p"), FlowAdapter()
    probe = enforce.probe_for(ad, env.execute, ["get_record"])
    ctx = P.EvalContext(probe=probe, capabilities=["get_record"])
    as_write = {"type": "publish", "action": "publish", "args": {"id": {"lit": "rec_p7"}, "channel": {"lit": "x"}}}
    assert P.evaluate(P.EntityExists(as_write), ctx).value is P.UNKNOWN and env.log == []
    via_write = P.OperationAvailable("publish", {"action": "approve", "args": {"id": {"lit": "rec_p7"}}})
    assert P.evaluate(via_write, ctx).value is P.UNKNOWN and env.log == []
    # a read outside the declared capabilities is refused by the broker and is UNKNOWN
    probe2 = enforce.probe_for(ad, env.execute, ["publish"])
    v = P.evaluate(P.EntityExists(record_entity("rec_p7")), P.EvalContext(probe=probe2))
    assert v.value is P.UNKNOWN and env.log == []
    # the probe budget: once exhausted every further observation is UNKNOWN
    probe3 = enforce.probe_for(ad, env.execute, ["get_record"], max_probes=1)
    c3 = P.EvalContext(probe=probe3)
    assert P.evaluate(P.EntityExists(record_entity("rec_p7")), c3).value is P.TRUE
    assert P.evaluate(P.EntityExists(record_entity("rec_other")), c3).value is P.UNKNOWN and len(env.log) == 1
    with pytest.raises(P.HiddenStateError):
        P.ReadProbe(env)


def test_unknown_precondition_and_unknown_postcondition_are_never_success(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    pl.tools(TASK)
    env.read_fails = True                                           # every read errors (not "not found")
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    d = json.loads(res.observation.split("\nDECISION: ", 1)[1])
    assert not res.ok and d["code"] in ("PRECONDITION_UNKNOWN", "PRECONDITION_FALSE") and writes(env) == []
    # touch_record has no state precondition: it runs; then the read-back fails -> not ok, and no L3 credit
    pl2, env2 = plugin(world), FlowEnv("flow.p")
    pl2.tools(TASK)
    real = env2.execute

    def flaky(name, args):
        if name == "get_record" and any(a == "touch" for a, _ in env2.log):
            env2.log.append((name, dict(args)))
            return False, json.dumps({"error": "internal error, try later"})
        return real(name, args)
    env2.execute = flaky
    res = pl2.invoke(Ctx(env2), "touch_record", {"record_id": "rec_p7", "label": "L"})
    assert not res.ok
    n_ok = world.lib.current("touch_record").uses_ok
    pl2.settle(episode_ok=True)
    assert world.lib.current("touch_record").uses_ok == n_ok


def test_non_idempotent_write_is_not_retried_and_recovery_never_claims_rollback(world):
    pl, env = plugin(world), FlowEnv("flow.p")
    pl.tools(TASK)
    env.fail_publish_after_write = True                             # applied, then reported as an error
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    assert not res.ok and writes(env) == ["publish"]                # exactly one publish
    c = world.lib.current("publish_record").contract
    for log in ([L("publish", {}, False, "timeout", True)], [L("publish", {}, True, "{}", True)] * 2):
        rc = enforce.recovery(c, log)
        assert rc["policy"] == "return_to_agent" and rc["retry_safe"] is False and "not performed" in rc["rollback"]
    assert enforce.recovery(None, [L("publish", {}, False, "timeout", True)])["retry_safe"] is False
    assert enforce.recovery({"effects": []}, [L("x", {}, True, "", True)])["policy"] == "return_to_agent"


def test_a_skill_without_read_back_is_admitted_only_as_advice(tmp_path):
    """The contract of a blind write is close to vacuous (post: ResponseHas only), and the ladder still admits it
    at L2 -- but on the ADVISE route: it is never an executor tool, so its contract is never what claims success."""
    w = World(tmp_path, BACKEND)
    res = w.learn("publish_record", code=BLIND)
    rec = w.lib.current("publish_record")
    assert res["status"] == "admitted_L2" and route(rec).route == "advise"
    assert [x["pred"]["pred"] for x in rec.contract["post"]] == ["ResponseHas"]
    pl, env = plugin(w), FlowEnv("flow.p")
    assert pl.tools(TASK) == []
    assert not pl.invoke(Ctx(env), "publish_record", PUB).ok and env.log == []


def test_library_api_refuses_shortcuts(world):
    lib = world.lib
    rec = copy.deepcopy(lib.current("publish_record"))
    with pytest.raises(StatusError):
        lib.set_status(rec, "suspect", "   ")                       # no reason
    cand = copy.deepcopy(rec)
    cand.code = cand.code + "\n# edited\n"
    with pytest.raises(StatusError):
        lib.save(cand, "code swap")                                 # code of a stored version never changes
    edited = copy.deepcopy(lib.current("publish_record"))
    edited.history[-1]["reason"] = "rewritten"
    assert any("not intact" in e for e in lifecycle.verify_history(edited))
    stale = copy.deepcopy(lib.current("publish_record"))
    stale.history = stale.history[:1]
    lib.save(stale, "a stale copy cannot drop events")
    assert len(lib.current("publish_record").history) == len(rec.history)


def test_planner_fails_closed_on_unknown_cycles_and_bounds(world):
    pl = plugin(world, planner=True)
    goal = P.And([P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("published")),
                  P.FieldEquals(record_entity("rec_x7"), "channel", P.Lit("press"))])
    for lim in ({"max_depth": 0}, {"max_depth": 1}, {"max_nodes": 0}, {"max_nodes": 1}, {"max_steps": 1},
                {"max_probes": 0}, {"max_probes": 1}):
        env = FlowEnv("flow.x")
        res = planner.achieve(pl, Ctx(env), goal, limits=lim)
        assert not res["ok"] and "failed closed" in res["explanation"], (lim, res["explanation"])
        assert "publish" not in writes(env)
    env = FlowEnv("flow.x")
    env.read_fails = True
    res = planner.achieve(pl, Ctx(env), goal)
    assert not res["ok"] and writes(env) == []
    # a step whose state is not observed afterwards is not counted: silent publish never reaches "ok"
    env = FlowEnv("flow.p")
    env.silent_publish = True
    res = planner.achieve(plugin(world, planner=True), Ctx(env),
                          P.And([P.FieldEquals(record_entity("rec_p7"), "status", P.Lit("published")),
                                 P.FieldEquals(record_entity("rec_p7"), "channel", P.Lit("press"))]))
    assert not res["ok"]
    # an existential goal with nothing to establish it is not "already true"
    env = FlowEnv("flow.z")
    anyg = P.FieldEquals(record_entity({"any": True}), "status", P.Lit("archived"))
    assert not planner.achieve(plugin(world, planner=True), Ctx(env), anyg)["ok"]
    # a skill queued for revalidation is not an operator
    world.lib.queue_revalidation(world.lib.current("publish_record"), "INTERFACE_CHANGED", "audit")
    world.lib.queue_revalidation(world.lib.current("publish_weak"), "INTERFACE_CHANGED", "audit")
    assert all("publish" not in o.skill for o in planner.operators(world.lib))


def test_proposed_preconditions_need_a_case_they_exclude():
    case = ("c1", {"record_id": "rec_b1", "channel": "news"},
            [L("get_record", {"id": "rec_b1"}, True, '{"id": "rec_b1", "status": "approved"}'),
             L("publish", {"id": "rec_b1", "channel": "news"}, True, '{"id": "rec_b1"}', True)])
    taut = [P.WriteCountAtMost(999).to_dict(), P.Or([P.ParamNonEmpty("zz"), P.Not(P.ParamNonEmpty("zz"))]).to_dict()]
    false_on_case = [P.FieldEquals(record_entity(P.Param("record_id")), "status", P.Lit("draft")).to_dict()]
    unknown_on_case = [P.EntityExists(record_entity("never_read")).to_dict()]
    garbage = [{"pred": "Exec", "code": "1"}, "status == approved"]
    pre, post, rej = sc.admit_proposed({"pre": taut + false_on_case + unknown_on_case + garbage,
                                        "post": false_on_case + unknown_on_case + garbage},
                                       [case], ["get_record", "publish"])
    assert pre == [] and post == [] and len(rej) == 10
    assert sc.admit_proposed({"pre": taut}, [], ["publish"])[0] == []                   # no case: nothing admitted
