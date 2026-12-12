"""SWM3: automatic composition of admitted skills from their contracts (planner.py).

MECHANICS ONLY (scripted fake model, the record-workflow toy, backend ``interp``). Three single-purpose skills are
admitted separately -- approve_record, publish_record, unlock_record -- each validated on records that were already
in the state it needs. No test, trace or validation case ever ran two of them as one workflow, and the record ids
used below (rec_x7, rec_y7, rec_q7, rec_z7) appear in no trace and no regression case.
"""
from __future__ import annotations

import json
import shutil

import pytest

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.runtime import run_task
from swm2.skills import planner
from swm2.skills import predicates as P
from swm2.skills.plugin import SkillsPlugin

from swm3_flow_toy import INSTANCES, Ctx, FlowEnv, World, flow_trace, record_entity

BACKEND = "interp"


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("swm3_planner_base")
    World(root, BACKEND).learn_all()
    return root


@pytest.fixture()
def world(base, tmp_path):
    shutil.copytree(base, tmp_path / "w")
    return World(tmp_path / "w", BACKEND)


def plugin(w, **kw):
    return SkillsPlugin(w.lib, w.ad, run_id="swm3_plan", backend=BACKEND, planner=True, **kw)


def published(rid: str, channel: str = "press") -> P.Pred:
    ent = record_entity(rid)
    return P.And([P.FieldEquals(ent, "status", P.Lit("published")), P.FieldEquals(ent, "channel", P.Lit(channel))])


def writes(env) -> list[str]:
    return [a for a, _ in env.log if a != "get_record"]


def test_the_workflow_was_never_executed_as_a_whole(world):
    seen_ids = {a["id"] for r in ("flow.t1", "flow.t2", "flow.t3") for s in flow_trace(r).steps
                for a in [s.args] if "id" in a}
    case_ids = {v for rec in world.lib.records() for c in rec.regression_cases for v in c.args.values()}
    for rid in ("rec_x7", "rec_y7", "rec_q7", "rec_z7"):
        assert rid not in seen_ids and rid not in case_ids
    for r in ("flow.t1", "flow.t2", "flow.t3"):                    # no trace approves and publishes the same record
        acts = [(s.action, s.args.get("id")) for s in flow_trace(r).steps if s.action in ("approve", "publish")]
        assert len({i for _, i in acts}) == len(acts)
    assert all(not rec.uses for rec in world.lib.admitted())       # and there is no hand-made composite
    assert INSTANCES["flow.x"]["records"][0]["status"] == "draft"


def test_operators_and_unification_come_from_the_contracts(world):
    ops = {o.skill: o for o in planner.operators(world.lib)}
    assert sorted(ops) == ["approve_record", "publish_record", "unlock_record"]
    ent = record_entity(P.Param("record_id"))
    assert P.FieldEquals(ent, "status", P.Lit("published")) in ops["publish_record"].effects
    assert P.FieldEquals(ent, "channel", P.Param("channel")) in ops["publish_record"].effects
    assert P.FieldEquals(ent, "status", P.Lit("approved")) in ops["publish_record"].pre
    assert all(o.cost >= 1 for o in ops.values())
    g = P.FieldEquals(record_entity("rec_x7"), "channel", P.Lit("press"))
    assert planner.unify(P.FieldEquals(ent, "channel", P.Param("channel")), g) == {"record_id": "rec_x7",
                                                                                 "channel": "press"}
    assert planner.unify(P.FieldEquals(ent, "status", P.Lit("published")), g) is None          # another field
    assert planner.unify(P.FieldEquals(ent, "status", P.Lit("published")),
                         P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("approved"))) is None
    assert planner.unify(P.FieldEquals(ent, "status", P.Lit("published")),
                         P.FieldEquals(record_entity({"any": True}), "status", P.Lit("published"))) == {}
    est = planner.establishers(world.lib, P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("approved")))
    assert [(e["skill"], e["binding"], e["unbound"]) for e in est] == [("approve_record", {"record_id": "rec_x7"}, [])]
    # a parameter the goal does not determine is reported, and filled from ``given`` when offered
    g2 = P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("published"))
    assert planner.establishers(world.lib, g2)[0]["unbound"] == ["channel"]
    assert planner.establishers(world.lib, g2, given={"channel": "press"})[0]["unbound"] == []
    # a skill that is not executable, or is queued for revalidation, is not an operator
    world.lib.queue_revalidation(world.lib.current("unlock_record"), "INTERFACE_CHANGED", "test")
    assert sorted(o.skill for o in planner.operators(world.lib)) == ["approve_record", "publish_record"]


def test_two_admitted_skills_are_composed_to_reach_a_goal_on_an_unseen_record(world):
    pl, env = plugin(world), FlowEnv("flow.x")                     # rec_x7 is a draft
    ctx = Ctx(env)
    res = planner.achieve(pl, ctx, published("rec_x7"))
    assert res["ok"] and res["replans"] == 0, res["explanation"]
    assert [(s["skill"], s["args"]) for s in res["plans"][0]["steps"]] == [
        ("approve_record", {"record_id": "rec_x7"}),
        ("publish_record", {"record_id": "rec_x7", "channel": "press"})]            # dependency order
    assert [(e["skill"], e["ok"], e["pre"], e["post"]) for e in res["executed"]] == [
        ("approve_record", True, True, "TRUE"), ("publish_record", True, True, "TRUE")]
    assert writes(env) == ["approve", "publish"]
    assert env.records["rec_x7"]["status"] == "published" and env.records["rec_x7"]["channel"] == "press"
    assert [c["value"] for c in res["goal_check"]] == ["TRUE", "TRUE"] and all(c["by"] == "observation"
                                                                                for c in res["goal_check"])
    # every step went through the normal executor: a use each, with its pre-check and its postconditions
    assert [(u["skill"], u["route"], u["pre_check"]["allow"], u["post"]) for u in pl.uses] == [
        ("approve_record", "execute", True, "TRUE"), ("publish_record", "execute", True, "TRUE")]
    assert set(ctx.sources) == {"probe:skills", "skill:approve_record", "skill:publish_record"}
    recs = pl.settle(episode_ok=True)                              # and both uses count as L3 evidence
    assert sorted((r.name, r.uses_ok) for r in recs) == [("approve_record", 1), ("publish_record", 1)]
    # a goal that already holds needs no step and writes nothing
    env2 = FlowEnv("flow.z")
    res = planner.achieve(plugin(world), Ctx(env2), published("rec_z7", "old"))
    assert res["ok"] and res["executed"] == [] and writes(env2) == [] and res["explanation"] == "the goal already holds"
    # a different starting state gives a different plan for the same goal: nothing here is scripted per task
    env3 = FlowEnv("flow.q")                                       # approved but locked
    res = planner.achieve(plugin(world), Ctx(env3), published("rec_q7"))
    assert res["ok"] and [e["skill"] for e in res["executed"]] == ["unlock_record", "publish_record"]
    assert writes(env3) == ["unlock", "publish"]


def test_replans_on_an_unexpected_observation(world):
    """On this instance approving a record also locks it -- something no validation case of approve_record showed
    and its contract does not mention. The plan [approve, publish] breaks at publish's precondition; the planner
    re-plans from the state it now observes and inserts unlock_record."""
    pl, env = plugin(world), FlowEnv("flow.y")
    res = planner.achieve(pl, Ctx(env), published("rec_y7"))
    assert res["ok"] and res["replans"] == 1, res["explanation"]
    assert [[s["skill"] for s in p["steps"]] for p in res["plans"]] == [
        ["approve_record", "publish_record"], ["unlock_record", "publish_record"]]
    assert [(e["skill"], e["ok"], e["code"]) for e in res["executed"]] == [
        ("approve_record", True, ""), ("publish_record", False, "PRECONDITION_FALSE"),
        ("unlock_record", True, ""), ("publish_record", True, "")]
    assert "publish_record did not succeed" in res["replan_reasons"][0]
    assert writes(env) == ["approve", "unlock", "publish"]         # the rejected publish wrote nothing
    assert env.records["rec_y7"] == {**env.records["rec_y7"], "status": "published", "locked": False,
                                     "channel": "press"}
    # with replanning disabled the same run fails closed after the first plan breaks -- and says so
    env2 = FlowEnv("flow.y")
    res = planner.achieve(plugin(world), Ctx(env2), published("rec_y7"), limits={"max_replans": 0})
    assert not res["ok"] and res["explanation"].startswith("failed closed after 0 replan(s)")
    assert writes(env2) == ["approve"] and env2.records["rec_y7"]["status"] == "approved"


def test_no_plan_fails_closed_with_an_explanation(world):
    pl, env = plugin(world), FlowEnv("flow.x")
    goal = P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("archived"))      # no skill establishes this
    res = planner.achieve(pl, Ctx(env), goal)
    assert not res["ok"] and res["executed"] == [] and writes(env) == []
    assert res["explanation"].startswith("failed closed: no plan within the bounds")
    assert "no admitted skill has an effect that establishes" in res["explanation"]
    # bounded: the two-step plan needs depth 2
    res = planner.achieve(pl, Ctx(env), published("rec_x7"), limits={"max_depth": 1})
    assert not res["ok"] and "depth limit 1 reached" in res["explanation"] and writes(env) == []
    res = planner.achieve(pl, Ctx(env), published("rec_x7"), limits={"max_nodes": 1})
    assert not res["ok"] and "node limit 1 reached" in res["explanation"] and writes(env) == []
    # a required parameter that neither the goal nor ``given`` determines: no guess is made
    res = planner.achieve(pl, Ctx(env), P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("published")))
    assert not res["ok"] and "channel" in res["explanation"] and writes(env) == []
    assert planner.achieve(pl, Ctx(env), P.FieldEquals(record_entity("rec_x7"), "status", P.Lit("published")),
                           given={"channel": "press"})["ok"]
    # unknown state is not planned over: with the read failing, nothing is executed
    env2 = FlowEnv("flow.x")
    env2.read_fails = True
    res = planner.achieve(plugin(world), Ctx(env2), published("rec_x7"))
    assert not res["ok"] and writes(env2) == []
    # an unobservable record, and a goal that is not a predicate
    env3 = FlowEnv("flow.x")
    assert not planner.achieve(plugin(world), Ctx(env3), published("rec_nope"))["ok"] and writes(env3) == []
    env3 = FlowEnv("flow.x")
    res = planner.achieve(plugin(world), Ctx(env3), {"pred": "Publish", "id": "rec_x7"})
    assert not res["ok"] and "not a predicate" in res["explanation"] and env3.log == []
    # a skill whose use failed is not planned again for the goal
    env4 = FlowEnv("flow.x")
    env4.publish_channel_override = "spam"
    res = planner.achieve(plugin(world), Ctx(env4), published("rec_x7"))
    assert not res["ok"] and writes(env4) == ["approve", "publish"]                 # one publish, never a second
    assert res["executed"][-1]["code"] == "PARTIAL_EXECUTION" and "failed closed" in res["explanation"]


class ScriptedExecutor:
    def __init__(self, tool: str, args: dict):
        self.turns = [[(tool, args)], "done"]
        self.seen_tools: list[str] = []

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        self.seen_tools = [t["function"]["name"] for t in tools or []]
        t = self.turns.pop(0)
        u = Usage(prompt_tokens=1, completion_tokens=1, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": "c0", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in t]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


def test_one_planner_tool_behind_a_flag_default_off(world):
    task = Task(id="flow.x", instruction="Publish record rec_x7 to channel press.")
    off = SkillsPlugin(world.lib, world.ad, backend=BACKEND)        # the default: no planner tool
    assert off.planner is False and planner.PLAN_TOOL not in [t.name for t in off.tools(task)]
    on = plugin(world)
    names = [t.name for t in on.tools(task)]
    assert names.count(planner.PLAN_TOOL) == 1 and len(names) == 4  # ONE tool, next to the three skill tools
    spec = next(t for t in on.tools(task) if t.name == planner.PLAN_TOOL)
    assert "publish_record" in spec.description and spec.parameters["required"] == ["goal"]
    # through the runtime loop, as the executor would call it
    env = FlowEnv("flow.x")
    ex = ScriptedExecutor(planner.PLAN_TOOL, {"goal": published("rec_x7").to_dict()})
    ep, _ctx = run_task(ex, env, task, [on], env_name="flow")
    assert planner.PLAN_TOOL in ex.seen_tools
    assert env.records["rec_x7"]["status"] == "published" and writes(env) == ["approve", "publish"]
    srcs = [t.source for t in ep.transitions]
    assert "skill:approve_record" in srcs and "skill:publish_record" in srcs and "probe:skills" in srcs
    assert on.plans[-1]["ok"] and [e["skill"] for e in on.plans[-1]["executed"]] == ["approve_record",
                                                                                      "publish_record"]
    # plan only (execute=false): nothing is written
    env2 = FlowEnv("flow.x")
    res = spec.handler(Ctx(env2), {"goal": published("rec_x7").to_dict(), "execute": False})
    out = json.loads(res.observation)
    assert res.ok and [s["skill"] for s in out["steps"]] == ["approve_record", "publish_record"] and writes(env2) == []
    res = spec.handler(Ctx(env2), {"goal": "not json"})
    assert not res.ok and writes(env2) == []


def test_a_false_precondition_proposes_and_can_execute_an_establishing_plan(world):
    """Executor enforcement (plugin.invoke): by default the establishing skill is proposed; with ``auto_establish``
    it is executed first, through the same planner, and the original call then runs."""
    args = {"record_id": "rec_x7", "channel": "press"}
    pl, env = plugin(world), FlowEnv("flow.x")
    res = pl.invoke(Ctx(env), "publish_record", args)
    d = json.loads(res.observation.split("\nDECISION: ", 1)[1])
    assert not res.ok and d["code"] == "PRECONDITION_FALSE" and writes(env) == []
    assert [(e["skill"], e["args"]) for e in d["establish"]] == [("approve_record", {"record_id": "rec_x7"})]
    pl2, env2 = plugin(world, auto_establish=True), FlowEnv("flow.x")
    res = pl2.invoke(Ctx(env2), "publish_record", args)
    assert res.ok and writes(env2) == ["approve", "publish"] and env2.records["rec_x7"]["status"] == "published"
    assert [u["skill"] for u in pl2.uses if u.get("pre")] == ["approve_record", "publish_record"]
    # nothing can establish "the service is connected": the call is handed back, nothing written
    pl3, env3 = plugin(world, auto_establish=True), FlowEnv("flow.x")
    env3.down = True
    res = pl3.invoke(Ctx(env3), "publish_record", args)
    assert not res.ok and writes(env3) == []
