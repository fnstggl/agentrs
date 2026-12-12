"""Online (intra-task) learning: the per-turn context hook of the loop, typed events, the task-local overlay, the
three-arm comparison, gated promotion, interruption and stale-snapshot safety, and the live ``SWMv2.step`` path."""
import json
import shutil

import pytest
from ctl_helpers import (GET_ACCOUNTS, GET_CHAT, GET_MAIL, INSTRUCTION, K_QUOTE, SCOPE, LatestOnlyExecutor, Script,
                         Store, Workspace, WorkspaceDev, chat_run, log_lines, mail_run, quote, seed_system,
                         system_prompt, tool_names)
from swm.agent import Task
from swm2.control import (EVENT_TYPES, ControlConfig, Controller, EventBus, FastLearner, TaskState)
from swm2.control.events import ActionExecuted
from swm2.control.overlay import required_fields
from swm2.core import SWMConfig, SWMv2
from swm2.knowledge import Repository
from swm2.runtime.loop import CONTEXT_HEADER, BasePlugin, run_task

TASK = Task(id="t1", instruction=INSTRUCTION.format(name="Acme"))
NOMAIL = "quote-acme@nomail"


def seeded(tmp_path, *extra):
    # NOTE: a write that worked ONCE is ``conditional_unknown`` (extraction version 3) and is shown "check first",
    # never as a plan (test_control_decision.py); tests that need the chat PLAN add a second chat run
    return Store(tmp_path).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"), *extra)


def tools_out(ep):
    return [m["content"] for m in ep.messages if m["role"] == "tool"]


# ================================================================================================ the loop hook
class Noter(BasePlugin):
    name = "noter"

    def __init__(self):
        self.calls = []

    def before_turn(self, ctx):
        self.calls.append((ctx.turn, len(ctx.transitions)))
        return f"note for turn {ctx.turn}" if ctx.turn in (0, 2) else None


def test_before_turn_is_not_called_unless_online_context_is_on():
    p = Noter()
    ep, _ = run_task(Script([GET_CHAT, GET_ACCOUNTS]), Workspace(), TASK, [p])
    assert p.calls == [] and not any(CONTEXT_HEADER in m["content"] for m in ep.messages)


@pytest.mark.parametrize("role", ["tool", "system"])
def test_context_notes_are_appended_and_nothing_already_sent_is_rewritten(role):
    p, sc = Noter(), Script([GET_CHAT, GET_ACCOUNTS, GET_CHAT])
    ep, ctx = run_task(sc, Workspace(), TASK, [p], online_context=True, context_role=role)
    assert p.calls == [(0, 0), (1, 1), (2, 2), (3, 3)]  # one decision boundary before every executor turn
    seen = [s["messages"] for s in sc.seen]
    for a, b in zip(seen, seen[1:]):  # prompt-cache friendliness: every request extends the previous one
        assert b[: len(a)] == a
    assert all(s[0] == seen[0][0] for s in seen)  # the system prompt never changes
    note2 = f"{CONTEXT_HEADER} note for turn 2"
    if role == "tool":
        assert seen[0][1]["content"].endswith(f"{CONTEXT_HEADER} note for turn 0")
        assert seen[2][-1]["role"] == "tool" and seen[2][-1]["content"].endswith(note2)
        assert CONTEXT_HEADER not in seen[1][-1]["content"]
    else:
        assert seen[0][-1] == {"role": "system", "content": f"{CONTEXT_HEADER} note for turn 0"}
        assert seen[2][-1] == {"role": "system", "content": note2}
    assert [(n.turn, n.plugin) for n in ctx.context_notes] == [(0, "noter"), (2, "noter")]


def test_a_failing_before_turn_hook_costs_its_note_not_the_task():
    class Bad(BasePlugin):
        name = "bad"

        def before_turn(self, ctx):
            raise RuntimeError("boom")
    ep, ctx = run_task(Script([GET_CHAT]), Workspace(), TASK, [Bad()], online_context=True)
    assert ep.stopped == "final" and any(e["kind"] == "before_turn_exception" for e in ep.events)


# ================================================================================================ events, overlay
def test_typed_runtime_events_are_published_on_the_bus(tmp_path):
    st = seeded(tmp_path, chat_run(9, "Garnet"))
    missing = ("api_fetch", {"method": "GET", "url": "https://api.fakecrm.test/v1/nowhere"})
    sc = Script([GET_MAIL, GET_MAIL, GET_ACCOUNTS, quote(15), quote(15), quote(15, approver="x"), GET_CHAT,
                 GET_ACCOUNTS, GET_CHAT, GET_ACCOUNTS, missing])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:ev")
    seen = []
    c.bus.subscribe(None, seen.append)
    ep, ctx = run_task(sc, Workspace(mail_connected=False, needs_approver=True), TASK, [c], online_context=True,
                       max_turns=12)
    kinds = [e.kind for e in seen]
    assert set(kinds) == {t.__name__ for t in EVENT_TYPES}, set(t.__name__ for t in EVENT_TYPES) - set(kinds)
    assert [e.id for e in seen] == [f"ev{i + 1}" for i in range(len(seen))] and not c.bus.errors
    assert kinds.count("ActionExecuted") == kinds.count("TransitionObserved") == len(ep.transitions) == 11
    assert kinds.count("ObservationReceived") == 11 and kinds[-1] == "TaskCompleted"
    cons = {(e.constraint, e.status) for e in seen if e.kind == "ConstraintDiscovered"}
    assert cons == {("service_not_connected", "observed"), ("requires_field", "observed"),
                    ("works_with_fields", "provisional"), ("endpoint_missing", "observed")}
    rep = [(e.what, e.count) for e in seen if e.kind == "ProcedureRepeated"]
    assert ("identical_call", 2) in rep and ("sequence", 2) in rep
    novel = {(e.what, e.name) for e in seen if e.kind == "NovelStateDiscovered"}
    assert ("service", "mailbox") in novel and ("operation", "get_fakecrm/v1/nowhere") in novel
    pf = [e for e in seen if e.kind == "PredictionFailed"]
    assert pf and pf[0].key == K_QUOTE and pf[0].expected == "ok"  # a step of a shown plan failed
    act = next(e for e in seen if e.kind == "ActionExecuted")
    assert (act.action_index, act.action, act.ok) == (0, "api_fetch", False)


def test_a_broken_subscriber_does_not_break_the_task():
    bus = EventBus()
    bus.subscribe(ActionExecuted, lambda e: 1 / 0)
    state = TaskState("x", SCOPE)
    FastLearner(state, bus)
    bus.publish(ActionExecuted(action_index=0, action="api_fetch", args=dict(GET_CHAT[1]), ok=True,
                               observation="{}"))
    assert len(state.steps) == 1 and bus.errors and bus.errors[0]["kind"] == "ActionExecuted"


def test_required_field_patterns():
    assert required_fields("Missing required field: approver") == ["approver"]
    assert required_fields('{"errorCode":"REQUIRED_FIELD_MISSING","message":"Required fields are missing: '
                           '[LastName, Company]"}') == ["LastName", "Company"]
    assert required_fields("'email' is required") == ["email"]
    assert required_fields("parameter channel is required") == ["channel"]
    assert required_fields("Record not found") == [] and required_fields("the server is required to rest") == []


def test_overlay_entries_carry_status_event_and_created_available_used_indices(tmp_path):
    st = seeded(tmp_path)
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15), quote(15), quote(15, approver="lead")])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False, max_items=1), episode="ws:ov")
    ep, _ = run_task(sc, Workspace(mail_connected=False, needs_approver=True), TASK, [c], online_context=True)
    c.finish(1.0, True)
    ov = {x["kind"] + ":" + x["key"]: x for x in log_lines(tmp_path) if x["type"] == "overlay"}
    nc = ov["service_not_connected:mailbox"]
    assert nc["status"] == "observed" and nc["event_id"].startswith("ev") and nc["subject"] == {"service": "mailbox"}
    # created by action 0; resolvable at the boundary before action 1; it withdrew the mail plan there
    assert (nc["created_at"], nc["available_at"]) == (0, 1) and nc["used_at"] == [1]
    rf = ov[f"requires_field:{K_QUOTE}|approver"]
    assert rf["status"] == "observed" and (rf["created_at"], rf["available_at"]) == (2, 3)
    assert rf["used_at"] == [4]  # the executor repeated the call without the field: the fact was injected before 4
    assert rf["evidence"] == [2, 3]
    ww = ov[f"works_with_fields:{K_QUOTE}|approver"]
    assert ww["status"] == "provisional" and ww["created_at"] == 4 and ww["used_at"] == []
    assert ww["available_at"] == 5  # the boundary before the executor's final turn
    tool = tools_out(ep)
    assert "needs field approver (the error at action 3 named it)" in tool[3] and "approver" not in tool[1]
    assert "needs field approver" not in tool[2]  # one failure is in the conversation already: nothing is repeated


def test_a_provisional_inference_is_logged_but_not_served(tmp_path):
    st = seeded(tmp_path)
    sc = Script([quote(15), quote(15, approver="lead"), quote(15), GET_CHAT])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:prov")
    ep, _ = run_task(sc, Workspace(needs_approver=True), TASK, [c], online_context=True)
    c.finish(1.0, True)
    prov = [e for e in c.state.overlay.entries.values() if e.status == "provisional"]
    assert [e.kind for e in prov] == ["works_with_fields"]
    recs = [cd for d in log_lines(tmp_path) if d["type"] == "decision" for cd in d["candidates"]
            if cd["id"] == prov[0].id]
    assert recs and all(r["reason"] == "low_confidence" and r["status"] == "provisional" for r in recs)
    assert not any("succeeded after adding" in t for t in tools_out(ep))


# ================================================================================================ three arms
def arm(tmp_path, name, online, controller=True, policy_sources=False, max_items=1, kinds=None):
    """One run of the memoryless executor in a workspace whose mailbox is NOT connected."""
    st = seeded(tmp_path / name, chat_run(9, "Garnet"), mail_run(8, "Fjord"))
    env, ex = Workspace(mail_connected=False), LatestOnlyExecutor()
    plugins = []
    if controller:
        plugins = [Controller(tmp_path / name, st.repo, SCOPE, episode=f"ws:{name}",
                              cfg=ControlConfig(policy_sources=policy_sources, max_items=max_items, kinds=kinds))]
    ep, _ = run_task(ex, env, TASK, plugins, online_context=online, max_turns=6)
    if plugins:
        plugins[0].finish(env.score(), env.score() >= 1.0)
    urls = [a["url"].rsplit("/", 1)[-1] for _, a in env.calls]
    return env.score(), urls, ep, ex, (plugins[0] if plugins else None), st


def test_overlay_fact_from_action_i_changes_the_context_before_action_i_plus_1_and_the_action(tmp_path):
    # arm 1: online context
    s1, urls1, ep1, ex1, c1, st = arm(tmp_path, "online", True)
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    assert "GET mailbox/v1/messages" in system_prompt(ex1) and "GET chatter" not in system_prompt(ex1)
    t1 = tools_out(ep1)
    assert "No mailbox account is connected" in t1[0]                      # action 0 fails
    assert f"{CONTEXT_HEADER} Plan (" in t1[0] and "GET chatter/v1/history" in t1[0]  # injected before action 1
    assert urls1 == ["messages", "history", "quotes"] and s1 == 1.0        # a different, better action
    fact = c1.state.overlay.get("service_not_connected", "mailbox")
    assert (fact.created_at, fact.available_at, fact.used_at, fact.status) == (0, 1, [1], "observed")
    assert c1.shown[mail].withdrawn == {"at_action": 0, "reason": "precondition_false:service_available(mailbox)",
                                        "overlay": [fact.id]}
    d1 = [d for d in log_lines(tmp_path / "online") if d["type"] == "decision"][1]
    assert d1["action_index"] == 1 and [s["id"] for s in d1["selected"]] == [chat]
    rej = {cd["id"]: cd["reason"] for cd in d1["candidates"]}
    assert rej[mail] == "withdrawn:precondition_false:service_available(mailbox)"
    out = {o["item"]: o["outcome"] for o in log_lines(tmp_path / "online") if o["type"] == "outcome"}
    assert out == {mail: "ignored", chat: "followed"}

    # arm 2: the same controller, post-task-only (no decision boundary inside the task)
    s2, urls2, ep2, ex2, c2, _ = arm(tmp_path, "post", False)
    assert system_prompt(ex2) == system_prompt(ex1)                        # identical start
    assert not any(CONTEXT_HEADER in t for t in tools_out(ep2))
    assert set(urls2) == {"messages"} and len(urls2) == 6 and s2 == 0.0    # keeps calling the dead service
    fact2 = c2.state.overlay.get("service_not_connected", "mailbox")       # learned, but too late to matter
    assert fact2.created_at == 0 and fact2.available_at is None

    # arm 3: no controller -- the executor has only what the conversation gives it (here: the newest result)
    s3, urls3, ep3, ex3, _, _ = arm(tmp_path, "plain", False, controller=False)
    assert set(urls3) == {"messages"} and s3 == 0.0
    # the error text was in front of it every turn: conversation memory alone does not name the alternative
    assert all("No mailbox account is connected" in t for t in tools_out(ep3))


def test_what_the_overlay_adds_is_the_alternative_not_the_error(tmp_path):
    """The executor that ignores injected notes sees the same errors as arm 1 and still fails: the gain comes from
    the context the controller resolves against the overlay, not from the observation itself."""
    st = seeded(tmp_path, chat_run(9, "Garnet"))
    env, ex = Workspace(mail_connected=False), LatestOnlyExecutor(use_notes=False)
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False, max_items=1), episode="ws:deaf")
    ep, _ = run_task(ex, env, TASK, [c], online_context=True, max_turns=6)
    assert env.score() == 0.0 and f"{CONTEXT_HEADER} Plan (" in tools_out(ep)[0]


def test_policy_source_hint_is_replaced_when_its_service_is_not_connected(tmp_path):
    s1, urls1, ep1, ex1, c1, _ = arm(tmp_path, "hint", True, policy_sources=True, kinds=("source_hint",))
    assert "check the mailbox" in system_prompt(ex1)
    t = tools_out(ep1)
    assert f"{CONTEXT_HEADER} Where the governing instructions usually live" in t[0]
    assert "check the team channel history" in t[0] and "mailbox" not in t[0].split(CONTEXT_HEADER)[1]
    assert urls1 == ["messages", "history", "quotes"] and s1 == 1.0
    kinds = {s.cand.id: (s.cand.kind, bool(s.withdrawn)) for s in c1.shown.values()}
    assert sorted(kinds.values()) == [("source_hint", False), ("source_hint", True)]


def test_a_similar_experience_whose_service_is_not_connected_is_not_shown_once_that_is_known(tmp_path):
    """Same task wording, same score -- but after the workspace said the mailbox is not connected (observed
    mid-task), the mail-based experience is not applicable: recall does not return it either."""
    st = seeded(tmp_path, chat_run(9, "Garnet"))
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    sc = Script([GET_MAIL, ("recall", {"query": "plan to prepare the discount quote following the discount policy"})])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False, max_items=1), episode="ws:rc")
    ep, _ = run_task(sc, Workspace(mail_connected=False), TASK, [c], online_context=False)
    c.finish(0.0, False)
    out = tools_out(ep)[1]
    assert "GET chatter/v1/history" in out and "GET mailbox" not in out
    rec = [d for d in log_lines(tmp_path) if d["type"] == "decision" and d["trigger"] == "recall"][0]
    rej = {cd["id"]: cd for cd in rec["candidates"]}
    assert rej[mail]["reason"].startswith("withdrawn:precondition_false") and rej[chat]["selected"]
    # ... and in a workspace where the mailbox works, the same experience stays in force
    other = tmp_path / "connected"
    other.mkdir()
    so = seeded(other, chat_run(9, "Garnet"))
    c2 = Controller(other, so.repo, SCOPE, cfg=ControlConfig(policy_sources=False, max_items=1), episode="ws:ok")
    run_task(Script([GET_MAIL, GET_ACCOUNTS]), Workspace(), TASK, [c2], online_context=True)
    assert c2.shown[mail].withdrawn is None and chat not in c2.shown


# ================================================================================================ SWMv2 live path
R2ISH = dict(l3_every=0, wm_predict_tool=False, smap_learn=True, note_bits=1e9, controller=True, online_context=True)


@pytest.fixture(scope="module")
def seed_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("seed") / "system"
    seed_system(root)
    return root


def load(seed_root, tmp_path, name, executor, **cfg):
    root = tmp_path / name
    shutil.copytree(seed_root, root)
    return SWMv2.load(root, config=SWMConfig(**{**R2ISH, **cfg}), executor_llm=executor, is_read=WorkspaceDev.is_read)


def test_three_arms_through_swmv2_step(seed_root, tmp_path):
    dev = WorkspaceDev()
    res = {}
    for name, cfg in (("online", {}), ("post", {"online_context": False}),
                      ("plain", {"controller": False, "use_knowledge_plugin": False})):
        ex = LatestOnlyExecutor()
        swm = load(seed_root, tmp_path, name, ex, control={"policy_sources": False, "max_items": 1}, **cfg)
        rec = swm.step(dev, NOMAIL)
        res[name] = (rec["feedback"]["score"], [a["url"].rsplit("/", 1)[-1] for _, a in dev.envs[NOMAIL].calls], ex,
                     swm, rec)
        assert not [j for j in swm.journal() if j["kind"] == "controller_error"]
    assert res["online"][0] == 1.0 and res["online"][1] == ["messages", "history", "quotes"]
    assert res["post"][0] == 0.0 and set(res["post"][1]) == {"messages"}
    assert res["plain"][0] == 0.0 and set(res["plain"][1]) == {"messages"}
    assert system_prompt(res["online"][2]) == system_prompt(res["post"][2]) != system_prompt(res["plain"][2])
    # the controller really ran on the live path: its log, with the verified score, sits under the system root
    swm, rec = res["online"][3], res["online"][4]
    lines = log_lines(swm.root)
    epi = [x for x in lines if x["type"] == "episode"][-1]
    assert epi["episode"] == f"ws:{rec['episode']}" and epi["score"] == 1.0 and epi["decisions"] == 4
    assert [d["trigger"] for d in lines if d["type"] == "decision"] == ["task_start", "turn", "turn", "turn"]
    tr = json.loads(open(rec["trace_path"]).read())
    assert tr["controller"]["finish"]["presented"] >= 2 and tr["controller"]["lookup_tool"] is True
    assert tr["config"]["controller"] is True and tr["config"]["online_context"] is True
    assert tool_names(res["online"][2]) == ["api_fetch", "recall"]  # one lookup tool; no wm, no map, no wm_predict
    assert tool_names(res["plain"][2]) == ["api_fetch"]
    # with the controller off nothing of it is written
    assert not (res["plain"][3].root / "control").exists()


def test_controller_on_the_live_toy_path_and_defaults_unchanged(tmp_path):
    from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev
    dev = ToyShopDev(n_tasks=4, seed=0)
    swm = SWMv2(tmp_path / "on", SWMConfig(engine="E4", l3_every=0, controller=True, online_context=True),
                executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    recs = [swm.step(dev, r) for r in dev.task_refs()[:3]]
    lines = log_lines(tmp_path / "on")
    eps = [x for x in lines if x["type"] == "episode"]
    assert [e["episode"] for e in eps] == [f"toyshop:{r['episode']}" for r in recs]
    assert all(e["score"] == r["feedback"]["score"] for e, r in zip(eps, recs))
    for r in recs:
        n = sum(1 for x in lines if x["type"] == "decision" and x["episode"] == f"toyshop:{r['episode']}")
        assert n == r["summary"]["turns"]  # a decision at task start and before every later turn
        tr = json.loads(open(r["trace_path"]).read())
        assert "knowledge" not in tr and "controller" in tr and tr["wm"]["steps"]  # the package is replaced
    assert not [j for j in swm.journal() if j["kind"] == "controller_error"]
    # default config: no controller, no log, the old knowledge package
    off = SWMv2(tmp_path / "off", SWMConfig(engine="E4", l3_every=0), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    r = off.step(dev, dev.task_refs()[0])
    tr = json.loads(open(r["trace_path"]).read())
    assert "controller" not in tr and "package" in tr["knowledge"] and not (tmp_path / "off" / "control").exists()


def test_controller_on_the_live_automationbench_path(tmp_path):
    pytest.importorskip("automationbench")
    from swm2.core.fakes import ScriptedABExecutor
    from swm2.envs.ab import ABDev, ab_is_read, dev_task_names
    ref = sorted(n for n in dev_task_names() if n.startswith("support."))[0]
    dev = ABDev([ref])
    ex = ScriptedABExecutor()
    swm = SWMv2(tmp_path, SWMConfig(l3_every=0, controller=True, online_context=True, smap_learn=True,
                                    wm_predict_tool=False, note_bits=1e9), executor_llm=ex, is_read=ab_is_read)
    rec = swm.step(dev, ref)
    lines = log_lines(tmp_path)
    ds = [x for x in lines if x["type"] == "decision"]
    assert len(ds) == rec["summary"]["turns"] == 5 and ds[0]["trigger"] == "task_start"
    assert ds[0]["selected"] == [] and ds[0]["n_candidates"] == 0  # a fresh system: nothing to select
    epi = [x for x in lines if x["type"] == "episode"][0]
    assert epi["episode"] == f"automationbench:{rec['episode']}" and epi["score"] == rec["feedback"]["score"]
    assert epi["lookup_tool_offered"] is False and epi["actions"] == 4
    # the fast learner read the 401 of the live environment; the executor then called the service again, so the
    # overlay fact was injected at the next boundary -- on the real AutomationBench observation format
    ov = [x for x in lines if x["type"] == "overlay" and x["kind"] == "service_not_connected"]
    assert len(ov) == 1 and ov[0]["subject"] == {"service": "gmail"} and ov[0]["status"] == "observed"
    assert ov[0]["created_at"] == 1 and ov[0]["available_at"] == 2 and ov[0]["used_at"] == [3]
    tr = json.loads(open(rec["trace_path"]).read())
    notes = [n for n in tr["notes"] if n["plugin"] == "controller"]
    assert len(notes) == 1 and notes[0]["text"].startswith("gmail is not connected in this workspace")
    out = [x for x in lines if x["type"] == "outcome"]
    assert [(o["item"], o["outcome"]) for o in out] == [(ov[0]["id"], "ignored")]  # the script calls gmail again
    assert not [j for j in swm.journal() if j["kind"] == "controller_error"]
    assert (tmp_path / "smap" / "map.json").exists()  # the structural map still learns


# ================================================================================================ promotion
def promo_system(seed_root, tmp_path, name, script, **cfg):
    swm = load(seed_root, tmp_path, name, Script(script), **{"control": {"policy_sources": False}, **cfg})
    return swm, WorkspaceDev()


def test_only_observed_generalizable_overlay_facts_are_promoted_at_task_end_through_the_gates(seed_root, tmp_path):
    script = [GET_MAIL, quote(15), quote(15, approver="lead")]
    swm, dev = promo_system(seed_root, tmp_path, "p", script)
    head0 = swm.repo.head
    rec = swm.step(dev, "quote-acme@approver")
    tr = json.loads(open(rec["trace_path"]).read())
    promo = {p["kind"]: p for p in tr["controller"]["promotion"]}
    assert promo["requires_field"]["promotion"].startswith("added:f-online-")
    assert promo["works_with_fields"] == {"overlay": promo["works_with_fields"]["overlay"], "kind":
                                          "works_with_fields", "status": "provisional",
                                          "promotion": "not_promoted:provisional"}
    assert promo["entity_in_hand"]["promotion"] == "not_promoted:task_local"
    eid = promo["requires_field"]["promotion"].split(":", 1)[1]
    e = swm.repo.view.peek(eid)
    assert e.kind == "fact" and e.status == "hypothesis"  # a hypothesis: confirming it is the learner's decision
    assert e.brief == "POST fakecrm/v1/quotes requires the field approver (the error names it)"
    assert f"ws:{rec['episode']}" in e.derived_from and all(swm.resolve(x) for x in e.derived_from)
    assert e.scope.paths == [SCOPE] and "online-overlay" in e.tags
    online = [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    assert online == [eid]  # nothing else: no provisional inference, no workspace state
    log = swm.repo.history(5)
    assert any("online overlay" in h.message for h in log) and swm.repo.head != head0
    ov = {x["kind"]: x for x in log_lines(swm.root) if x["type"] == "overlay"}
    assert ov["requires_field"]["promotion"] == f"added:{eid}" and ov["works_with_fields"]["status"] == "provisional"
    # the same observation in a later task adds evidence instead of a duplicate. Audit round 2 (C9): ONE episode
    # says what one workspace does, so the stored fact is not served yet in the second task ...
    served = lambda tr: any(n["plugin"] == "controller" and "requires the field approver" in n["text"]  # noqa: E731
                            and n["step"] == 1 for n in tr["notes"])
    swm.executor_llm.llm.steps = [GET_MAIL, quote(15), quote(15, approver="lead")]
    rec2 = swm.step(dev, "quote-acme@approver")
    tr2 = json.loads(open(rec2["trace_path"]).read())
    assert {p["kind"]: p for p in tr2["controller"]["promotion"]}["requires_field"]["promotion"] == \
        f"evidence_added:{eid}"
    assert f"ws:{rec2['episode']}" in swm.repo.view.peek(eid).evidence_for
    assert [i for i in swm.repo.view.ids() if i.startswith("f-online-")] == [eid]
    assert not served(tr2)
    # ... and once two distinct episodes observed it, it is served as a gated item: only when the operation
    # fails again with an error that names the field
    swm.executor_llm.llm.steps = [GET_MAIL, quote(15), quote(15, approver="lead")]
    rec3 = swm.step(dev, "quote-acme@approver")
    assert served(json.loads(open(rec3["trace_path"]).read()))


def test_nothing_is_promoted_and_no_statistics_are_learned_on_a_non_learning_step(seed_root, tmp_path):
    swm, dev = promo_system(seed_root, tmp_path, "nl", [GET_MAIL, quote(15), quote(15, approver="lead")])
    rec = swm.step(dev, "quote-acme@approver", learn=False)
    assert rec["feedback"]["score"] == 1.0
    assert not [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    assert not (swm.root / "control" / "utility.json").exists()
    assert [x for x in log_lines(swm.root) if x["type"] == "episode"]  # the log is still written


def test_promotion_refuses_a_brief_with_an_identifier(tmp_path):
    st = seeded(tmp_path)
    bad = ("api_fetch", {"method": "POST", "url": "https://api.fakecrm.test/v1/quotes",
                         "body": json.dumps({"discount": 1})})
    c = Controller(tmp_path, st.repo, SCOPE, episode="ws:idr")
    env = Workspace()
    env.execute = lambda name, args: (False, json.dumps({"error": {"code": 400, "message":
                                                                    "Missing required field: ACC77812X"}}))
    run_task(Script([bad]), env, TASK, [c], online_context=True)
    head = st.repo.head
    out = c.promote(st.repo, t=9, episode_ev="ws:idr")
    assert out[0]["promotion"].startswith("refused:") and st.repo.head == head


# ================================================================================================ interruption
def test_interruption_mid_task_leaves_every_persistent_store_unchanged(seed_root, tmp_path):
    def boom(messages):
        raise KeyboardInterrupt

    swm, dev = promo_system(seed_root, tmp_path, "kill", [GET_MAIL, quote(15), boom], control={
        "policy_sources": False, "learn_utility": True})
    root = swm.root

    def snapshot():
        return {"head": Repository.open(root / "knowledge").head,
                "smap": (root / "smap" / "map.json").read_text(),
                "state": (root / "ckpt" / "state.json").read_text(),
                "control": sorted(p.name for p in (root / "control").glob("*")) if (root / "control").exists() else [],
                "raw": sorted(p.name for p in (root / "experience" / "raw").glob("*"))}

    before = snapshot()
    with pytest.raises(KeyboardInterrupt):
        swm.step(dev, "quote-acme@approver")
    assert snapshot() == before
    assert not [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    # after a restart from the checkpoint the task's re-run learns normally
    swm.close()
    swm = SWMv2.load(root, config=swm.config, executor_llm=Script([GET_MAIL, quote(15), quote(15, approver="lead")]),
                     is_read=WorkspaceDev.is_read)
    rec = swm.step(dev, "quote-acme@approver")
    assert rec["feedback"]["score"] == 1.0 and [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    assert len([x for x in log_lines(root) if x["type"] == "episode"]) == 1


# ================================================================================================ stale snapshot
def test_an_entry_retired_by_a_concurrent_writer_mid_task_is_not_injected_afterwards(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-gated", "rule", "Never create a discount quote for an account without the account tier of the sales "
             "team discount policy", status="confirmed",
             meta={"control": {"applies": [{"pred": "entity_in_hand", "arg": "fakecrm:accounts", "gate": True}]}})

    def retire_then_read(messages):  # another process retires the rule while the task runs
        other = Repository.open(tmp_path / "knowledge")
        with other.transaction("L3 retires r-gated", t=7, author="learner/L3") as tx:
            tx.retire("r-gated", reason="superseded by a newer policy")
        return GET_ACCOUNTS

    def run(script, name):
        c = Controller(tmp_path, Repository.open(tmp_path / "knowledge"), SCOPE, episode=f"ws:{name}",
                       cfg=ControlConfig(policy_sources=False, max_items=5, budget_tokens=800))
        ep, _ = run_task(Script(script), Workspace(), TASK, [c], online_context=True)
        return c, ep

    c0, ep0 = run([GET_MAIL, GET_ACCOUNTS, GET_CHAT], "control")  # no concurrent writer: the rule is shown at 2
    assert "r-gated" in c0.shown and any("without the account tier" in t for t in tools_out(ep0))
    c, ep = run([GET_MAIL, retire_then_read, GET_CHAT], "stale")
    assert "r-gated" not in c.shown and not any("without the account tier" in t for t in tools_out(ep))
    assert c.trace["snapshot_refreshes"][0]["invalidated"] == 1
    c.finish(0.0, False)
    recs = [cd for d in log_lines(tmp_path) if d["type"] == "decision" and d["episode"] == "ws:stale"
            for cd in d["candidates"] if cd["id"] == "r-gated"]
    assert recs[-1]["reason"] == "status:retired" and recs[0]["reason"].startswith("applicability_unknown")


def test_promotion_from_a_stale_snapshot_merges_with_a_concurrent_promotion(tmp_path):
    seeded(tmp_path)

    def one(name):
        c = Controller(tmp_path, Repository.open(tmp_path / "knowledge"), SCOPE, episode=f"ws:{name}")
        run_task(Script([quote(15)]), Workspace(needs_approver=True), TASK, [c], online_context=True)
        return c

    a, b = one("a"), one("b")  # both tasks start from the same snapshot and observe the same fact
    ra = a.promote(t=8, episode_ev="ws:a")
    rb = b.promote(t=8, episode_ev="ws:b")
    pa = next(r["promotion"] for r in ra if r["kind"] == "requires_field")
    pb = next(r["promotion"] for r in rb if r["kind"] == "requires_field")
    assert pa.startswith("added:") and pb == "evidence_added:" + pa.split(":", 1)[1]
    repo = Repository.open(tmp_path / "knowledge")
    e = repo.view.peek(pa.split(":", 1)[1])
    assert "ws:a" in e.derived_from and "ws:b" in e.evidence_for
    assert len([i for i in repo.view.ids() if i.startswith("f-online-")]) == 1


def test_an_item_never_shown_before_is_rejected_once_its_precondition_is_false(tmp_path):
    """The mail plan was not shown at task start (the one slot went to the better-supported chat plan). After the
    workspace said the mailbox is not connected its predicate is FALSE: neither a later boundary nor recall may
    select it."""
    st = Store(tmp_path).add(chat_run(1, "Borealis"), chat_run(2, "Cirrus"), chat_run(8, "Fjord"),
                      mail_run(3, "Dynamo"), mail_run(9, "Garnet"))  # each plan worked at least twice
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    sc = Script([GET_MAIL, ("recall", {"query": "plan to prepare the discount quote following the discount policy"}),
                 GET_ACCOUNTS])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(max_items=1, policy_sources=False), episode="ws:nf")
    ep, _ = run_task(sc, Workspace(mail_connected=False), TASK, [c], online_context=True)
    c.finish(0.0, False)
    ds = [d for d in log_lines(tmp_path) if d["type"] == "decision"]
    assert [s["id"] for s in ds[0]["selected"]] == [chat] and mail not in c.shown
    assert {cd["id"]: cd for cd in ds[0]["candidates"]}[mail]["reason"] == "over_item_cap"
    for d in ds[1:]:
        rec = {cd["id"]: cd for cd in d["candidates"]}[mail]
        assert rec["reason"] == "not_applicable:service_available(mailbox)" and rec["level"] == "filtered"
        assert {"pred": "service_available(mailbox)", "result": "FALSE", "gate": False} in rec["applicability"]
    out = tools_out(ep)[1]
    # audit round 2 (C4): recall no longer repeats what the prompt already holds -- the chat plan is in the brief
    # (before, it was served a second time here); the mail plan stays rejected, so there is nothing to add
    assert "GET mailbox" not in out and "GET chatter/v1/history" not in out
    rc = {cd["id"]: cd for cd in [d for d in ds if d["trigger"] == "recall"][0]["candidates"]}
    assert rc[chat]["reason"] == "already_shown" and rc[mail]["reason"].startswith("not_applicable")
    assert "GET chatter/v1/history" in sc.seen[0]["messages"][0]["content"]
    assert all("GET mailbox" not in t.split(CONTEXT_HEADER, 1)[-1] for t in tools_out(ep) if CONTEXT_HEADER in t)
    # control: in a workspace where the mailbox answers, recall returns the mail plan as well
    other = tmp_path / "connected"
    other.mkdir()
    so = Store(other).add(chat_run(1, "Borealis"), chat_run(2, "Cirrus"), chat_run(8, "Fjord"),
                      mail_run(3, "Dynamo"), mail_run(9, "Garnet"))  # each plan worked at least twice
    c2 = Controller(other, so.repo, SCOPE, cfg=ControlConfig(max_items=2, policy_sources=False), episode="ws:ok")
    ep2, _ = run_task(Script(sc.seen and [GET_MAIL, ("recall", {"query": "plan to prepare the discount quote "
                                                                "following the discount policy"})]),
                      Workspace(), TASK, [c2], online_context=True)
    assert "GET mailbox/v1/messages" in tools_out(ep2)[1] or mail in c2.shown


# ================================================================================================ consolidation marks
RULE = "Never create a discount quote for an account without the approver of the sales team discount policy"


def conditional_run(tmp_path, name, script, env, **entry_kw):
    root = tmp_path / name
    st = seeded(root)
    st.entry("r-cond", "rule", RULE, status="confirmed", **entry_kw)
    c = Controller(root, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False, max_items=5, budget_tokens=800,
                                                           kinds=("constraint",)), episode=f"ws:{name}")
    ep, _ = run_task(Script(script), env, TASK, [c], online_context=True)
    c.finish(0.0, False)
    recs = [{cd["id"]: cd for cd in d["candidates"]}["r-cond"] for d in log_lines(root) if d["type"] == "decision"]
    return c, ep, recs


@pytest.mark.parametrize("mark", ["meta", "where"])
def test_an_entry_marked_conditional_by_consolidation_is_served_only_after_the_task_observed_its_outcome(tmp_path,
                                                                                                         mark):
    """swm2.consolidation marks a claim that holds in some episodes only as conditional on the action's own outcome
    (meta.swm3.conditional, and for single-claim entries a `where` constraint). The controller resolves the mark
    against what THIS task observed."""
    feature = f"outcome:{K_QUOTE}"
    kw = {"meta": {"swm3": {"conditional": [{"key": K_QUOTE, "feature": feature, "value": "err"}]}}} \
        if mark == "meta" else {"scope": __import__("swm2.knowledge", fromlist=["Scope"]).Scope(
            paths=[SCOPE], where={feature: ["err"]})}
    if mark == "where":
        def entry(st):
            with st.repo.transaction("add r-cond", t=1, author="learner/L3") as tx:
                from swm2.knowledge import Entry
                tx.add(Entry(id="r-cond", kind="rule", status="confirmed", brief=RULE, scope=kw["scope"]))
    # (a) this workspace shows the outcome the entry is conditional on: shown right after, not before
    root = tmp_path / "holds"
    st = seeded(root)
    entry(st) if mark == "where" else st.entry("r-cond", "rule", RULE, status="confirmed", **kw)
    cfg = ControlConfig(policy_sources=False, max_items=5, budget_tokens=800, kinds=("constraint",))
    c = Controller(root, st.repo, SCOPE, cfg=cfg, episode="ws:holds")
    ep, _ = run_task(Script([GET_ACCOUNTS, quote(15), GET_CHAT]), Workspace(needs_approver=True), TASK, [c],
                     online_context=True)
    c.finish(0.0, False)
    recs = [{cd["id"]: cd for cd in d["candidates"]}["r-cond"] for d in log_lines(root) if d["type"] == "decision"]
    assert recs[0]["reason"] == recs[1]["reason"] == f"applicability_unknown:outcome({K_QUOTE})"
    assert recs[2]["selected"] and recs[2]["applicability"][-1] == {"pred": f"outcome({K_QUOTE})", "result": "TRUE",
                                                                    "gate": True}
    t = tools_out(ep)
    assert "without the approver" not in t[0] and "without the approver" in t[1]
    # (b) this workspace shows the OTHER outcome: the entry does not apply here and is never shown
    root = tmp_path / "other"
    st = seeded(root)
    entry(st) if mark == "where" else st.entry("r-cond", "rule", RULE, status="confirmed", **kw)
    c = Controller(root, st.repo, SCOPE, cfg=cfg, episode="ws:other")
    ep, _ = run_task(Script([GET_ACCOUNTS, quote(15), GET_CHAT]), Workspace(), TASK, [c], online_context=True)
    c.finish(1.0, True)
    recs = [{cd["id"]: cd for cd in d["candidates"]}["r-cond"] for d in log_lines(root) if d["type"] == "decision"]
    assert recs[0]["reason"].startswith("applicability_unknown") and "r-cond" not in c.shown
    assert all(r["reason"] == f"not_applicable:outcome({K_QUOTE})" for r in recs[2:])
    assert not any("without the approver" in x for x in tools_out(ep))


def test_the_same_entry_without_the_mark_is_served_at_task_start(tmp_path):
    c, ep, recs = conditional_run(tmp_path, "plain", [GET_ACCOUNTS], Workspace())
    assert recs[0]["selected"]


def test_an_entry_quarantined_by_consolidation_is_never_shown(tmp_path):
    root = tmp_path / "q2"
    st = seeded(root)
    st.entry("r-cond", "rule", RULE, status="retired",
             meta={"swm3": {"quarantine": {"reason": "low_confidence", "prior_status": "confirmed"}, "layer": "Q"}})
    c2 = Controller(root, st.repo, SCOPE, cfg=ControlConfig(kinds=("constraint",)), episode="ws:q2")
    run_task(Script([GET_ACCOUNTS]), Workspace(), TASK, [c2], online_context=True)
    c2.finish(0.0, False)
    rec = {cd["id"]: cd for cd in [d for d in log_lines(root) if d["type"] == "decision"][0]["candidates"]}["r-cond"]
    assert rec["reason"] == "status:quarantined" and "r-cond" not in c2.shown


def test_key_templates_and_service_states_of_conditional_marks():
    from swm2.control.candidates import _key_matches, _outcome
    from swm2.control.overlay import Step
    assert _key_matches("get_crm/v1/accounts/{x}", "get_crm/v1/accounts/{id}")
    assert _key_matches("fam:crm", "post_crm/v1/quotes") and not _key_matches("fam:crm", "post_mail/v1/x")
    s = TaskState("x", SCOPE)
    assert _outcome("fam:crm", ["err"], s) == "UNKNOWN"
    s.steps.append(Step(0, "api_fetch", "get_crm/v1/a", "get_crm/v1/a", "crm", False, True, status="err:401 <x>"))
    assert _outcome("fam:crm", ["err"], s) == "TRUE" and _outcome("get_crm/v1/a", ["ok"], s) == "FALSE"
    s.steps.append(Step(1, "api_fetch", "get_crm/v1/b", "get_crm/v1/b", "crm", True, True, status="ok"))
    assert _outcome("fam:crm", ["err"], s) == "FALSE" and _outcome("get_crm/v1/b", ["ok"], s) == "TRUE"
