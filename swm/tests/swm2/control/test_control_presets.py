"""Evaluation presets (exact differences), the conventional-notes baseline, and the diagnostic arms."""
import dataclasses
import json
import shutil

import pytest
from ctl_helpers import (GET_ACCOUNTS, GET_CHAT, GET_MAIL, INSTRUCTION, SCOPE, Script, Store, Workspace,
                         WorkspaceDev, chat_run, log_lines, mail_run, quote, raw, seed_system, step, system_prompt,
                         tool_names)
from swm.agent import Task
from swm2.control import BRIEF_HEAD, ControlConfig, Controller, ScriptedNotesLearner, presets
from swm2.control.notes import NOTES_HEAD, NotesMemory
from swm2.core import SWMConfig, SWMv2
from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import SYSTEM_BASE, run_task

TASK = Task(id="t1", instruction=INSTRUCTION.format(name="Acme"))

# The intended differences, written out independently of the preset code.
R0_VS_DEFAULT = {"use_knowledge_plugin": False, "use_wm_plugin": False, "wm_predict_tool": False, "l2": False,
                 "l3_every": 0, "procedures": False, "experience_pipeline": False}
R2_VS_DEFAULT = {"controller": True, "online_context": True, "smap_learn": True, "wm_predict_tool": False,
                 "note_bits": 1e9, "l1": False, "control.use_utility": False, "control.learn_utility": False}
EXPECTED = {
    "R1": ("R0", {"notes_memory": True}),
    "R3": ("R2", {"wm_predict_tool": True, "note_bits": 2.0, "l1": None, "control.predictions": True}),
    "R4": ("R2", {"control.use_utility": True, "control.learn_utility": True}),
    "R5": ("R2", {"control.map_planning": True, "control.skill_hints": True}),
    "R6": ("R2", {}),
    "no_retrieval": ("R2", {"control.serve": False}),
    "irrelevant_context": ("R2", {"control.decoy": True, "control.lookup_tool": False}),
    "direct_no_lookup": ("R2", {"control.lookup_tool": False}),
    "procedures_only": ("R2", {"control.kinds": ["procedure"], "control.plan_detail": "abstract",
                               "control.plan_reminders": False}),
    "trajectories_only": ("R2", {"control.kinds": ["trajectory"]}),
    "skills_only": ("R0", {}),
}
SKILLS = {"R0": None, "R1": None, "skills_only": "auto"}


def test_every_preset_is_listed():
    assert set(presets.ALL) == {"R0", "R2"} | set(EXPECTED) and list(presets.MAIN) == [f"R{i}" for i in range(7)]


def test_r0_and_r2_differ_from_the_defaults_in_exactly_the_intended_fields():
    assert presets.diff(SWMConfig(), presets.R0().config) == R0_VS_DEFAULT
    assert presets.diff(SWMConfig(), presets.R2().config) == R2_VS_DEFAULT
    assert presets.R0().system == {"skills": None} and presets.R2().system == {"skills": "auto"}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_differs_from_its_base_in_exactly_the_intended_fields(name):
    base, want = EXPECTED[name]
    p, b = presets.get(name), presets.get(base)
    assert p.base == base and presets.diff(b.config, p.config) == want
    assert p.changes == want and p.notes and p.system == {"skills": SKILLS.get(name, "auto")}
    assert p.placeholder == (name == "R6")
    ControlConfig.from_dict(p.config.control)  # every controller option exists


def test_common_arguments_apply_to_every_preset_and_are_not_differences():
    for name in presets.ALL:
        p = presets.get(name, max_turns=20, obs_limit=2000)
        assert p.config.max_turns == 20 and p.config.obs_limit == 2000
        assert presets.diff(presets.get(name).config, p.config) == {"max_turns": 20, "obs_limit": 2000}
    base, want = EXPECTED["R4"]
    assert presets.diff(presets.get(base, max_turns=20).config, presets.get("R4", max_turns=20).config) == want
    with pytest.raises(KeyError):
        presets.get("R9")
    with pytest.raises(ValueError):
        ControlConfig.from_dict({"no_such_option": 1})


def test_default_config_keeps_the_new_flags_off():
    c = SWMConfig()
    assert (c.controller, c.online_context, c.control, c.notes_memory) == (False, False, {}, False)
    old = {k: v for k, v in dataclasses.asdict(c).items() if k not in ("controller", "online_context", "control",
                                                                       "notes_memory", "notes_tokens")}
    assert SWMConfig(**old) == c  # a stored config without the new fields loads to the same behaviour


# ------------------------------------------------------------------------------------------------ live presets
@pytest.fixture(scope="module")
def seed_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("seed") / "system"
    seed_system(root)
    return root


def run_preset(name, root, script, *, learner=None, ref="quote-acme", **kw):
    p = presets.get(name, l3_every=0) if name not in ("R0", "R1", "skills_only") else presets.get(name)
    swm = SWMv2(root, p.config, executor_llm=script, learner_llm=learner, is_read=WorkspaceDev.is_read,
                **{**p.system, **kw})
    dev = WorkspaceDev()
    return swm, dev, swm.step(dev, ref)


def test_r0_is_the_plain_agent(tmp_path):
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15)])
    swm, dev, rec = run_preset("R0", tmp_path / "r0", sc)
    assert system_prompt(sc) == SYSTEM_BASE and tool_names(sc) == ["api_fetch"]
    assert not (tmp_path / "r0" / "control").exists() and not (tmp_path / "r0" / "experience").exists()
    assert rec["feedback"]["score"] == 1.0 and "l2" not in rec


def test_r1_puts_the_notes_file_in_the_next_prompt_truncated_to_its_budget(tmp_path):
    learner = ScriptedNotesLearner()
    sc = Script([GET_MAIL, quote(15), None, GET_MAIL, None, GET_CHAT])
    swm, dev, rec = run_preset("R1", tmp_path / "r1", sc, learner=learner)
    assert system_prompt(sc) == SYSTEM_BASE and tool_names(sc) == ["api_fetch"]  # first task: no notes yet
    notes = (tmp_path / "r1" / "notes.md").read_text()
    assert notes.startswith(f"## {rec['episode']}\n- 2 tool calls, 0 failed; the task passed.")
    assert rec["notes_memory"]["appended"] and learner.calls == 1
    rec2 = swm.step(dev, "quote-borealis")
    second = sc.seen[3]["messages"][0]["content"]
    assert second == f"{SYSTEM_BASE}\n\n{NOTES_HEAD}\n{notes.strip()}"  # the WHOLE file, no retrieval
    assert swm.usage.as_dict()["learner_notes"]["calls"] == 2 and tool_names(sc) == ["api_fetch"]
    assert f"## {rec2['episode']}" in (tmp_path / "r1" / "notes.md").read_text()
    # truncation keeps the newest notes within the budget
    mem = NotesMemory(tmp_path / "r1", budget_tokens=60)
    for i in range(40):
        with open(mem.path, "a") as f:
            f.write(f"## ep{i:04d}\n- note number {i} about the quote workflow\n\n")
    text = mem.plugin().brief(TASK)
    assert approx_tokens(text) <= 60 and "note number 39" in text and "note number 0 " not in text
    assert "[older notes cut]" in text
    swm.step(dev, "quote-cirrus", learn=False)
    assert swm.usage.as_dict()["learner_notes"]["calls"] == 2  # no notes call on a non-learning step


def test_notes_material_holds_only_agent_visible_data():
    m = NotesMemory.material(instruction="do x", transitions=[{"action": "a", "args": {"k": 1}, "ok": False,
                                                              "observation": "bad"}], final="done",
                             feedback_text="The reviewer checked: NOT completed")
    assert "ACTION 1: a {'k': 1} -> ERR bad" in m and m.endswith("VERDICT: The reviewer checked: NOT completed")
    assert "rubric" not in m.lower() and "assertion" not in m.lower()


def test_r2_serves_through_the_controller_only(seed_root, tmp_path):
    root = tmp_path / "r2"
    shutil.copytree(seed_root, root)
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    swm, dev, rec = run_preset("R2", root, sc)
    assert BRIEF_HEAD in system_prompt(sc) and "wm(name, args)" not in system_prompt(sc)
    assert "[environment map" not in system_prompt(sc)
    assert set(tool_names(sc)) <= {"api_fetch", "recall"}
    tr = json.loads(open(rec["trace_path"]).read())
    assert not [n for n in tr["notes"] if n["plugin"] == "wm"]  # the world model learns but shows nothing
    assert tr["wm"]["steps"] and tr["smap"]["merge"]["merged"]
    epi = [x for x in log_lines(root) if x["type"] == "episode"][-1]
    assert epi["utility_update"]["applied"] is False  # no learned utility in R2
    assert not (root / "control" / "utility.json").exists()
    cands = [c for d in log_lines(root) if d["type"] == "decision" for c in d["candidates"] if c["score"] is not None]
    assert cands and all(c["utility_stats"]["basis"].startswith("fixed") for c in cands)


def test_r4_learns_utility_and_r3_adds_the_predictor_tool(seed_root, tmp_path):
    r4 = tmp_path / "r4"
    shutil.copytree(seed_root, r4)
    swm, dev, rec = run_preset("R4", r4, Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")]))
    assert json.loads((r4 / "control" / "utility.json").read_text())["applied"] == [f"ws:{rec['episode']}"]
    r3 = tmp_path / "r3"
    shutil.copytree(seed_root, r3)
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    run_preset("R3", r3, sc)
    assert set(tool_names(sc)) == {"api_fetch", "recall", "wm_predict"}


# ------------------------------------------------------------------------------------------------ diagnostic arms
def store(tmp_path):
    st = Store(tmp_path).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"))
    for n in (11, 12, 13):
        st.add(raw(n, [step(("api_fetch", {"method": "GET", "url": "https://api.hrtool.test/v1/employees"}),
                            obs={"records": [{"id": f"E_{7000 + n}", "name": "Pat"}]}),
                       step(("api_fetch", {"method": "POST", "url": "https://api.hrtool.test/v1/timesheets",
                                           "body": json.dumps({"employee_id": f"E_{7000 + n}", "hours": n})}),
                            obs={"id": f"TS_{8000 + n}", "ok": True})], 1.0, scope="hr/timesheets", env="hr",
                   instruction=f"Log {n} hours on the timesheet of the employee Pat for this week."))
    return st


def diag(tmp_path, name, script=None):
    st = store(tmp_path)
    cfg = ControlConfig.from_dict(presets.get(name).config.control)
    sc = Script(script or [GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=cfg, episode=f"ws:{name}")
    ep, _ = run_task(sc, Workspace(), TASK, [c], online_context=presets.get(name).config.online_context)
    c.finish(1.0, True)
    return c, sc, ep


def test_arm_learned_store_with_retrieval_disabled(tmp_path):
    c, sc, ep = diag(tmp_path, "no_retrieval")
    assert system_prompt(sc) == SYSTEM_BASE and tool_names(sc) == ["api_fetch"]
    assert not any("[context update]" in m["content"] for m in ep.messages)
    d0 = [d for d in log_lines(tmp_path) if d["type"] == "decision"][0]
    assert d0["selected"] == [] and len(d0["withheld"]) >= 1 and d0["tokens_injected"] == 0  # selected, not served
    assert not c.shown


def test_arm_irrelevant_context_is_length_matched_and_from_another_scope(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    cr, sr, _ = diag(a, "direct_no_lookup", [GET_CHAT])
    cd, sd, _ = diag(b, "irrelevant_context", [GET_CHAT])
    real, decoy = system_prompt(sr), system_prompt(sd)
    assert approx_tokens(real) == approx_tokens(decoy) and len(real) == len(decoy) and real != decoy
    assert "hrtool/v1/timesheets" in decoy and "fakecrm" not in decoy and "mailbox" not in decoy
    assert tool_names(sd) == ["api_fetch"] and not cd.shown  # decoys are never credited as shown items
    d0 = [d for d in log_lines(b) if d["type"] == "decision"][0]
    assert d0["replaced_by_decoy"]["selection"] == [s["id"] for s in
                                                    [d for d in log_lines(a) if d["type"] == "decision"][0]["selected"]]
    assert all(i.startswith("x-exp-") for i in d0["replaced_by_decoy"]["decoys"])


def test_arm_direct_injection_without_a_lookup_tool(tmp_path):
    c, sc, _ = diag(tmp_path, "direct_no_lookup")
    assert BRIEF_HEAD in system_prompt(sc) and tool_names(sc) == ["api_fetch"] and c.shown


def test_arm_abstract_procedures_only(tmp_path):
    c, sc, ep = diag(tmp_path, "procedures_only")
    text = system_prompt(sc)
    assert {s.cand.kind for s in c.shown.values()} == {"procedure"}
    assert "3. POST fakecrm/v1/quotes: account_id, discount, policy_message" in text
    assert "<" not in text.split(BRIEF_HEAD)[1] and "Where the governing" not in text
    assert not any("[context update]" in m["content"] for m in ep.messages)  # no reminders in this arm
    reasons = [d for d in log_lines(tmp_path) if d["type"] == "decision"][0]["reasons"]
    assert set(reasons) == {"selected"}  # the pool holds procedures only: no hint is even built


def test_arm_raw_trajectory_excerpts_only(tmp_path):
    c, sc, _ = diag(tmp_path, "trajectories_only")
    text = system_prompt(sc)
    assert {s.cand.kind for s in c.shown.values()} == {"trajectory"}
    assert "Trace of an earlier full-score run of a similar task:" in text and "Plan (" not in text
    assert "https://api.mailbox.test/v1/messages" in text and "-> ok" in text  # concrete calls, as recorded
    assert approx_tokens(text[len(SYSTEM_BASE):]) <= ControlConfig().budget_tokens


def test_arm_skills_only_is_r0_plus_the_skills_component():
    p, r0 = presets.get("skills_only"), presets.get("R0")
    assert p.config == r0.config and p.system == {"skills": "auto"} and r0.system == {"skills": None}


def test_skill_hints_point_at_an_admitted_skill_tool_when_it_fits(tmp_path):
    from swm2.runtime.loop import ToolResult, ToolSpec
    st = Store(tmp_path).add(mail_run(1, "Borealis"))
    skill = ToolSpec(name="skill_prepare_discount_quote", description="Prepare a discount quote for an account "
                     "following the discount policy.", parameters={"type": "object", "properties": {}},
                     handler=lambda ctx, a: ToolResult(True, "ok"))
    kw = dict(env_tools=["api_fetch", "skill_prepare_discount_quote"], skill_tools=[skill])
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(skill_hints=True), episode="ws:sk", **kw)
    run_task(sc := Script([GET_MAIL]), Workspace(), TASK, [c])
    assert "call the tool skill_prepare_discount_quote" in system_prompt(sc)
    c2 = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(skill_hints=False), episode="ws:sk2", **kw)
    run_task(sc2 := Script([GET_MAIL]), Workspace(), TASK, [c2])
    assert "skill_prepare_discount_quote" not in system_prompt(sc2)


def test_map_items_single_operation_by_default_and_routes_with_map_planning(tmp_path):
    from swm2.smap import SMapStore
    st = Store(tmp_path)
    smap = SMapStore(tmp_path / "smap")
    for n in range(3):
        smap.merge_episode(f"m{n}", [
            ("api_fetch", dict(GET_ACCOUNTS[1]), True, json.dumps({"records": [{"id": f"A_{1000 + n}", "name": "Co"}]})),
            ("api_fetch", dict(quote(15, f"A_{1000 + n}")[1]), True, json.dumps({"id": f"Q_{5000 + n}", "success": True}))])
    texts = {}
    for planning in (False, True):
        c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(map_planning=planning), episode=f"ws:m{planning}")
        run_task(sc := Script([GET_CHAT]), Workspace(), Task(id="t", instruction="Create the quotes for the accounts "
                                                             "in fakecrm"), [c])
        texts[planning] = system_prompt(sc)
        assert all(s.cand.kind == "map_route" for s in c.shown.values()) and c.shown
    assert "POST fakecrm/v1/quotes" in texts[False] and ", in order:" not in texts[False]
    assert ", in order:" in texts[True] and "GET fakecrm/v1/accounts -> POST fakecrm/v1/quotes" in texts[True]
    assert "A_100" not in texts[False] + texts[True]


def test_irrelevant_arm_in_a_single_scope_store_uses_items_of_other_tasks(tmp_path):
    st = Store(tmp_path).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"))
    with st.repo.transaction("other tasks", t=5, author="learner/L2") as tx:
        from swm2.knowledge import Entry, Scope
        for i in range(12):
            tx.add(Entry(id=f"f-cal-{i}", kind="fact", status="confirmed", scope=Scope(paths=[SCOPE]),
                         brief=f"Calendar invitations in timezone bucket {i} need a room booking with catering",
                         derived_from=["ws:seed0001"]))
    cfg = ControlConfig.from_dict(presets.get("irrelevant_context").config.control)
    c = Controller(tmp_path, st.repo, SCOPE, cfg=cfg, episode="ws:d")
    run_task(sc := Script([GET_CHAT]), Workspace(), TASK, [c])
    c2 = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(lookup_tool=False), episode="ws:r")
    run_task(sr := Script([GET_CHAT]), Workspace(), TASK, [c2])
    decoy, real = system_prompt(sc), system_prompt(sr)
    assert len(decoy) == len(real) and approx_tokens(decoy) == approx_tokens(real)
    assert "Calendar invitations" in decoy and "mailbox" not in decoy and "Calendar" not in real


def test_map_items_never_show_observed_body_values(tmp_path):
    from swm2.control.candidates import _param, op_label
    assert _param("body.FirstName", "str, in every success; constant 'Sarah' | 'Dana'") == "FirstName"
    assert _param("path.p0", "str, in every success; constant 'scheduled_events'") == "{id}=scheduled_events"
    assert _param("body.AccountId", "str, in 2/2 successes; crm:Account.Id (from get_crm/v1/query)") == \
        "AccountId←crm:Account.Id (via get_crm/v1/query)"
    assert _param("query.q", "str, in 1/2 successes; given by the task") == "q"
    assert op_label("Modify the fields of an existing record. More text.", "x") == \
        "modify the fields of an existing record"
    assert op_label("", "create quotes") == "create quotes"
