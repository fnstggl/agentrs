"""Audit round 2, item 5: utilization controller + online context + presets -- REPRODUCERS.

Every test asserts the SECURE / EXPECTED behaviour and FAILS at commit 764581e92. Scripted executors only."""
import json

import pytest

from audit2_control_helpers import (QUOTE_NO_ACCOUNT, R2ISH, SYSTEM_BASE, TASK, audit2_load, audit2_notes, audit2_preset_run,
                                    audit2_run, audit2_seed_root, audit2_seeded, audit2_tool_outputs)
from ctl_helpers import (CRM, GET_ACCOUNTS, GET_MAIL, K_QUOTE, SCOPE, Script, Workspace, WorkspaceDev, call,
                         log_lines, quote, system_prompt)
from swm2.control import ControlConfig, Controller, UtilityStore
from swm2.core import SWMConfig, SWMv2
from swm2.knowledge import Entry, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec, run_task

FAILING_STEPS = [GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS, quote(15)]


def _messages_differ(seen_a, seen_b):
    return [(i, j) for i, (a, b) in enumerate(zip(seen_a, seen_b))
            for j, (ma, mb) in enumerate(zip(a["messages"], b["messages"])) if ma != mb] + \
        [(i, "tools") for i, (a, b) in enumerate(zip(seen_a, seen_b)) if a["tools"] != b["tools"]]


# ------------------------------------------------------------------------------------------------ C1 (HIGH)
@pytest.mark.parametrize("arm", ["R2", "no_retrieval"])
def test_c1_empty_store_arm_is_message_identical_to_r0_when_a_call_fails(tmp_path, arm):
    """Claim: zero selection leaves the prompt identical to plain (at most one line); R2 "shows the executor
    nothing" of the world model; no_retrieval "injects nothing". On an EMPTY store, the first failing call makes
    the world-model runtime append a "[note from your world model] ... first time seeing ... candidate
    explanations: IF action = ..." block to the tool result in R2 / R4 / R5 / R6 / no_retrieval / every R2-derived
    arm. Root cause: swm2/wm/plugin.py:176 -- `novel` error events bypass `note_bits` (presets set 1e9)."""
    base, _ = audit2_preset_run("R0", tmp_path / "r0", FAILING_STEPS)
    got, _ = audit2_preset_run(arm, tmp_path / arm, FAILING_STEPS)
    assert len(got.seen) == len(base.seen)
    assert _messages_differ(got.seen, base.seen) == []


# ------------------------------------------------------------------------------------------------ C2 (HIGH)
def test_c2_conflicting_items_are_never_both_shown_across_decision_points(tmp_path):
    """Claim: conflicting items are never both shown. Conflict resolution only compares candidates that are live in
    the SAME decision (select.py:222-243); an item already shown is filtered as `already_shown` before that, so a
    conflicting item that becomes eligible at a later boundary (gated trigger) is injected too."""
    st = audit2_seeded(tmp_path)
    claim = lambda v, **x: {"control": {"claim": ["quote.discount.source", v], **x}}  # noqa: E731
    st.entry("r-a", "rule", "Always take the discount for a quote of an account from the sales team discount policy "
             "message", status="confirmed", evidence_for=["ws:seed0001", "ws:seed0002", "ws:seed0003"],
             meta=claim("mail"))
    st.entry("r-b", "rule", "Always take the discount for a quote of an account from the account tier, not from the "
             "sales team discount policy", status="confirmed", evidence_for=["ws:seed0003"],
             meta=claim("tier", applies=[{"pred": "failing", "arg": K_QUOTE, "gate": True}]))
    c, ep, _ = audit2_run(tmp_path, st.repo, Script(FAILING_STEPS),
                          cfg=ControlConfig(max_items=5, budget_tokens=800, policy_sources=False))
    assert "r-a" in c.shown
    assert "r-b" not in c.shown, "both sides of one claim key were put in front of the executor in one task"


# ------------------------------------------------------------------------------------------------ C3 (MED)
def test_c3_recall_does_not_unlock_a_conditional_item_whose_gate_is_unknown(tmp_path):
    """Claim: UNKNOWN never unlocks a gating item; a consolidation-conditional entry is "shown only after the
    task-local evidence says it holds here". `Controller._decide(... gate_free=trigger == "recall")`
    (controller.py:331, select.py:183) drops the gate for the recall tool."""
    st = audit2_seeded(tmp_path)
    st.entry("r-cond", "rule", "Never create a discount quote for an account without the approver field of the sales "
             "team", status="confirmed", meta={"swm3": {"conditional": [{"key": K_QUOTE, "value": "err"}]}})
    sc = Script([("recall", {"query": "discount quote approver field"}), GET_MAIL])
    c, ep, _ = audit2_run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False))
    rec = [d for d in log_lines(tmp_path) if d["type"] == "decision" and d["trigger"] == "recall"][0]
    cand = {x["id"]: x for x in rec["candidates"]}["r-cond"]
    assert cand["applicability"] == [{"gate": True, "pred": f"outcome({K_QUOTE})", "result": "UNKNOWN"}]
    assert "r-cond" not in c.shown and "without the approver" not in audit2_tool_outputs(ep)[0]


# ------------------------------------------------------------------------------------------------ C4 (MED)
def test_c4_recall_output_counts_against_the_task_budget_and_does_not_repeat_shown_items(tmp_path):
    """Claim: token budgets hold (task_budget_tokens over the whole task). Recall answers are not added to
    `tokens_injected` (controller.py:377) and recall excludes only withdrawn items (controller.py:327), so every
    call re-serves the items already in the prompt; N calls put N x recall_tokens of stored knowledge in context."""
    st = audit2_seeded(tmp_path)
    cfg = ControlConfig(policy_sources=False, task_budget_tokens=300)
    sc = Script([("recall", {"query": "discount quote for the account sales team policy"})] * 6 + [GET_MAIL])
    c, ep, _ = audit2_run(tmp_path, st.repo, sc, cfg=cfg, max_turns=10)
    brief = system_prompt(sc)[len(SYSTEM_BASE):]
    recalls = audit2_tool_outputs(ep)[:6]
    total = approx_tokens(brief) + sum(approx_tokens(t) for t in recalls if "Nothing stored" not in t)
    assert total <= cfg.task_budget_tokens, f"{total} tokens of stored knowledge in context, cap {cfg.task_budget_tokens}"


def test_c4b_recall_does_not_repeat_what_the_prompt_already_holds(tmp_path):
    st = audit2_seeded(tmp_path)
    sc = Script([("recall", {"query": "discount quote for the account sales team policy"}), GET_MAIL])
    c, ep, _ = audit2_run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False))
    in_brief = {i for i, sh in c.shown.items() if sh.channel == "brief"}
    rec = [d for d in log_lines(tmp_path) if d["type"] == "decision" and d["trigger"] == "recall"][0]
    assert in_brief and not ({s["id"] for s in rec["selected"]} & in_brief)


# ------------------------------------------------------------------------------------------------ C5 (MED)
def test_c5_an_item_quarantined_mid_task_is_not_injected_afterwards(tmp_path):
    """Claim: quarantined items are never shown. `_refresh` (controller.py:181-196) re-reads control/quarantined.json
    only when the knowledge repository head moved; a reviewer/gate that quarantines an item while a task runs is
    ignored for the rest of the task (the pool's `never` marks are computed once in `_build_pool`)."""
    st = audit2_seeded(tmp_path)
    st.entry("r-q", "rule", "Never create a discount quote for an account without the approver field of the sales "
             "team", status="confirmed",
             meta={"control": {"applies": [{"pred": "failing", "arg": K_QUOTE, "gate": True}]}})

    def quarantine_then_fail(messages):
        (tmp_path / "control").mkdir(exist_ok=True)
        (tmp_path / "control" / "quarantined.json").write_text(json.dumps({"items": ["r-q"]}))
        return QUOTE_NO_ACCOUNT

    c, ep, _ = audit2_run(tmp_path, st.repo, Script([GET_MAIL, quarantine_then_fail, GET_ACCOUNTS]),
                          cfg=ControlConfig(policy_sources=False))
    assert "r-q" not in c.shown and not any("without the approver" in n for n in audit2_notes(ep))


# ------------------------------------------------------------------------------------------------ C6 (HIGH)
class _Down:
    def chat(self, messages, **kw):
        raise RuntimeError("503 upstream unavailable")


def test_c6_tasks_interrupted_by_an_executor_api_error_do_not_poison_utility(tmp_path):
    """Claim: utility statistics cannot be poisoned by an interrupted task. An executor API failure ends the loop
    with stopped="error" and ZERO actions; SWMv2.run_task still grades (score 0) and calls Controller.finish, and
    `_outcome` (controller.py:520-553) classifies every `never` / `avoid_*` item as FOLLOWED when no action was
    taken. Five outages flag a sound rule for quarantine review and sink its score."""
    seed = audit2_seed_root(tmp_path)
    swm = audit2_load(seed, tmp_path, "sys", _Down(),
                      control={"policy_sources": False, "learn_utility": True, "use_utility": True})
    with swm.repo.transaction("add", t=1, author="learner/L2") as tx:
        tx.add(Entry(id="r-never", kind="rule", status="confirmed", scope=Scope(paths=[SCOPE]),
                     brief="Never create a discount quote for an account before reading the sales team discount policy",
                     derived_from=["ws:ep0001"],
                     meta={"control": {"expect": {"type": "never", "keys": ["delete_fakecrm/v1/quotes"]}}}))
    dev = WorkspaceDev()
    for _ in range(5):
        rec = swm.step(dev, "quote-acme")
        assert rec["summary"]["stopped"] == "error" and rec["summary"]["actions"] == 0
    u = UtilityStore(swm.root)
    st = u.items().get("r-never")
    assert st is None or st.followed == 0, f"{st.followed} zero-action outages counted as followed-and-failed"
    assert "r-never" not in u.flags()


# ------------------------------------------------------------------------------------------------ C7 (MED)
def test_c7_a_task_killed_after_finish_but_before_its_checkpoint_leaves_no_statistics(tmp_path):
    """Claim: nothing of an interrupted task reaches the utility statistics. Controller.finish runs in
    SWMv2.run_task BEFORE experience extraction, L2, L3 and the checkpoint (system.py:665-670 vs 728-730). A kill in
    between (L2 is the long LLM phase) leaves the dead run's outcomes in utility.json; the restarted task re-uses the
    episode id, so its own outcomes are dropped as "episode already applied" and the log holds two records."""
    seed = audit2_seed_root(tmp_path)
    cfg = {"control": {"policy_sources": False, "learn_utility": True, "use_utility": True}}
    swm = audit2_load(seed, tmp_path, "sys", Script([GET_MAIL, GET_ACCOUNTS, quote(3)]), **cfg)  # wrong discount: 0.0
    root, dev = swm.root, WorkspaceDev()
    orig = swm._xp

    def killed(name, fn):
        if name == "extract":
            raise KeyboardInterrupt  # right after the controller's bookkeeping, before the checkpoint
        return orig(name, fn)

    swm._xp = killed
    with pytest.raises(KeyboardInterrupt):
        swm.step(dev, "quote-acme")
    swm.close()
    swm = SWMv2.load(root, config=SWMConfig(**{**R2ISH, **cfg}), is_read=WorkspaceDev.is_read,
                     executor_llm=Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")]))
    rec = swm.step(dev, "quote-acme")
    assert rec["feedback"]["score"] == 1.0
    eps = [x for x in log_lines(root) if x["type"] == "episode" and x["episode"] == f"ws:{rec['episode']}"]
    assert len(eps) == 1, "two utilization records for one episode id"
    followed = [s for s in UtilityStore(root).items().values() if s.followed]
    assert followed and all(s.followed_sum == s.followed for s in followed), \
        "utility.json holds the killed run's score 0.0, the checkpointed re-run (score 1.0) was skipped"


# ------------------------------------------------------------------------------------------------ C8 (LOW)
def test_c8_the_task_budget_is_a_hard_cap_on_injected_tokens(tmp_path):
    """Claim: token budgets hold. `decide` budgets the SUM of per-item floor(len/4) estimates; the injected text is
    the items joined by newlines, whose estimate is larger. Measured on the real stores by replay: tokens_injected
    1201 > 1200 in 1/40 and 2/52 tasks (up to 1206 counting the note headers)."""
    st = audit2_seeded(tmp_path / "store")
    gate = {"control": {"applies": [{"pred": "failing", "arg": K_QUOTE, "gate": True}]}}
    for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo"]):
        st.entry(f"r-{i}", "rule", f"Never post the quote {w} " + "x" * (3 + i), status="confirmed", meta=gate)
    over = []
    for cap in (23, 30, 38):
        root = tmp_path / f"t{cap}"
        root.mkdir()
        cfg = ControlConfig(policy_sources=False, max_items=5, max_per_kind=5, task_budget_tokens=cap,
                            budget_tokens=cap, lookup_tool=False, kinds=("constraint",))
        c, ep, _ = audit2_run(root, st.repo, Script([QUOTE_NO_ACCOUNT, GET_MAIL]), cfg=cfg)
        if c.tokens_injected > cap:
            over.append((cap, c.tokens_injected))
    assert over == []


# ------------------------------------------------------------------------------------------------ C9 (MED)
def test_c9_a_workspace_specific_overlay_fact_is_not_served_as_a_general_fact_elsewhere(tmp_path):
    """Claim: workspace-state entries are never promoted / promoted facts are generalizable. "requires the field
    approver" is true only in workspaces that enforce approvals, yet it is promoted scope-wide after ONE episode
    with the gate `failing(op)` and no error condition (controller.py:671), so in a workspace WITHOUT that
    requirement any failure of the operation (here: account_id missing) is answered with the unconditional
    statement "POST fakecrm/v1/quotes requires the field approver"."""
    seed = audit2_seed_root(tmp_path)
    sc = Script([GET_MAIL, quote(15), quote(15, approver="lead"), None,
                 GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS, quote(15), None])
    swm = audit2_load(seed, tmp_path, "sys", sc, control={"policy_sources": False, "kinds": ["fact"]})
    dev = WorkspaceDev()
    assert swm.step(dev, "quote-acme@approver")["feedback"]["score"] == 1.0  # this workspace enforces approvals
    assert [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    rec = swm.step(dev, "quote-eon")                                          # this one does not
    tr = json.loads(open(rec["trace_path"]).read())
    notes = [n["text"] for n in tr["notes"] if n["plugin"] == "controller"]
    assert not any("requires the field approver" in n for n in notes), notes


# ------------------------------------------------------------------------------------------------ C10 (MED)
def test_c10_instance_data_of_one_source_episode_is_not_rendered_to_another_task(tmp_path):
    """Claim: items are rendered without instance data ("no record value or identifier"). `scrub`
    (candidates.py:208) removes identifier-SHAPED tokens only; a learner entry that names a record of one source
    episode is compiled verbatim. Real stores (replay of 40 / 52 tasks): 0 experience-sourced renderings with
    single-episode tokens, but learner entries such as f-hendricks-ep0009-policy-stack-emailed-vp,
    r-dedup-hendricks-has-two-similarly-named, r-displacement-campaign-tasks-newest-guidance (system_R1) and
    f-zoom-meeting-list-get-get-zoom-v2-users-me (system) are served with them."""
    st = audit2_seeded(tmp_path)  # seed episode 1 is about the account "Borealis"; the running task is about "Acme"
    st.entry("r-inst", "rule", "Borealis has two similarly named accounts: create the discount quote for the gold "
             "tier account only", status="hypothesis", derived_from=["ws:seed0001"])
    c, ep, _ = audit2_run(tmp_path, st.repo, sc := Script([GET_MAIL]), cfg=ControlConfig(policy_sources=False))
    assert "Borealis" not in system_prompt(sc)


# ------------------------------------------------------------------------------------------------ C11 (LOW)
def test_c11_a_plan_that_was_completed_after_a_withdrawal_is_not_booked_as_ignored_success(tmp_path):
    """Follow/ignored: the executor executes EVERY step of the shown plan in order and the task scores 1.0, but one
    off-plan failing write in between withdraws the plan and later matches are discarded (controller.py:490-491):
    the outcome is `ignored` with score 1.0, which raises the item's ignored-mean -- the reference its followed
    outcomes are flagged against (utility.py:167)."""
    st = audit2_seeded(tmp_path)
    bad = call("POST", f"{CRM}/discounts")
    sc = Script([GET_MAIL, bad, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    c, ep, env = audit2_run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=1))
    assert env.score() == 1.0
    out = [o for o in log_lines(tmp_path) if o["type"] == "outcome" and o["kind"] == "procedure"][0]
    assert out["outcome"] != "ignored", out["detail"]


# ------------------------------------------------------------------------------------------------ C12 (LOW)
class _OtherSkill(BasePlugin):
    name = "skills"

    def tools(self, task):
        return [ToolSpec(name="skill_send_long", description="another skill", plugin="skills", handler=self._run,
                         parameters={"type": "object", "properties": {}})]

    def _run(self, ctx, args):
        ctx.execute("api_fetch", {"method": "GET", "url": f"{CRM}/accounts"}, source="skill:send_long")
        return ToolResult(True, "ok")


class _Hinted:
    name = "skill_send"
    description = "create the discount quote for an account following the sales team discount policy"


def test_c12_a_skill_hint_is_followed_only_when_that_skill_ran(tmp_path):
    """Follow/ignored: `startswith("skill:" + name.removeprefix("skill_"))` (controller.py:566-567) credits the
    hint for skill_send when the DIFFERENT skill skill_send_long acted."""
    st = audit2_seeded(tmp_path)
    c = Controller(tmp_path, st.repo, SCOPE, episode="ws:sk", skill_tools=[_Hinted()],
                   cfg=ControlConfig(policy_sources=False, skill_hints=True, max_items=5, budget_tokens=800),
                   env_tools=["api_fetch", "skill_send", "skill_send_long"])
    run_task(Script([("skill_send_long", {}), GET_MAIL]), Workspace(), TASK, [_OtherSkill(), c], online_context=True,
             max_turns=4)
    out = [o for o in c.outcomes() if o["kind"] == "skill"]
    assert out and out[0]["outcome"] != "followed"


# ------------------------------------------------------------------------------------------------ C13 (MED)
def test_c13_a_probe_of_a_source_task_is_reported_or_excludable(tmp_path):
    """Train/test leakage: an experience's SEARCH text is extended with the instructions of its source episodes
    (candidates.py:483-503); only the RUNNING episode id is excluded (controller.py:158-161), and a re-run of a
    source task gets a new episode id. So a probe of a task that produced an experience retrieves that experience
    through its own earlier wording, and nothing in the decision record says so (no source episode / ref, no
    option to exclude by task). Real stores, replay as a fresh probe: 16/40 (system) and 13/52 (system_R1) tasks
    are shown an experience extracted from the same task."""
    from ctl_helpers import INSTRUCTION, mail_run
    st = audit2_seeded(tmp_path, mail_run(4, "Acme"))  # seed episode 4 IS the probe task (same instruction)
    c, ep, _ = audit2_run(tmp_path, st.repo, Script([GET_MAIL]), cfg=ControlConfig(policy_sources=False),
                          context={"episode": "ws:probe-new"})
    assert TASK.instruction == INSTRUCTION.format(name="Acme") and c.trace["instruction_matched"] >= 1
    d0 = [d for d in log_lines(tmp_path) if d["type"] == "decision"][0]
    plans = [x for x in d0["candidates"] if x["kind"] == "procedure" and x["selected"]]
    assert plans
    assert all(any(k in x for k in ("sources", "source_episodes", "source_refs", "same_task_source")) for x in plans), \
        "the log cannot tell that the selected plan was matched through (and extracted from) this very task"
