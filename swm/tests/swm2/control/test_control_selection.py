"""Selection, applicability, compilation, budgets, conflicts, utility statistics and the utilization log of the
controller (scripted executors on a toy workspace; no LLM)."""
import json

import pytest
from ctl_helpers import (GET_ACCOUNTS, GET_CHAT, GET_MAIL, INSTRUCTION, K_QUOTE, SCOPE, Script, Store, Workspace,
                         chat_run, fix_run, log_lines, mail_run, quote, raw, step, system_prompt, tool_names)
from swm.agent import Task
from swm2.control import BRIEF_HEAD, ControlConfig, Controller, UtilityStore
from swm2.control.candidates import (FALSE, TRUE, UNKNOWN, Pred, clean, compile_pitfall, compile_plan, compile_rule,
                                     evaluate)
from swm2.control.overlay import TaskState
from swm2.control.sources import consulted_sources, source_hint, source_kind
from swm2.knowledge import ContradictionInfo, Entry, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import SYSTEM_BASE, run_task

TASK = Task(id="t1", instruction=INSTRUCTION.format(name="Acme"))


def seeded(tmp_path, *extra):
    # NOTE: a write that worked ONCE is ``conditional_unknown`` (extraction version 3) and is shown "check first",
    # never as a plan (test_control_decision.py); tests that need the chat PLAN add a second chat run
    return Store(tmp_path).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"), *extra)


def run(root, repo, script, *, cfg=None, env=None, online=True, max_turns=8, episode="ws:t1", finish=True, **kw):
    env = env or Workspace()
    c = Controller(root, repo, SCOPE, cfg=cfg or ControlConfig(), episode=episode, **kw)
    ep, ctx = run_task(script, env, TASK, [c], online_context=online, max_turns=max_turns)
    if finish:
        c.finish(env.score(), env.score() >= 1.0)
    return c, ep, env


def plain(script, env=None, max_turns=8):
    return run_task(script, env or Workspace(), TASK, [], max_turns=max_turns)


def decisions(root):
    return [x for x in log_lines(root) if x["type"] == "decision"]


def by_id(dec):
    return {c["id"]: c for c in dec["candidates"]}


# ------------------------------------------------------------------------------------------------ 1. relevant item
def test_relevant_applicable_item_is_selected_and_compiled_as_a_plan(tmp_path):
    st = seeded(tmp_path)
    sc = Script([GET_MAIL])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False))
    text = system_prompt(sc)
    mail = st.plans()["mail"]
    assert mail in c.shown and BRIEF_HEAD in text
    # compiled per kind: a numbered plan with slots and value flow, not the stored prose
    assert "1. GET mailbox/v1/messages" in text and "3. POST fakecrm/v1/quotes" in text
    assert "account_id=<id_1←step2.records[].id>" in text
    assert "Goal:" not in text and "unconfirmed" not in text.lower()
    assert "Acme" not in text.split(BRIEF_HEAD)[1] and "A_100" not in text  # no instance data from earlier runs
    d0 = decisions(tmp_path)[0]
    sel = {s["id"]: s for s in d0["selected"]}
    assert mail in sel and "relevance" in sel[mail]["why"]
    rec = by_id(d0)[mail]
    assert rec["selected"] and rec["kind"] == "procedure" and rec["score"] >= ControlConfig().min_score
    assert set(rec["components"]) == {"relevance", "evidence", "utility", "token_cost", "overhead", "risk"}


# ------------------------------------------------------------------------------------------------ 2. irrelevant
def add_noise(st, n_irrelevant=500, n_obsolete=60):
    with st.repo.transaction("noise", t=5, author="learner/L2") as tx:
        for i in range(n_irrelevant):
            tx.add(Entry(id=f"f-noise-{i:04d}", kind="fact" if i % 3 else "rule", status="confirmed" if i % 2 else
                         "hypothesis", scope=Scope(paths=[SCOPE]), derived_from=["ws:seed0001"],
                         brief=f"Calendar invitations in timezone bucket {i % 17} need a room booking with catering "
                               f"option {i % 11} and a projector reservation"))
        for i in range(n_obsolete):
            kw = [dict(status="retired"), dict(status="contradicted"), dict(valid_to_t=2)][i % 3]
            tx.add(Entry(id=f"f-old-{i:04d}", kind="fact", scope=Scope(paths=[SCOPE]),
                         brief=f"Discount quote for the account must follow the sales team discount policy v{i}",
                         **{"status": "confirmed", **kw}))


def test_500_irrelevant_and_obsolete_entries_change_neither_selection_nor_overhead(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    sa, sb = seeded(a), seeded(b)
    add_noise(sb)
    ca, _, _ = run(a, sa.repo, s1 := Script([GET_MAIL]), now_t=10)
    cb, _, _ = run(b, sb.repo, s2 := Script([GET_MAIL]), now_t=10)
    assert len(cb.pool) >= len(ca.pool) + 560
    assert sorted(ca.shown) == sorted(cb.shown) and ca.shown
    assert system_prompt(s1) == system_prompt(s2)  # byte-identical prompt: zero token overhead from the noise
    assert tool_names(s1) == tool_names(s2)
    d0 = decisions(b)[0]
    assert d0["reasons"].get("status", 0) == 60 and d0["reasons"].get("irrelevant", 0) + d0["reasons"].get(
        "below_relevance_floor", 0) + d0["reasons"].get("below_score_floor", 0) >= 500
    assert d0["candidates_not_listed"] > 0  # the log stays bounded


def test_irrelevant_only_store_selects_nothing(tmp_path):
    st = Store(tmp_path)
    add_noise(st, 40, 0)
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]))
    assert not c.shown and system_prompt(sc) == SYSTEM_BASE


# ------------------------------------------------------------------------------------------------ 3. never shown
@pytest.mark.parametrize("how", ["contradicted", "retired", "expired", "quarantined", "tag"])
def test_expired_contradicted_quarantined_items_are_never_shown(tmp_path, how):
    st = seeded(tmp_path)
    brief = "Never create a discount quote for an account before reading the sales team discount policy"
    kw = {"contradicted": dict(status="contradicted"), "retired": dict(status="retired"),
          "expired": dict(valid_to_t=3), "quarantined": {},
          "tag": dict(tags=["quarantined"])}[how]
    st.entry("r-policy", "rule", brief, **{"status": "confirmed", **kw})
    if how == "quarantined":
        (tmp_path / "control").mkdir()
        (tmp_path / "control" / "quarantined.json").write_text(json.dumps({"items": ["r-policy"]}))
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]), now_t=10)
    assert "r-policy" not in c.shown and "Never create a discount quote" not in system_prompt(sc)
    rec = by_id(decisions(tmp_path)[0])["r-policy"]
    assert rec["reason"] == "status:" + {"tag": "quarantined"}.get(how, how) and not rec["selected"]


def test_the_same_rule_is_shown_when_it_is_valid(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-policy", "rule", "Never create a discount quote for an account before reading the sales team "
             "discount policy (unconfirmed)", status="confirmed")
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]), now_t=10)
    text = system_prompt(sc)
    assert "r-policy" in c.shown
    assert "Never create a discount quote for an account before reading the sales team discount policy" in text
    assert "(unconfirmed)" not in text  # hedging boilerplate is removed, not shown


def test_low_confidence_items_are_not_shown_instead_of_hedged(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-weak", "rule", "Never create a discount quote for an account before reading the sales team discount "
             "policy", evidence_against=["ws:seed0001", "ws:seed0002", "ws:seed0003"])
    c, _, _ = run(tmp_path, st.repo, Script([GET_MAIL]))
    assert "r-weak" not in c.shown and by_id(decisions(tmp_path)[0])["r-weak"]["reason"] == "low_confidence"


# ------------------------------------------------------------------------------------------------ 4. conflicts
def conflict_store(tmp_path, link):
    st = seeded(tmp_path)
    ctl = (lambda v: {"control": {"claim": ["quote.discount.source", v]}}) if link == "claim" else (lambda v: {})
    st.entry("r-a", "rule", "Always take the discount for a quote of an account from the sales team discount policy "
             "message", status="confirmed", evidence_for=["ws:seed0001", "ws:seed0002", "ws:seed0003"], meta=ctl("mail"))
    st.entry("r-b", "rule", "Always take the discount for a quote of an account from the account tier, not from the "
             "sales team discount policy", status="hypothesis", evidence_for=["ws:seed0003"], meta=ctl("tier"))
    if link == "record":
        with st.repo.transaction("contradiction", t=4, author="learner/L3") as tx:
            tx.add(Entry(id="c-1", kind="contradiction", brief="r-a and r-b disagree on the discount source",
                         scope=Scope(paths=[SCOPE]), contradiction=ContradictionInfo(entries=["r-a", "r-b"])))
    return st


@pytest.mark.parametrize("link", ["claim", "record"])
def test_two_contradictory_items_are_never_both_shown(tmp_path, link):
    st = conflict_store(tmp_path, link)
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]), cfg=ControlConfig(max_items=5, budget_tokens=800))
    assert "r-a" in c.shown and "r-b" not in c.shown  # the better-supported side
    assert "account tier" not in system_prompt(sc)
    assert by_id(decisions(tmp_path)[0])["r-b"]["reason"] == "conflict_with:r-a"


def test_without_a_conflict_both_rules_are_shown(tmp_path):
    st = conflict_store(tmp_path, "none")
    c, _, _ = run(tmp_path, st.repo, Script([GET_MAIL]), cfg=ControlConfig(max_items=5, budget_tokens=800))
    assert {"r-a", "r-b"} <= set(c.shown)


# ------------------------------------------------------------------------------------------------ 5. UNKNOWN
def test_predicates_are_three_valued():
    s = TaskState("x", SCOPE)
    assert evaluate(Pred("service_available", "mailbox"), s)[0] == UNKNOWN
    assert evaluate(Pred("entity_in_hand", "fakecrm:accounts"), s)[0] == UNKNOWN
    assert evaluate(Pred("failing", K_QUOTE), s)[0] == UNKNOWN
    assert evaluate(Pred("not_done", K_QUOTE), s)[0] == TRUE
    assert evaluate(Pred("no_write_yet"), s)[0] == TRUE
    assert evaluate(Pred("last_error", "required"), s)[0] == UNKNOWN
    assert evaluate(Pred("no_such_predicate", 1), s)[0] == UNKNOWN
    assert FALSE not in {evaluate(Pred(n, "q"), s)[0] for n in ("service_available", "entity_in_hand", "failing")}


def gated_rule(st):
    st.entry("r-gated", "rule", "Never create a discount quote for an account without the account tier of the sales "
             "team discount policy", status="confirmed",
             meta={"control": {"modal": "never", "applies": [{"pred": "entity_in_hand", "arg": "fakecrm:accounts",
                                                              "gate": True}]}})


def test_unknown_applicability_is_not_treated_as_true_for_a_gating_predicate(tmp_path):
    st = seeded(tmp_path)
    gated_rule(st)
    sc = Script([GET_MAIL, GET_ACCOUNTS, GET_MAIL])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=5, budget_tokens=800))
    ds = decisions(tmp_path)
    assert by_id(ds[0])["r-gated"]["reason"] == "applicability_unknown:entity_in_hand(fakecrm:accounts)"
    assert "without the account tier" not in system_prompt(sc)
    # the accounts are read at action 1 -> the predicate is TRUE at the next boundary -> the rule is shown then
    shown_at = [d["decision"] for d in ds if any(s["id"] == "r-gated" for s in d["selected"])]
    assert shown_at == [2] and ds[2]["action_index"] == 2
    tool = [m["content"] for m in ep.messages if m["role"] == "tool"]
    assert "without the account tier" not in tool[0]
    assert "[context update]" in tool[1] and "Never create a discount quote for an account without" in tool[1]
    app = by_id(ds[2])["r-gated"]["applicability"]
    assert app == [{"pred": "entity_in_hand(fakecrm:accounts)", "result": "TRUE", "gate": True}]


def test_the_same_predicate_as_a_soft_one_adds_risk_but_does_not_hide(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-soft", "rule", "Never create a discount quote for an account without the account tier of the sales "
             "team discount policy", status="confirmed",
             meta={"control": {"applies": [{"pred": "entity_in_hand", "arg": "fakecrm:accounts", "gate": False}]}})
    c, _, _ = run(tmp_path, st.repo, Script([GET_MAIL]), cfg=ControlConfig(policy_sources=False, max_items=5,
                                                                          budget_tokens=800))
    rec = by_id(decisions(tmp_path)[0])["r-soft"]
    assert rec["selected"] and rec["components"]["risk"] > 0 and rec["applicability"][0]["result"] == "UNKNOWN"


# ------------------------------------------------------------------------------------------------ 6. zero selection
def test_zero_selection_leaves_the_prompt_identical_to_the_plain_agent_and_offers_no_tool(tmp_path):
    st = Store(tmp_path)  # an empty, fresh system
    c, ep, _ = run(tmp_path, st.repo, s1 := Script([GET_MAIL, GET_CHAT]))
    ep0, _ = plain(s0 := Script([GET_MAIL, GET_CHAT]))
    assert s1.seen[0]["messages"] == s0.seen[0]["messages"]      # system + user, byte for byte
    assert s1.seen[0]["tools"] == s0.seen[0]["tools"] and tool_names(s1) == ["api_fetch"]  # no memory tool
    assert [m["content"] for m in ep.messages] == [m["content"] for m in ep0.messages]    # every later turn too
    overhead = sum(approx_tokens(m["content"]) for m in ep.messages) - \
        sum(approx_tokens(m["content"]) for m in ep0.messages)
    assert overhead == 0 and c.tokens_injected == 0
    assert len(system_prompt(s1).splitlines()) - len(SYSTEM_BASE.splitlines()) <= 1
    assert decisions(tmp_path)[0]["selected"] == [] and decisions(tmp_path)[0]["tokens_injected"] == 0


def test_the_static_package_it_replaces_is_not_empty_on_an_empty_store(tmp_path):
    """What the old path costs on the same empty store (the scaffold the controller removes)."""
    from swm2.core.plugins import KnowledgePlugin
    st = Store(tmp_path)
    kp = KnowledgePlugin(st.repo, SCOPE)
    assert approx_tokens(kp.brief(TASK)) > 200 and [t.name for t in kp.tools(TASK)] == ["wm"]


def test_one_lookup_tool_only_when_the_store_holds_something_servable(tmp_path):
    st = seeded(tmp_path)
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]))
    assert tool_names(sc) == ["api_fetch", "recall"]
    c2, _, _ = run(tmp_path, st.repo, sc2 := Script([GET_MAIL]), cfg=ControlConfig(lookup_tool=False),
                   episode="ws:t2")
    assert tool_names(sc2) == ["api_fetch"] and c2.shown
    # a store whose only entries may never be shown offers no tool either
    other = tmp_path / "other"
    other.mkdir()
    so = Store(other)
    so.entry("r-dead", "rule", "Never create a discount quote before reading the policy", status="retired")
    run(other, so.repo, sc3 := Script([GET_MAIL]))
    assert tool_names(sc3) == ["api_fetch"]


def test_recall_answers_on_demand_within_its_budget_and_is_logged(tmp_path):
    # Audit round 2 (C3 / C4): recall is an ordinary decision point. It answers with what fits the QUESTION (here
    # a rule the brief had no slot for), but a pitfall whose operation has not failed in this task stays behind
    # its gate (UNKNOWN is not TRUE, also on request) and nothing the prompt already holds is repeated. Before,
    # this test expected the gated pitfall itself at turn 0.
    st = seeded(tmp_path, fix_run(4, "Eon"))
    st.entry("r-approver", "rule", "Always name the approver of the sales team when a quote is missing a required "
             "field", status="confirmed")
    sc = Script([("recall", {"query": "quote fails missing required field approver"}), GET_MAIL])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=1))
    out = [m["content"] for m in ep.messages if m["role"] == "tool"][0]
    assert out.startswith("[1] Always name the approver") and "If POST fakecrm/v1/quotes fails with" not in out
    assert approx_tokens(out) <= ControlConfig().recall_tokens
    rec = [d for d in decisions(tmp_path) if d["trigger"] == "recall"]
    assert len(rec) == 1 and rec[0]["query"].startswith("quote fails") and rec[0]["selected"]
    assert [s["id"] for s in rec[0]["selected"]] == ["r-approver"] and c.shown["r-approver"].channel == "recall"
    pit = [x for x in rec[0]["candidates"] if x["kind"] == "pitfall"]
    assert pit and all(x["reason"].startswith("applicability_unknown:failing") for x in pit)
    assert not {s["id"] for s in rec[0]["selected"]} & {i for i, sh in c.shown.items() if sh.channel == "brief"}
    assert ep.tool_calls[0]["plugin"] == "controller"


# ------------------------------------------------------------------------------------------------ 8. budget
def test_token_and_item_budgets_are_respected(tmp_path):
    st = seeded(tmp_path)
    for i in range(8):
        st.entry(f"r-{i}", "rule", f"Never create a discount quote for an account before step {i} of the sales team "
                 f"discount policy checklist is done", status="confirmed")
    for cfg in (ControlConfig(), ControlConfig(max_items=2), ControlConfig(budget_tokens=60, max_items=5),
                ControlConfig(budget_tokens=20)):
        root = tmp_path / f"r{cfg.max_items}-{cfg.budget_tokens}"
        root.mkdir()
        c, ep, _ = run(root, st.repo, sc := Script([GET_MAIL, GET_ACCOUNTS]), cfg=cfg)
        injected = system_prompt(sc)[len(SYSTEM_BASE):]
        assert approx_tokens(injected) <= cfg.budget_tokens
        d0 = decisions(root)[0]
        # something relevant was left out because of a cap (with a tiny budget the token cost alone sinks it)
        assert set(d0["reasons"]) & {"over_item_cap", "over_kind_cap", "over_budget", "below_score_floor"}
        if cfg.budget_tokens >= 60:
            assert set(d0["reasons"]) & {"over_item_cap", "over_kind_cap", "over_budget"}
        for d in decisions(root):  # the caps hold at EVERY decision point
            assert d["tokens_injected"] <= cfg.budget_tokens and len(d["selected"]) <= cfg.max_items
            assert sum(s["tokens"] for s in d["selected"]) <= cfg.budget_tokens
        for m in ep.messages:
            if m["role"] == "tool" and "[context update]" in m["content"]:
                note = m["content"].split("[context update]", 1)[1]
                assert approx_tokens(note) <= cfg.budget_tokens + 40  # + at most one plan-step reminder line
    assert not c.shown and system_prompt(sc) == SYSTEM_BASE  # a 20-token budget fits nothing: nothing is injected


def test_task_budget_caps_all_decision_points_together(tmp_path):
    st = seeded(tmp_path, fix_run(4, "Eon"))
    sc = Script([GET_ACCOUNTS, quote(5), quote(5), quote(5), quote(5)])
    c, ep, _ = run(tmp_path, st.repo, sc, env=Workspace(needs_approver=True),
                   cfg=ControlConfig(task_budget_tokens=90, budget_tokens=90))
    assert c.tokens_injected <= 90
    extra = sum(approx_tokens(m["content"].split("[context update]", 1)[1]) for m in ep.messages
                if m["role"] == "tool" and "[context update]" in m["content"])
    assert approx_tokens(system_prompt(sc)[len(SYSTEM_BASE):]) + extra <= 90 + 6  # + the note headers


# ------------------------------------------------------------------------------------------------ pitfalls
def test_a_pitfall_is_injected_only_after_its_operation_failed(tmp_path):
    st = seeded(tmp_path, fix_run(4, "Eon"))
    sc = Script([GET_MAIL, quote(15), quote(15, approver="lead")])
    c, ep, env = run(tmp_path, st.repo, sc, env=Workspace(needs_approver=True),
                     cfg=ControlConfig(policy_sources=False, plan_reminders=False))
    assert "If POST fakecrm/v1/quotes fails" not in system_prompt(sc)  # not at task start: O was not attempted
    tool = [m["content"] for m in ep.messages if m["role"] == "tool"]
    assert "If POST" not in tool[0]                                    # nor after an unrelated action
    assert "[context update] If POST fakecrm/v1/quotes fails with 400" in tool[1] and "add approver" in tool[1]
    ds = decisions(tmp_path)
    pf = next(i for i in c.shown if c.shown[i].cand.kind == "pitfall")
    assert by_id(ds[0])[pf]["reason"].startswith("applicability_unknown:failing(")
    assert by_id(ds[1])[pf]["reason"].startswith("applicability_unknown:failing(")
    assert by_id(ds[2])[pf]["selected"] and by_id(ds[2])[pf]["triggered"]
    out = {o["item"]: o for o in log_lines(tmp_path) if o["type"] == "outcome"}
    assert out[pf]["outcome"] == "followed" and out[pf]["matched_actions"] == [2] and env.score() == 1.0


def test_a_pitfall_is_injected_before_the_operation_when_it_is_the_next_plan_step(tmp_path):
    """'About to be attempted': the executor follows a shown plan whose next step is O."""
    st = seeded(tmp_path, fix_run(4, "Eon"))

    def second(messages):  # an executor that applies the fix it was just shown
        return quote(15, approver="lead") if "add approver" in messages[-1]["content"] else quote(15)

    sc = Script([GET_ACCOUNTS, second])
    c, ep, env = run(tmp_path, st.repo, sc, env=Workspace(needs_approver=True),
                     cfg=ControlConfig(policy_sources=False))
    tool = [m["content"] for m in ep.messages if m["role"] == "tool"]
    assert "If POST fakecrm/v1/quotes fails with 400" in tool[0] and env.score() == 1.0
    assert not c.state.overlay.of_kind("requires_field")  # the error never happened


def test_a_pitfall_is_not_injected_when_the_operation_succeeds(tmp_path):
    st = seeded(tmp_path, fix_run(4, "Eon"))
    c, ep, _ = run(tmp_path, st.repo, Script([GET_MAIL, quote(15)]), cfg=ControlConfig(policy_sources=False))
    assert not any(s.cand.kind == "pitfall" for s in c.shown.values())
    assert not any("If POST" in m["content"] for m in ep.messages if m["role"] == "tool")


# ------------------------------------------------------------------------------------------------ 9. fallback
def reminders(ep):
    return [m["content"].split("[context update]", 1)[1] for m in ep.messages
            if m["role"] == "tool" and "[context update] plan [" in m["content"]]


def test_plan_is_followed_step_by_step_with_one_line_reminders(tmp_path):
    st = seeded(tmp_path)
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=1))
    rs = reminders(ep)
    assert len(rs) == 2 and "next step 2: GET fakecrm/v1/accounts" in rs[0] and "next step 3: POST" in rs[1]
    assert all(len(r.strip().splitlines()) == 1 for r in rs)
    out = [o for o in log_lines(tmp_path) if o["type"] == "outcome"][0]
    assert out["outcome"] == "followed" and out["matched_actions"] == [0, 1, 2] and out["withdrawn"] is None


def test_fallback_after_deviation_with_an_error_withdraws_the_plan_silently(tmp_path):
    st = seeded(tmp_path)
    bad = ("api_fetch", {"method": "POST", "url": "https://api.fakecrm.test/v1/discounts", "body": "{}"})
    sc = Script([GET_MAIL, bad, GET_ACCOUNTS, quote(15)])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=1))
    mail = st.plans()["mail"]
    assert c.shown[mail].withdrawn == {"at_action": 1, "reason": "deviation_with_error", "overlay": []}
    tool = [m["content"] for m in ep.messages if m["role"] == "tool"]
    assert "next step 2" in tool[0]                      # followed so far: reminded
    assert all("[context update]" not in t for t in tool[1:])   # after the deviation: nothing further at all
    assert all(d["selected"] == [] for d in decisions(tmp_path)[1:])
    out = {o["item"]: o for o in log_lines(tmp_path) if o["type"] == "outcome"}[mail]
    assert out["withdrawn"]["reason"] == "deviation_with_error" and out["outcome"] == "ignored"
    assert out["matched_actions"] == [0]   # actions after the withdrawal are not credited to the plan


def test_a_failed_lookup_on_an_unrelated_service_does_not_withdraw_the_plan(tmp_path):
    st = seeded(tmp_path)
    other = ("api_fetch", {"method": "GET", "url": "https://api.weather.test/v1/today"})
    sc = Script([GET_MAIL, other, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=1))
    assert c.shown[st.plans()["mail"]].withdrawn is None and len(reminders(ep)) == 2


# ------------------------------------------------------------------------------------------------ 10. utility
def follow_and_fail(root, st, n, start=0, cfg=None):
    """Episodes in which the executor follows the mail plan step by step and the task is graded 0."""
    for k in range(start, start + n):
        sc = Script([GET_MAIL, GET_ACCOUNTS, quote(99, policy_message="M_2001")])
        c, _, env = run(root, st.repo, sc, cfg=cfg or ControlConfig(policy_sources=False, max_items=2),
                        episode=f"ws:fail{k}")
        assert env.score() == 0.0
    return c


def test_utility_statistics_persist_and_down_weight_an_item_that_is_followed_and_fails(tmp_path):
    st = seeded(tmp_path, chat_run(9, "Garnet"))
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    cfg = ControlConfig(policy_sources=False, max_items=2)
    follow_and_fail(tmp_path, st, 1, cfg=cfg)
    first = by_id(decisions(tmp_path)[0])[mail]
    assert first["selected"] and first["utility_stats"]["shown"] == 0
    u = UtilityStore(tmp_path, priors=cfg.utility_prior)
    s1 = u.stats(mail)
    assert (s1.shown, s1.followed, s1.ignored, s1.followed_sum) == (1, 1, 0, 0.0) and not u.flagged(mail)
    follow_and_fail(tmp_path, st, 5, start=1, cfg=cfg)
    s = UtilityStore(tmp_path, priors=cfg.utility_prior).stats(mail)
    assert s.followed >= 3 and s.utility(0.7) < 0.25 < ItemStatsNew(0.7)
    flags = json.loads((tmp_path / "control" / "quarantine_review.json").read_text())
    assert flags[mail]["quarantine_review"] is True and flags[mail]["basis"] == "observational"
    assert flags[mail]["stats"]["followed"] >= 3 and "reference" in flags[mail]
    assert st.repo.view.peek(mail).status == "confirmed"  # flagged for review, never deleted or edited
    # the next decision: the flagged item is down-weighted below the alternative, which takes its place
    c2, _, _ = run(tmp_path, st.repo, sc := Script([GET_CHAT]), cfg=cfg, episode="ws:after")
    last = [d for d in decisions(tmp_path) if d["trigger"] == "task_start"][-1]
    rec = by_id(last)[mail]
    assert not rec["selected"] and rec["utility_stats"]["quarantine_review"] and rec["components"]["risk"] >= 1.0
    assert rec["components"]["utility"] < first["components"]["utility"] and rec["score"] < first["score"]
    assert mail not in c2.shown and chat in c2.shown and "GET chatter/v1/history" in system_prompt(sc)


def ItemStatsNew(prior):
    from swm2.control import ItemStats
    return ItemStats().utility(prior)


def test_utility_is_ignored_when_use_utility_is_off_and_not_learned_when_learn_utility_is_off(tmp_path):
    st = seeded(tmp_path)
    mail = st.plans()["mail"]
    cfg = ControlConfig(policy_sources=False, max_items=2, use_utility=False, learn_utility=False)
    follow_and_fail(tmp_path, st, 6, cfg=cfg)
    assert not (tmp_path / "control" / "utility.json").exists()
    assert not (tmp_path / "control" / "quarantine_review.json").exists()
    ds = [d for d in decisions(tmp_path) if d["trigger"] == "task_start"]
    assert all(by_id(d)[mail]["selected"] and by_id(d)[mail]["components"]["utility"] == 0.7 for d in ds)


def test_new_items_start_below_the_fixed_prior_and_successes_raise_them(tmp_path):
    from swm2.control import ItemStats
    new = ItemStats()
    assert new.utility(0.7) < 0.7 and new.utility(0.4) < 0.4
    u = UtilityStore(tmp_path, priors={"procedure": 0.7})
    for k in range(4):
        u.apply(f"e{k}", [{"id": "x", "kind": "procedure", "outcome": "followed"}], 1.0)
    assert u.stats("x").utility(0.7) > 0.7 and not u.flagged("x")
    assert u.apply("e0", [{"id": "x", "kind": "procedure", "outcome": "followed"}], 0.0)["applied"] is False
    assert u.stats("x").followed == 4  # idempotent per episode


def test_observational_statistics_and_causal_ablations_are_kept_apart(tmp_path):
    u = UtilityStore(tmp_path, priors={"procedure": 0.7})
    u.apply("e1", [{"id": "x", "kind": "procedure", "outcome": "followed"}], 1.0)
    before = (tmp_path / "control" / "utility.json").read_text()
    for k in range(3):
        u.record_ablation("x", "shown", 0.0, episode=f"a{k}", design="ab-1", pair=f"p{k}")
        u.record_ablation("x", "withheld", 1.0, episode=f"b{k}", design="ab-1", pair=f"p{k}")
    assert (tmp_path / "control" / "utility.json").read_text() == before
    est = u.causal_estimate("x", min_n=3)
    assert est["effect"] == -1.0 and est["basis"] == "controlled ablation" and est["shown_n"] == 3
    obs, basis = u.utility("x", prior=0.7)
    cau, basis2 = u.utility("x", prior=0.7, causal=True)
    assert (basis, basis2) == ("observational", "causal") and cau < obs
    with pytest.raises(ValueError):
        u.record_ablation("x", "sometimes", 1.0)


def test_concurrent_utility_updates_from_the_same_snapshot_both_land(tmp_path):
    a, b = UtilityStore(tmp_path), UtilityStore(tmp_path)
    a.stats("x"), b.stats("x")  # both read the (empty) file first
    a.apply("e1", [{"id": "x", "kind": "fact", "outcome": "followed"}], 1.0)
    b.apply("e2", [{"id": "x", "kind": "fact", "outcome": "ignored"}], 0.0)
    s = UtilityStore(tmp_path).stats("x")
    assert (s.shown, s.followed, s.ignored) == (2, 1, 1)


# ------------------------------------------------------------------------------------------------ 11. the log
DECISION_FIELDS = {"type", "episode", "scope", "snapshot", "online_context", "decision", "trigger", "turn",
                   "action_index", "query", "state", "n_candidates", "reasons", "candidates",
                   "candidates_not_listed", "selected", "tokens_injected", "overlay_used"}
CANDIDATE_FIELDS = {"id", "kind", "source", "scope", "status", "support", "against", "confidence", "services", "ops",
                    "applies", "claim", "relevance", "lexical", "structural", "triggered", "applicability",
                    "components", "utility_stats", "score", "selected", "reason", "stage", "level", "tokens",
                    "position"}
OUTCOME_FIELDS = {"type", "episode", "item", "kind", "source", "decision", "channel", "position", "tokens",
                  "presented_before_action", "turn", "levels", "outcome", "followed", "matched_actions", "detail",
                  "withdrawn", "completed", "reminders", "linkage", "episode_score", "episode_success"}


def test_utilization_log_has_every_field_and_classifies_followed_and_ignored_by_actions(tmp_path):
    st = seeded(tmp_path, chat_run(9, "Garnet"))
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    # the executor follows the chat plan and ignores the mail plan and the source hint (it never reads the mailbox)
    sc = Script([GET_CHAT, GET_ACCOUNTS, quote(15, policy_thread="C_3001")])
    c, ep, env = run(tmp_path, st.repo, sc)
    lines = log_lines(tmp_path)
    ds = [x for x in lines if x["type"] == "decision"]
    outs = {x["item"]: x for x in lines if x["type"] == "outcome"}
    epi = [x for x in lines if x["type"] == "episode"]
    assert len(ds) == ep.n_turns and len(epi) == 1 and ds[0]["trigger"] == "task_start"
    for d in ds:
        assert DECISION_FIELDS <= set(d), DECISION_FIELDS - set(d)
        assert {"action_index", "services_ok", "services_unavailable", "ops_ok", "ops_failed", "entities_in_hand",
                "last", "overlay"} <= set(d["state"])
        for cand in d["candidates"]:
            assert CANDIDATE_FIELDS <= set(cand), CANDIDATE_FIELDS - set(cand)
            assert cand["reason"] and (cand["selected"] == (cand["reason"] == "selected"))
            assert cand["level"] == ("presented" if cand["selected"] else
                                     "retrieved" if cand["score"] is not None else "filtered")
        for s in d["selected"]:
            assert {"id", "kind", "position", "tokens", "score", "why"} <= set(s)
    assert {mail, chat} <= set(outs) and any(o["kind"] == "source_hint" for o in outs.values())
    for o in outs.values():
        assert OUTCOME_FIELDS <= set(o), OUTCOME_FIELDS - set(o)
        assert o["levels"]["retrieved"] and o["levels"]["presented"] and o["episode_score"] == 1.0
        assert o["linkage"] == "actions only (no self-report)"
    assert outs[chat]["outcome"] == "followed" and outs[chat]["matched_actions"] == [0, 1, 2]
    assert outs[mail]["outcome"] == "ignored" and outs[mail]["levels"]["followed"] is False
    hint = next(o for o in outs.values() if o["kind"] == "source_hint")
    assert hint["outcome"] == "ignored" and "mailbox" in hint["detail"]
    positions = sorted(o["position"] for o in outs.values())
    assert positions == [0, 1, 2] and all(o["tokens"] > 0 and o["channel"] == "brief" for o in outs.values())
    assert epi[0]["presented"] == 3 and epi[0]["followed"] == 1 and epi[0]["ignored"] == 2 and epi[0]["score"] == 1.0
    assert epi[0]["weights"] == ControlConfig().weights()


def test_follow_classification_flips_with_the_scripted_behaviour(tmp_path):
    st = seeded(tmp_path, chat_run(9, "Garnet"), mail_run(8, "Fjord"))
    mail, chat = st.plans()["mail"], st.plans()["chat"]
    sc = Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")])
    run(tmp_path, st.repo, sc)
    outs = {x["item"]: x for x in log_lines(tmp_path) if x["type"] == "outcome"}
    assert outs[mail]["outcome"] == "followed" and outs[chat]["outcome"] == "ignored"
    assert next(o for o in outs.values() if o["kind"] == "source_hint")["outcome"] == "followed"


def test_an_item_without_an_action_level_expectation_is_unassessed_not_guessed(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-text", "rule", "Never create a discount quote for an account before reading the sales team discount "
             "policy", status="confirmed")
    run(tmp_path, st.repo, Script([GET_MAIL, "x" and ("api_fetch", {"method": "GET", "url": "https://x.test/"})]))
    out = {x["item"]: x for x in log_lines(tmp_path) if x["type"] == "outcome"}["r-text"]
    assert out["outcome"] == "unassessed" and out["followed"] is None and out["levels"]["followed"] is None
    s = UtilityStore(tmp_path).stats("r-text")
    assert (s.shown, s.followed, s.ignored, s.unassessed) == (1, 0, 0, 1)


def test_nothing_is_written_before_finish(tmp_path):
    st = seeded(tmp_path)
    c, _, _ = run(tmp_path, st.repo, Script([GET_MAIL]), finish=False)
    assert c.shown and not (tmp_path / "control").exists()


# ------------------------------------------------------------------------------------------------ compilation
def test_kind_specific_compilation():
    assert compile_rule("It seems that you should possibly never email twice (unconfirmed)") == \
        "Rule: you should never email twice"
    assert compile_rule("the quote needs a tier", "must") == "Must: the quote needs a tier"
    assert clean("Always attach the PDF [hypothesis: seen once]") == "Always attach the PDF"
    pf = {"key": K_QUOTE, "error": {"code": 400, "class": None, "message": "Missing required field: <name>"},
          "fix": {"kind": "args_changed", "key": K_QUOTE, "added": ["body.approver"], "removed": [], "changed": []}}
    assert compile_pitfall(pf) == ("If POST fakecrm/v1/quotes fails with 400 (Missing required field: <name>): retry "
                                   "it and add approver.")
    p = {"support": 2, "pattern": [{"key": "get_a/v1/x", "args": {}, "role": "read", "repeat": 1},
                                   {"key": "post_a/v1/y", "args": {"body": {"ref": "<id_1>", "mode": "fast"}},
                                    "role": "write", "repeat": 3}],
         "slots": {"id_1": {"type": "id", "from": {"step": 0, "field": "items[].id"}}}}
    full = compile_plan(p, 200)
    assert full.splitlines()[1:] == ["1. GET a/v1/x", '2. POST a/v1/y x3 (once per item): mode="fast", '
                                     "ref=<id_1←step1.items[].id>"]
    assert compile_plan(p, 200, detail="abstract").splitlines()[2] == "2. POST a/v1/y x3 (once per item): mode, ref"
    assert approx_tokens(compile_plan(p, 20)) <= 20


# ------------------------------------------------------------------------------------------------ B. sources
def test_source_kinds_and_consulted_sources_before_the_writes():
    assert source_kind("get_gmail/gmail/v1/users/{id}/messages") == "mailbox"
    assert source_kind("get_slack/api/conversations.history") == "channel"
    assert source_kind("get_sheets/v4/spreadsheets/{id}/values:batchGet") == "spreadsheet"
    assert source_kind("get_googleapis/drive/v3/files") == "document"
    assert source_kind("get_salesforce/services/data/v61.0/query") == "salesforce records"
    assert source_kind("search_api") == "" and source_kind("get_base64") == ""
    docs = ("api_fetch", {"method": "GET", "url": "https://api.notion.test/v1/pages"})
    r = raw(1, [step(("api_search", {"query": "x"})), step(GET_CHAT), step(GET_ACCOUNTS), step(GET_MAIL),
                step(GET_CHAT), step(GET_MAIL, ok=False), step(quote(15)), step(docs)], 1.0)
    assert source_kind("get_notion/v1/pages") == "document"
    assert [(s["kind"], s["position"]) for s in consulted_sources(r)] == [
        ("channel", 0), ("fakecrm records", 1), ("mailbox", 2)]  # ordered, distinct, only before the first write


def test_source_hint_names_where_the_instructions_lived_in_similar_successful_runs(tmp_path):
    raws = [mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"),
            raw(4, [step(GET_CHAT), step(quote(1))], 0.0),                       # a failed run: not evidence
            raw(5, [step(GET_CHAT), step(quote(1))], 1.0, scope="other/scope")]  # another scope
    h = source_hint(raws, INSTRUCTION.format(name="Acme"), SCOPE)
    assert [o["kind"] for o in h.order] == ["mailbox"] and h.n_runs == 3 and h.order[0]["n"] == 2
    assert h.basis == "raw" and sorted(h.episodes) == ["ws:seed0001", "ws:seed0002", "ws:seed0003"]
    text = h.text()
    assert text.startswith("Where the governing instructions usually live for this kind of task: check the mailbox")
    assert "Acme" not in text and "Borealis" not in text and "M_20" not in text
    both = source_hint([raw(n, [step(GET_CHAT), step(GET_MAIL), step(quote(15))], 1.0) for n in (1, 2)],
                       INSTRUCTION.format(name="Acme"), SCOPE)
    assert [o["kind"] for o in both.order] == ["channel", "mailbox"] and ", then " in both.text()
    assert source_hint(raws, "Rotate the database credentials on the staging cluster", SCOPE) is None
    alt = source_hint(raws, INSTRUCTION.format(name="Acme"), SCOPE, exclude_services={"mailbox"})
    assert [o["kind"] for o in alt.order] == ["channel"] and alt.id != h.id


def test_source_hint_falls_back_to_experience_payloads_without_raw_records(tmp_path):
    st = seeded(tmp_path)
    import shutil
    shutil.rmtree(tmp_path / "experience" / "raw")
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]))
    hint = next(s for s in c.shown.values() if s.cand.kind == "source_hint")
    assert hint.cand.meta["basis"] == "experience" and "check the mailbox" in system_prompt(sc)


def test_one_kind_cannot_take_every_slot(tmp_path):
    st = seeded(tmp_path)
    for i in range(6):
        st.entry(f"r-{i}", "rule", f"Never create a discount quote for an account before step {i} of the sales team "
                 f"discount policy checklist is done", status="confirmed",
                 evidence_for=["ws:seed0001", "ws:seed0002", "ws:seed0003"])
    kinds = ("constraint", "source_hint")
    c, _, _ = run(tmp_path, st.repo, Script([]), cfg=ControlConfig(max_items=4, budget_tokens=800, kinds=kinds))
    shown = sorted(s.cand.kind for s in c.shown.values())
    assert shown == ["constraint", "constraint", "source_hint"]  # a free slot is left empty rather than a third rule
    assert decisions(tmp_path)[0]["reasons"]["over_kind_cap"] == 4
    other = tmp_path / "nocap"
    other.mkdir()
    c2, _, _ = run(other, st.repo, Script([]), cfg=ControlConfig(max_items=4, budget_tokens=800, kinds=kinds,
                                                                 max_per_kind=4))
    assert sorted(s.cand.kind for s in c2.shown.values()).count("constraint") > 2


def test_sources_from_payload_prefers_the_extractors_consulted_list():
    from swm2.control.sources import sources_from_payload
    p = {"polarity": "positive", "consulted": [{"key": "get_slack/api/conversations.history"},
                                               {"key": "get_sheets/v4/spreadsheets/{id}/values"}],
         "pattern": [{"key": "get_gmail/gmail/v1/users/{id}/messages", "role": "read"},
                     {"key": "post_crm/v1/x", "role": "write"}], "exploration": {"keys": {"search_api": 3}}}
    assert [s["kind"] for s in sources_from_payload(p)] == ["channel", "spreadsheet", "mailbox"]
    del p["consulted"]
    assert [s["kind"] for s in sources_from_payload(p)] == ["mailbox"]


def test_the_brief_header_counts_against_the_budget(tmp_path):
    st = seeded(tmp_path)
    base = dict(max_items=1, policy_sources=False, use_utility=False, learn_utility=False)
    ca, _, _ = run(tmp_path, st.repo, Script([]), cfg=ControlConfig(**base), finish=False)
    item = next(iter(ca.shown.values()))
    seen = set()
    for k in range(8, 18):  # budgets around "the item fits, the item plus header and separators may not"
        cfg = ControlConfig(budget_tokens=item.tokens + k, w_tokens=0.0, **base)
        c, _, _ = run(tmp_path, st.repo, sc := Script([]), cfg=cfg, finish=False)
        injected = system_prompt(sc)[len(SYSTEM_BASE):]
        assert approx_tokens(injected) <= cfg.budget_tokens, k
        seen.add(bool(c.shown) and next(iter(c.shown.values())).tokens == item.tokens)
    assert seen == {True, False}  # the range really crosses the boundary for the full rendering
