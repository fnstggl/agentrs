"""Audit round 2 (results/swm3/audit2/part_control.json): component tests for the repaired defects C1-C13, the
keyer mismatch SM2-K1 and the four mutants that survived the suite (M3 recall output not counted against the task
budget, M5 superseded entries servable, M10 scrub = identity, M14 never-items always followed). Scripted executors
only: no LLM, no API."""
import json
import shutil

import pytest
from ctl_helpers import (CRM, GET_ACCOUNTS, GET_CHAT, GET_MAIL, INSTRUCTION, K_QUOTE, SCOPE, Script, Store, Workspace,
                         WorkspaceDev, call, chat_run, fix_run, log_lines, mail_run, quote, seed_system,
                         system_prompt)
from swm.agent import Task
from swm2.control import ControlConfig, Controller, UtilityStore, presets
from swm2.control.candidates import add_source_instructions, scrub
from swm2.control.events import ActionExecuted, EventBus
from swm2.control.leakguard import LeakGuard
from swm2.control.overlay import FastLearner, Step, TaskState
from swm2.core import SWMConfig, SWMv2
from swm2.knowledge import Entry, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import CONTEXT_HEADER, SYSTEM_BASE, BasePlugin, ToolResult, ToolSpec, run_task

TASK = Task(id="t1", instruction=INSTRUCTION.format(name="Acme"))
QUOTE_NO_ACCOUNT = call("POST", f"{CRM}/quotes", discount=15)  # fails: "Missing required field: account_id"
R2ISH = {"l3_every": 0, "use_knowledge_plugin": False, "wm_predict_tool": False, "smap_learn": True,
         "controller": True, "online_context": True, "note_bits": 1e9}
RULE = "Never create a discount quote for an account before reading the sales team discount policy"


def seeded(tmp_path, *extra):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return Store(tmp_path).add(mail_run(1, "Borealis"), mail_run(2, "Cirrus"), chat_run(3, "Dynamo"), *extra)


def run(root, repo, script, *, cfg=None, env=None, max_turns=8, episode="ws:t1", finish=True, task=TASK, plugins=(),
        **kw):
    env = env or Workspace()
    c = Controller(root, repo, SCOPE, cfg=cfg or ControlConfig(), episode=episode, **kw)
    ep, _ = run_task(script, env, task, list(plugins) + [c], online_context=True, max_turns=max_turns)
    if finish:
        c.finish(env.score(), env.score() >= 1.0)
    return c, ep, env


def decisions(root):
    return [x for x in log_lines(root) if x["type"] == "decision"]


def by_id(dec):
    return {c["id"]: c for c in dec["candidates"]}


def tool_outputs(ep):
    return [m["content"] for m in ep.messages if m["role"] == "tool"]


def notes(ep):
    return [m["content"].split(CONTEXT_HEADER, 1)[1] for m in ep.messages
            if m["role"] in ("tool", "user") and CONTEXT_HEADER in str(m["content"])]


def added_tokens(script, ep):
    """Tokens of everything the controller put in front of the executor, measured on the messages: the brief
    (with its separator), every context note (with its header) and every recall answer."""
    n = approx_tokens(system_prompt(script)[len(SYSTEM_BASE):])
    for t in tool_outputs(ep):
        body, sep, note = t.partition(f"\n\n{CONTEXT_HEADER} ")
        if sep:
            n += approx_tokens(sep + note)
        if body.startswith("[1] "):
            n += approx_tokens(body)
    return n


# ================================================================================================ C1
def test_empty_store_r2_no_retrieval_and_r0_are_byte_identical_in_an_episode_with_a_failing_call(tmp_path):
    """R2 "shows the executor nothing" of the world model and no_retrieval "injects nothing": on an EMPTY store
    the full message list and the tool list of every turn equal the plain agent's, also after a call failed (the
    world model's first-seen-error note respects ``note_bits``)."""
    steps = [GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS, quote(15)]
    seen = {}
    for name in ("R0", "R2", "no_retrieval"):
        p = presets.get(name) if name == "R0" else presets.get(name, l3_every=0)
        sc = Script(list(steps))
        swm = SWMv2(tmp_path / name, p.config, executor_llm=sc, is_read=WorkspaceDev.is_read, **p.system)
        rec = swm.step(WorkspaceDev(), "quote-acme")
        swm.close()
        assert rec["summary"]["actions"] == 4 and rec["feedback"]["score"] == 1.0
        seen[name] = sc.seen
    assert len(seen["R0"]) == 5 and any("Missing required field" in m["content"] for m in seen["R0"][-1]["messages"]
                                        if m["role"] == "tool")  # the failing call is in the episode
    for name in ("R2", "no_retrieval"):
        assert len(seen[name]) == len(seen["R0"])
        for turn, (a, b) in enumerate(zip(seen[name], seen["R0"])):
            assert json.dumps(a["messages"], sort_keys=True) == json.dumps(b["messages"], sort_keys=True), (name, turn)
            assert json.dumps(a["tools"], sort_keys=True) == json.dumps(b["tools"], sort_keys=True), (name, turn)


def test_the_first_seen_error_note_is_still_given_at_the_default_threshold():
    """The fix is a threshold, not a removal: with the default ``note_bits`` the world model still says that an
    error is new (R3 keeps its L0 notes)."""
    from swm2.wm.plugin import NOVEL_ERROR_BITS, WMPlugin
    assert WMPlugin().note_bits <= NOVEL_ERROR_BITS < presets.NO_NOTES

    class Ev:
        kind, target, observed, action, new_hypothesis_ids, score = "novel", "status", "err:missing", "post_x", [], 0.0

    class Rep:
        events = [Ev()]

    assert "first time seeing" in WMPlugin(note_bits=2.0)._note(Rep())
    assert WMPlugin(note_bits=presets.NO_NOTES)._note(Rep()) is None


# ================================================================================================ C2
def test_the_two_sides_of_a_conflict_are_not_shown_at_different_decision_points(tmp_path):
    st = seeded(tmp_path)
    claim = lambda v, **x: {"control": {"claim": ["quote.discount.source", v], **x}}  # noqa: E731
    gate = [{"pred": "failing", "arg": K_QUOTE, "gate": True}]
    st.entry("r-a", "rule", "Always take the discount for a quote of an account from the sales team discount policy "
             "message", status="confirmed", evidence_for=["ws:seed0001", "ws:seed0002"], meta=claim("mail"))
    st.entry("r-b", "rule", "Always take the discount for a quote of an account from the account tier, not from the "
             "sales team discount policy", status="confirmed", meta=claim("tier", applies=gate))
    st.entry("r-c", "rule", "Always take the discount for a quote of an account from the sales team discount policy "
             "message of the mailbox", status="confirmed", meta=claim("mail", applies=gate))
    cfg = ControlConfig(max_items=5, budget_tokens=800, policy_sources=False)
    c, ep, _ = run(tmp_path, st.repo, Script([GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS, quote(15)]), cfg=cfg)
    assert c.shown["r-a"].channel == "brief" and "r-b" not in c.shown and "r-c" not in c.shown
    later = by_id([d for d in decisions(tmp_path) if d["trigger"] == "turn" and d["action_index"] == 2][0])
    assert later["r-b"]["reason"] == "conflict_with_shown:r-a"     # the other side of what the task was told
    assert later["r-c"]["reason"] == "redundant_with_shown:r-a"    # the same claim again
    assert not any("account tier" in n for n in notes(ep))
    # control: without the earlier item the gated rule IS shown when its trigger fires
    other = tmp_path / "alone"
    so = seeded(other)
    so.entry("r-b", "rule", "Always take the discount for a quote of an account from the account tier, not from the "
             "sales team discount policy", status="confirmed", meta=claim("tier", applies=gate))
    c2, ep2, _ = run(other, so.repo, Script([GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS, quote(15)]), cfg=cfg)
    assert "r-b" in c2.shown and any("account tier" in n for n in notes(ep2))


def test_an_open_contradiction_record_also_blocks_the_later_side(tmp_path):
    from swm2.knowledge.schema import ContradictionInfo
    st = seeded(tmp_path)
    st.entry("r-a", "rule", "Always take the discount for a quote of an account from the sales team discount policy "
             "message", status="confirmed", evidence_for=["ws:seed0001", "ws:seed0002"])
    st.entry("r-b", "rule", "Always take the discount for a quote of an account from the account tier, not from the "
             "sales team discount policy", status="confirmed",
             meta={"control": {"applies": [{"pred": "failing", "arg": K_QUOTE, "gate": True}]}})
    with st.repo.transaction("contradiction", t=2, author="learner/L2") as tx:
        tx.add(Entry(id="c-1", kind="contradiction", status="hypothesis", scope=Scope(paths=[SCOPE]),
                     brief="r-a and r-b disagree about the source of the discount",
                     contradiction=ContradictionInfo(entries=["r-a", "r-b"], state="open")))
    c, ep, _ = run(tmp_path, st.repo, Script([GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS]),
                   cfg=ControlConfig(max_items=5, budget_tokens=800, policy_sources=False))
    assert "r-a" in c.shown and "r-b" not in c.shown
    reasons = [by_id(d)["r-b"]["reason"] for d in decisions(tmp_path) if "r-b" in by_id(d)]
    assert "conflict_with_shown:r-a" in reasons


# ================================================================================================ C3 / C4 / M3
def test_recall_keeps_every_gate_unknown_unlocks_nothing(tmp_path):
    """The recall tool is an ordinary decision point: a pitfall whose operation did not fail, a consolidation-
    conditional entry whose outcome was not observed, and a conditional plan whose lookup did not happen stay
    hidden when the executor asks -- and are served once the gate is TRUE."""
    st = seeded(tmp_path, fix_run(4, "Eon"))
    st.entry("r-cond", "rule", "Never create a discount quote for an account without the approver field of the sales "
             "team", status="confirmed", meta={"swm3": {"conditional": [{"key": K_QUOTE, "value": "err"}]}})
    q = {"query": "discount quote fails missing required field approver"}
    sc = Script([("recall", q), GET_MAIL, QUOTE_NO_ACCOUNT, ("recall", q)])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=ControlConfig(policy_sources=False, max_items=3))
    first, second = [d for d in decisions(tmp_path) if d["trigger"] == "recall"]
    cands = by_id(first)
    assert cands["r-cond"]["reason"] == f"applicability_unknown:outcome({K_QUOTE})" and not cands["r-cond"]["selected"]
    pitfalls = [x for x in first["candidates"] if x["kind"] == "pitfall"]
    assert pitfalls and all(x["reason"].startswith("applicability_unknown:failing") for x in pitfalls)
    out = tool_outputs(ep)
    assert "without the approver" not in out[0] and "fails with" not in out[0]
    # after the quote call failed the conditional rule's gate is TRUE: it is served (at the boundary or on request)
    assert "r-cond" in c.shown and c.shown["r-cond"].action_index == 2
    assert all(s["id"] not in {x["id"] for x in first["selected"]} for s in second["selected"])


def test_recall_output_counts_against_the_task_budget(tmp_path):
    """Mutant M3. Every answer of the recall tool is added to ``tokens_injected`` and bounded by what is left of
    the task budget; with nothing left the tool says so."""
    st = seeded(tmp_path)
    for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]):
        st.entry(f"r-{i}", "rule", f"Never create a discount quote for an account of the sales team before the {w} "
                 f"review of the discount policy is done", status="confirmed")
    cfg = ControlConfig(policy_sources=False, task_budget_tokens=200, max_items=2, lookup_tool=True)
    q = ("recall", {"query": "discount quote for the account sales team policy review"})
    sc = Script([q, q, q, q, q, GET_MAIL])
    c, ep, _ = run(tmp_path, st.repo, sc, cfg=cfg, max_turns=10)
    brief = system_prompt(sc)[len(SYSTEM_BASE):]
    outs = [t.partition(f"\n\n{CONTEXT_HEADER} ")[0] for t in tool_outputs(ep)[:5]]
    served = [t for t in outs if "Nothing stored" not in t]
    assert served and len(served) < 5 and "Nothing stored" in outs[-1]   # the budget ran out, the tool says so
    assert approx_tokens(brief) + sum(approx_tokens(t) for t in served) <= cfg.task_budget_tokens
    assert sum(approx_tokens(t) for t in served) > 0.3 * cfg.task_budget_tokens   # the answers are a real share
    assert c.tokens_injected == added_tokens(sc, ep) <= cfg.task_budget_tokens
    recs = [d for d in decisions(tmp_path) if d["trigger"] == "recall"]
    ids = [s["id"] for d in recs for s in d["selected"]]
    in_brief = {i for i, sh in c.shown.items() if sh.channel == "brief"}
    assert len(ids) == len(set(ids)) and not set(ids) & in_brief   # nothing is repeated, also not the brief's items
    assert {sh.channel for sh in c.shown.values()} == {"brief", "recall"}
    assert json.loads(open(tmp_path / "control" / "utilization.jsonl").read().splitlines()[-1])["tokens_injected"] \
        == c.tokens_injected


# ================================================================================================ C5
def test_an_item_quarantined_while_the_task_runs_is_neither_injected_nor_reminded(tmp_path):
    st = seeded(tmp_path)
    st.entry("r-q", "rule", "Never create a discount quote for an account without the approver field of the sales "
             "team", status="confirmed",
             meta={"control": {"applies": [{"pred": "failing", "arg": K_QUOTE, "gate": True}]}})
    mail = st.plans()["mail"]

    def quarantine_then_fail(messages):
        (tmp_path / "control").mkdir(exist_ok=True)
        (tmp_path / "control" / "quarantined.json").write_text(json.dumps({"items": ["r-q", mail]}))
        return QUOTE_NO_ACCOUNT

    c, ep, _ = run(tmp_path, st.repo, Script([GET_MAIL, quarantine_then_fail, GET_ACCOUNTS, quote(15)]),
                   cfg=ControlConfig(policy_sources=False, max_items=2))
    assert "r-q" not in c.shown and not any("without the approver" in n for n in notes(ep))
    recs = [by_id(d)["r-q"]["reason"] for d in decisions(tmp_path) if "r-q" in by_id(d)]
    assert recs[0] != "status:quarantined" and recs[-1] == "status:quarantined"
    # the plan that was already shown is taken back: reminded after its first step, never after the quarantine
    assert c.shown[mail].withdrawn["reason"] == "quarantined"
    ns = notes(ep)
    assert "next step 2" in ns[0] and not any("next step" in n for n in ns[1:])
    assert c.trace["quarantined_mid_task"] >= 2


# ================================================================================================ C6 / M14
def never_rule(st, keys):
    st.entry("r-never", "rule", RULE, status="confirmed", derived_from=["ws:seed0001"],
             meta={"control": {"expect": {"type": "never", "keys": keys}}})


def test_a_never_item_is_ignored_only_on_a_violation_and_unassessed_otherwise(tmp_path):
    """Mutant M14. Executing the forbidden operation is positive evidence (``ignored``); not executing it is no
    evidence of anything (``unassessed``) -- never ``followed``."""
    a = seeded(tmp_path / "a")
    never_rule(a, [K_QUOTE])
    run(tmp_path / "a", a.repo, Script([GET_MAIL, GET_ACCOUNTS, quote(15)]), cfg=ControlConfig(policy_sources=False))
    out = {o["item"]: o for o in log_lines(tmp_path / "a") if o["type"] == "outcome"}["r-never"]
    assert out["outcome"] == "ignored" and out["matched_actions"] == [2] and out["followed"] is False
    s = UtilityStore(tmp_path / "a").stats("r-never")
    assert (s.shown, s.followed, s.ignored, s.unassessed, s.ignored_sum) == (1, 0, 1, 0, 1.0)
    b = seeded(tmp_path / "b")
    never_rule(b, ["delete_fakecrm/v1/quotes"])
    for k, script in enumerate(([GET_MAIL, GET_ACCOUNTS, quote(15)], [GET_MAIL], [])):
        run(tmp_path / "b", b.repo, Script(script), cfg=ControlConfig(policy_sources=False), episode=f"ws:b{k}")
    outs = [o for o in log_lines(tmp_path / "b") if o["type"] == "outcome" and o["item"] == "r-never"]
    assert [o["outcome"] for o in outs] == ["unassessed"] * 3 and all(o["followed"] is None for o in outs)
    s = UtilityStore(tmp_path / "b").stats("r-never")
    assert (s.shown, s.followed, s.ignored, s.unassessed, s.followed_sum) == (3, 0, 0, 3, 0.0)


class Down:
    def chat(self, messages, **kw):
        raise RuntimeError("503 upstream unavailable")


class DownAfter:
    """Answers ``n`` scripted turns, then the API fails."""

    def __init__(self, steps):
        self.inner = Script(steps)

    def chat(self, messages, **kw):
        if not self.inner.steps:
            raise RuntimeError("503 upstream unavailable")
        return self.inner.chat(messages, **kw)


def test_an_episode_that_ended_in_an_executor_error_updates_no_statistics(tmp_path):
    """C6. Outages -- before the first action or in the middle of a followed plan -- are logged and leave
    ``utility.json`` and the review flags untouched; the same behaviour in an episode that ended normally counts."""
    st = seeded(tmp_path)
    mail = st.plans()["mail"]
    cfg = ControlConfig(policy_sources=False, max_items=2)
    for k in range(6):
        ex = Down() if k % 2 else DownAfter([GET_MAIL, GET_ACCOUNTS, quote(99, policy_message="M_2001")])
        c, ep, env = run(tmp_path, st.repo, ex, cfg=cfg, episode=f"ws:down{k}")
        assert ep.stopped == "error" and env.score() == 0.0
        assert "infrastructure error" in c.trace["finish"]["utility_update"]["reason"]
    assert not (tmp_path / "control" / "utility.json").exists()
    assert not (tmp_path / "control" / "quarantine_review.json").exists()
    eps = [x for x in log_lines(tmp_path) if x["type"] == "episode"]
    assert len(eps) == 6 and all(x["stopped"] == "error" and x["utility_update"]["applied"] is False for x in eps)
    # the same followed-and-failed plan in episodes that ENDED: booked, and flagged after enough of them
    for k in range(6):
        sc = Script([GET_MAIL, GET_ACCOUNTS, quote(99, policy_message="M_2001")])
        run(tmp_path, st.repo, sc, cfg=cfg, episode=f"ws:fail{k}")
    u = UtilityStore(tmp_path, priors=cfg.utility_prior)
    assert u.stats(mail).followed >= 3 and u.stats(mail).followed_sum == 0.0 and u.flagged(mail)


def test_executor_outages_on_the_live_path_do_not_flag_a_sound_rule(tmp_path):
    seed = tmp_path / "seed"
    seed_system(seed)
    root = tmp_path / "sys"
    shutil.copytree(seed, root)
    swm = SWMv2.load(root, config=SWMConfig(**{**R2ISH, "control": {"policy_sources": False}}), executor_llm=Down(),
                     is_read=WorkspaceDev.is_read)
    for _ in range(4):
        rec = swm.step(WorkspaceDev(), "quote-acme")
        assert rec["summary"]["stopped"] == "error"
    assert not (root / "control" / "utility.json").exists()
    assert [x["stopped"] for x in log_lines(root) if x["type"] == "episode"] == ["error"] * 4


# ================================================================================================ C7
def test_a_rerun_of_an_episode_replaces_the_statistics_of_its_dead_run(tmp_path):
    """Keyed by episode id AND run: the same run twice (or a caller without a run token) is idempotent; another
    run of the same episode id -- the re-run of a task killed before its checkpoint -- replaces the contribution."""
    u = UtilityStore(tmp_path, priors={"procedure": 0.7}, min_n=1)
    proc = lambda o: [{"id": "x", "kind": "procedure", "outcome": o}]  # noqa: E731
    for k in range(6):
        assert u.apply(f"e{k}", proc("followed"), 0.0, run=f"r{k}")["applied"]
    assert u.flagged("x")
    dead = [{"id": "x", "kind": "procedure", "outcome": "followed"}, {"id": "y", "kind": "fact", "outcome": "ignored"}]
    assert u.apply("e9", dead, 0.0, run="dead")["applied"]
    assert u.apply("e9", dead, 1.0, run="dead")["applied"] is False       # the same run again: idempotent
    assert u.apply("e9", dead, 1.0)["applied"] is False                   # no run token: idempotent
    assert (u.stats("x").followed, u.stats("x").followed_sum, u.stats("y").ignored) == (7, 0.0, 1)
    # a reader that is re-running e9 does not see what the dead run left
    v = UtilityStore(tmp_path, priors={"procedure": 0.7}, min_n=1, exclude_episode="e9")
    assert (v.stats("x").followed, v.stats("y").shown, "y" in v.items()) == (6, 0, False)
    res = u.apply("e9", [{"id": "x", "kind": "procedure", "outcome": "followed"}], 1.0, run="rerun")
    assert res["applied"] and res["replaced_run"] == "dead"
    assert res["cleared"] == ["x"] and not u.flagged("x")   # 6 failures + 1 success: no longer reliably worse
    s = UtilityStore(tmp_path).stats("x")
    assert (s.shown, s.followed, s.followed_sum) == (7, 7, 1.0)
    assert "y" not in UtilityStore(tmp_path).items()                      # the dead run's other item is gone
    d = json.loads((tmp_path / "control" / "utility.json").read_text())
    assert d["applied"].count("e9") == 1 and d["runs"]["e9"]["run"] == "rerun" and d["runs"]["e9"]["score"] == 1.0
    # every earlier episode re-run by a new run: each contribution is replaced, none is added twice
    for k in range(6):
        assert u.apply(f"e{k}", proc("followed"), 1.0, run=f"again{k}")["replaced_run"] == f"r{k}"
    s = UtilityStore(tmp_path, priors={"procedure": 0.7}, min_n=1).stats("x")
    assert (s.shown, s.followed, s.followed_sum) == (7, 7, 7.0)


def test_the_log_holds_one_run_per_episode_and_the_dead_runs_records_are_kept_aside(tmp_path):
    st = seeded(tmp_path)
    mail = st.plans()["mail"]
    cfg = ControlConfig(policy_sources=False, max_items=1)
    run(tmp_path, st.repo, Script([GET_MAIL, GET_ACCOUNTS, quote(3, policy_message="M_2001")]), cfg=cfg,
        episode="ws:other")
    c1, _, env1 = run(tmp_path, st.repo, Script([GET_MAIL, GET_ACCOUNTS, quote(3, policy_message="M_2001")]), cfg=cfg,
                      episode="ws:ep9")    # the dead run: finished, never checkpointed
    assert env1.score() == 0.0 and UtilityStore(tmp_path).stats(mail).followed_sum == 0.0
    c2, _, env2 = run(tmp_path, st.repo, sc := Script([GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001")]),
                      cfg=cfg, episode="ws:ep9")
    assert env2.score() == 1.0 and c1.run != c2.run
    first = by_id([d for d in decisions(tmp_path) if d["episode"] == "ws:ep9"][0])[mail]
    assert first["utility_stats"]["shown"] == 1   # ws:other only: the dead run of ws:ep9 was not read
    lines = log_lines(tmp_path)
    assert {x["run"] for x in lines if x["episode"] == "ws:ep9"} == {c2.run}
    assert len([x for x in lines if x["type"] == "episode" and x["episode"] == "ws:ep9"]) == 1
    assert len([x for x in lines if x["type"] == "episode" and x["episode"] == "ws:other"]) == 1
    aside = [json.loads(x) for x in (tmp_path / "control" / "utilization.superseded.jsonl").read_text().splitlines()]
    assert aside and {x["run"] for x in aside} == {c1.run} and {x["episode"] for x in aside} == {"ws:ep9"}
    s = UtilityStore(tmp_path).stats(mail)
    assert (s.shown, s.followed, s.followed_sum) == (2, 2, 1.0)   # ws:other (0.0) + the re-run (1.0)
    assert c2.trace["finish"]["utility_update"]["replaced_run"] == c1.run


# ================================================================================================ C8
def test_the_task_budget_is_a_hard_cap_on_everything_the_controller_adds(tmp_path):
    """Brief (header and separators), turn notes (their header), reminders and recall answers together never
    exceed ``task_budget_tokens`` -- measured on the text as the loop added it, for a range of caps."""
    st = seeded(tmp_path / "store", fix_run(4, "Eon"))
    gate = {"control": {"applies": [{"pred": "failing", "arg": K_QUOTE, "gate": True}]}}
    for i, w in enumerate(["alpha", "bravo", "charlie", "delta", "echo"]):
        st.entry(f"r-{i}", "rule", f"Never post the quote {w} " + "x" * (3 + i), status="confirmed", meta=gate)
    used = []
    for cap in [3, 9] + list(range(20, 60, 3)) + [90, 133, 171, 260]:
        root = tmp_path / f"t{cap}"
        root.mkdir()
        cfg = ControlConfig(policy_sources=False, max_items=5, max_per_kind=5, task_budget_tokens=cap,
                            budget_tokens=min(cap, 120))
        sc = Script([GET_MAIL, QUOTE_NO_ACCOUNT, ("recall", {"query": "discount quote account policy"}),
                     GET_ACCOUNTS, quote(5), quote(5)])
        c, ep, _ = run(root, st.repo, sc, cfg=cfg, env=Workspace(needs_approver=True))
        added = added_tokens(sc, ep)
        recalled = [d for d in decisions(root) if d["trigger"] == "recall" and d["selected"]]
        assert added == c.tokens_injected <= cap, (cap, added, c.tokens_injected)
        used.append((cap, c.tokens_injected, bool(recalled)))
    assert any(u > 0 for _, u, _ in used) and any(u == 0 for _, u, _ in used)   # both regimes were exercised
    assert any(r for _, _, r in used)


# ================================================================================================ C9
def approver_system(tmp_path, script, name="sys", **control):
    seed = tmp_path / "seed"
    if not seed.exists():
        seed_system(seed)
    root = tmp_path / name
    shutil.copytree(seed, root)
    swm = SWMv2.load(root, config=SWMConfig(**{**R2ISH, "control": {"policy_sources": False, "kinds": ["fact"],
                                                                     **control}}),
                     executor_llm=Script(script), is_read=WorkspaceDev.is_read)
    return swm, WorkspaceDev()


def controller_notes(rec):
    tr = json.loads(open(rec["trace_path"]).read())
    return [n["text"] for n in tr["notes"] if n["plugin"] == "controller"], tr


def test_a_promoted_overlay_fact_needs_two_distinct_episodes_and_an_error_that_names_the_field(tmp_path):
    A = [GET_MAIL, quote(15), quote(15, approver="lead"), None]
    swm, dev = approver_system(tmp_path, A + A + A + [GET_MAIL, QUOTE_NO_ACCOUNT, GET_ACCOUNTS,
                                                      quote(15, approver="lead"), None])
    served = []
    for _ in range(3):
        ns, tr = controller_notes(swm.step(dev, "quote-acme@approver"))
        served.append(any("requires the field approver" in n for n in ns))
    (eid,) = [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    assert served == [False, False, True]   # one episode stores a candidate; the second confirms; then it is served
    e = swm.repo.view.peek(eid)
    assert e.meta["control"]["applies"] == [{"pred": "failing", "arg": K_QUOTE, "gate": True, "arg2": "approver"}]
    d0 = [x for x in log_lines(swm.root) if x["type"] == "decision" and eid in by_id(x)]
    assert by_id(d0[0])[eid]["reason"] == "status:needs_2_episodes"
    # the operation fails for ANOTHER reason (account_id missing): the fact about approver is not offered
    ns, _ = controller_notes(swm.step(dev, "quote-acme@approver"))
    assert not any("requires the field approver" in n for n in ns)


def test_a_fact_that_another_workspace_contradicts_is_workspace_state_and_never_served_again(tmp_path):
    A = [GET_MAIL, quote(15), quote(15, approver="lead"), None]
    swm, dev = approver_system(tmp_path, A + A + [GET_MAIL, GET_ACCOUNTS, quote(15), None] + A)
    for _ in range(2):
        swm.step(dev, "quote-acme@approver")
    (eid,) = [i for i in swm.repo.view.ids() if i.startswith("f-online-")]
    assert swm.repo.view.peek(eid).status == "hypothesis" and not swm.repo.view.peek(eid).evidence_against
    rec = swm.step(dev, "quote-eon")     # a workspace WITHOUT the requirement: the quote succeeds without the field
    assert rec["feedback"]["score"] == 1.0
    e = swm.repo.view.peek(eid)
    assert e.status == "contradicted" and f"ws:{rec['episode']}" in e.evidence_against
    _, tr = controller_notes(rec)
    assert tr["controller"]["promotion_contradicted"][0]["entry"] == eid
    ns, _ = controller_notes(swm.step(dev, "quote-acme@approver"))   # back where it is true: still not general
    assert not any("requires the field approver" in n for n in ns)


def test_workspace_state_kinds_are_never_written_to_the_repository(tmp_path):
    swm, dev = approver_system(tmp_path, [GET_MAIL, GET_CHAT, GET_ACCOUNTS, quote(15), None])
    rec = swm.step(dev, "quote-acme@nomail")
    _, tr = controller_notes(rec)
    promo = {p["kind"]: p["promotion"] for p in tr["controller"]["promotion"]}
    assert promo["service_not_connected"] == "not_promoted:task_local"
    assert not [i for i in swm.repo.view.ids() if i.startswith("f-online-")]


# ================================================================================================ C10 / M10
def test_scrub_removes_identifier_shaped_tokens_and_keeps_slots():
    """Mutant M10."""
    out = scrub("Update the account A_1001 and message M_2001 with <account_id> for {id} (ticket 2024118877)")
    assert "A_1001" not in out and "M_2001" not in out and "2024118877" not in out
    assert "<account_id>" in out and "{id}" in out and out.count("?") == 3


def test_a_stored_item_with_an_identifier_is_rendered_without_it(tmp_path):
    """Mutant M10, end to end: an identifier that reached a stored brief does not reach the prompt."""
    st = seeded(tmp_path)
    st.entry("r-id", "rule", "Never create a discount quote for the account ZZ_7781 before reading the sales team "
             "discount policy", status="confirmed")
    c, _, _ = run(tmp_path, st.repo, sc := Script([GET_MAIL]), cfg=ControlConfig(policy_sources=False))
    assert "r-id" in c.shown and "ZZ_7781" not in system_prompt(sc)
    assert "Never create a discount quote for the account ? before" in system_prompt(sc)


def test_a_learner_entry_that_names_a_record_of_its_source_episode_is_not_shown(tmp_path):
    st = seeded(tmp_path)   # seed episode 1 is about the account "Borealis"; the running task is about "Acme"
    st.entry("r-inst", "rule", "Borealis has two similarly named accounts: create the discount quote for the gold "
             "tier account only", status="hypothesis", derived_from=["ws:seed0001"])
    st.entry("r-gen", "rule", "Never create a discount quote for an account before reading the sales team discount "
             "policy", status="hypothesis", derived_from=["ws:seed0001"])
    st.entry("r-own", "rule", "Acme has two similarly named accounts: create the discount quote for the gold tier "
             "account only", status="hypothesis", derived_from=["ws:seed0001"])
    c, ep, _ = run(tmp_path, st.repo, sc := Script([("recall", {"query": "Borealis similarly named accounts"}),
                                                    GET_MAIL]),
                   cfg=ControlConfig(policy_sources=False, max_items=4, budget_tokens=800))
    text = system_prompt(sc) + "\n".join(tool_outputs(ep))
    assert "Borealis" not in text and "r-inst" not in c.shown
    assert "r-gen" in c.shown                 # the general rule of the same source episode is served
    assert "r-own" in c.shown                 # a name the running task's own instruction holds is not a leak
    rec = by_id(decisions(tmp_path)[0])["r-inst"]
    assert rec["reason"] == "status:instance_data" and rec["leak"] == {"classes": ["instance_name"],
                                                                         "action": "not_shown"}
    assert rec["source_episodes"] == ["ws:seed0001"]
    epi = [x for x in log_lines(tmp_path) if x["type"] == "episode"][0]
    assert epi["leak_guard"]["not_shown"] == 1 and list(epi["leak_guard"]["items"]) == ["r-inst"]
    assert "Borealis" not in (tmp_path / "control" / "utilization.jsonl").read_text().replace(
        "Borealis similarly named accounts", "")   # (the executor's own recall query is logged as its query)


def test_leak_guard_classes_and_the_generalized_rendering_of_an_experience(tmp_path):
    st = seeded(tmp_path)
    from swm2.control.sources import load_raws
    raws = load_raws(tmp_path)
    g = LeakGuard(raws, TASK.instruction)
    src = ["ws:seed0001"]
    classes = lambda t, eps=src: sorted(f["class"] for f in g.findings(t, eps))  # noqa: E731
    assert classes("Create the quote for Borealis") == ["instance_name"]
    assert classes("Create the quote for Borealis", ["ws:seed0002"]) == []      # not a value of THAT source
    assert classes("Create the quote for Borealis", []) == ["instance_name"]    # no source named: every episode
    assert classes("Create the discount quote for the account. Standard Discount policy applies") == []
    assert classes("POST fakecrm/v1/quotes needs account_id and policy_message") == []   # API vocabulary
    assert classes("Create the quote for Acme") == []                           # the running task's own token
    assert classes("Cite the message M_2001 in the quote") == ["alnum_id"]
    assert classes("Cite the message M_2001 in the quote", ["ws:seed0002"]) == []
    assert classes("Write to someone@borealis.example about it") == ["email"]
    assert all(set(f) == {"class", "where"} for f in g.findings("Create the quote for Borealis", src))
    # an experience whose rendering fails is rendered from its generalized fields: operations and argument names
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:g")
    c.brief(TASK)
    plan = next(x for x in c.pool if x.id == st.plans()["mail"])
    full = plan.text(260)
    assert "<" in full and plan.meta.get("generalized_only") is None    # slots and value flow, clean
    plan.render = lambda mt: "Plan: read the policy message of Borealis, then POST fakecrm/v1/quotes"
    alt = plan.text(260)
    assert "Borealis" not in alt and alt.startswith("Plan (worked in") and "<" not in alt and "=" not in alt
    assert plan.meta["leak"]["action"] == "generalized_fields_only" and not plan.never
    # a learner entry has no generalized form: not shown
    rule = st.entry("r-x", "rule", "Borealis is the account to quote", derived_from=["ws:seed0001"])
    c2 = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:g2")
    c2.brief(TASK)
    cand = next(x for x in c2.pool if x.id == rule)
    assert cand.text(60) == "" and cand.never == "instance_data"
    # the guard can be switched off (diagnostics): the entry is rendered as stored
    c3 = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False, leak_guard=False),
                    episode="ws:g3")
    c3.brief(TASK)
    assert "Borealis" in next(x for x in c3.pool if x.id == rule).text(60)


# ================================================================================================ M5
def test_a_superseded_entry_is_never_shown(tmp_path):
    """Mutant M5."""
    from swm2.control.candidates import never_reason, repo_candidates
    st = seeded(tmp_path)
    st.entry("r-new", "rule", "Never create a discount quote for an account before reading the current sales team "
             "discount policy message", status="confirmed")
    st.entry("r-old", "rule", RULE, status="confirmed")
    live = st.repo.view.peek("r-old")
    assert never_reason(live, None, set()) == ""
    # the repository only accepts ``superseded_by`` on a retired entry; a view that still carries a superseded
    # entry with a servable status (an older store, another backend) must not serve it either
    old = Entry(id="r-old", kind="rule", status="confirmed", brief=RULE, scope=Scope(paths=[SCOPE]),
                superseded_by="r-new")
    assert never_reason(old, None, set()) == "superseded"

    class View:
        def entries(self, kinds=None):
            return [e for e in (old, st.repo.view.peek("r-new")) if kinds is None or e.kind in kinds]

    inside, _, _ = repo_candidates(View(), SCOPE, context=None, now_t=None, quarantined=set(), cfg=ControlConfig())
    assert {c.id: c.never for c in inside} == {"r-new": "", "r-old": "superseded"}
    # through the repository: superseding retires
    with st.repo.transaction("supersede", t=3, author="learner/L2") as tx:
        tx.edit("r-old", superseded_by="r-new", status="retired")
    c, ep, _ = run(tmp_path, st.repo, sc := Script([("recall", {"query": RULE}), GET_MAIL]),
                   cfg=ControlConfig(policy_sources=False, max_items=5, budget_tokens=800))
    assert "r-new" in c.shown and "r-old" not in c.shown
    assert RULE not in system_prompt(sc) + "\n".join(tool_outputs(ep))


# ================================================================================================ C11 / C12
def test_a_plan_completed_as_planned_after_a_withdrawal_is_unassessed(tmp_path):
    """C11. A withdrawn plan is never ``followed`` (later actions are not credited). When the executor nevertheless
    executes EVERY step in order WITH the plan's arguments, the episode is not evidence that the plan was ignored
    either: ``unassessed``, so its score does not raise the item's ignored reference. Completing the route without
    the plan's arguments (the pinned case of test_fallback_after_deviation_...) stays ``ignored``."""
    bad = call("POST", f"{CRM}/discounts")
    outs = {}
    for name, last in (("as_planned", quote(15, policy_message="M_2001")), ("other_args", quote(15))):
        st = seeded(tmp_path / name)
        mail = st.plans()["mail"]
        c, ep, env = run(tmp_path / name, st.repo, Script([GET_MAIL, bad, GET_ACCOUNTS, last]),
                         cfg=ControlConfig(policy_sources=False, max_items=1))
        assert env.score() == 1.0 and c.shown[mail].withdrawn["reason"] == "deviation_with_error"
        outs[name] = {o["item"]: o for o in log_lines(tmp_path / name) if o["type"] == "outcome"}[mail]
        s = UtilityStore(tmp_path / name).stats(mail)
        assert (s.followed, s.ignored, s.unassessed) == ((0, 0, 1) if name == "as_planned" else (0, 1, 0))
    assert outs["as_planned"]["outcome"] == "unassessed" and outs["as_planned"]["followed"] is None
    assert outs["as_planned"]["matched_actions"] == [0] and "neither followed nor ignored" in outs["as_planned"]["detail"]
    assert outs["other_args"]["outcome"] == "ignored" and outs["other_args"]["matched_actions"] == [0]


class SkillPlugin(BasePlugin):
    name = "skills"

    def __init__(self, tool, source):
        self.tool, self.source = tool, source

    def tools(self, task):
        return [ToolSpec(name=self.tool, description="a skill", plugin="skills", handler=self._run,
                         parameters={"type": "object", "properties": {}})]

    def _run(self, ctx, args):
        ctx.execute("api_fetch", {"method": "GET", "url": f"{CRM}/accounts"}, source=self.source)
        return ToolResult(True, "ok")


class Hinted:
    name = "skill_send"
    description = "create the discount quote for an account following the sales team discount policy"


@pytest.mark.parametrize("tool, source, outcome", [("skill_send", "skill:send", "followed"),
                                                   ("skill_send", "skill:skill_send", "followed"),
                                                   ("skill_send_long", "skill:send_long", "ignored"),
                                                   ("skill_sender", "skill:skill_sender", "ignored")])
def test_a_skill_hint_is_followed_only_when_that_very_skill_ran(tmp_path, tool, source, outcome):
    st = seeded(tmp_path)
    c = Controller(tmp_path, st.repo, SCOPE, episode="ws:sk", skill_tools=[Hinted()],
                   cfg=ControlConfig(policy_sources=False, skill_hints=True, max_items=5, budget_tokens=800),
                   env_tools=["api_fetch", "skill_send", "skill_send_long", "skill_sender"])
    run_task(Script([(tool, {}), GET_MAIL]), Workspace(), TASK, [SkillPlugin(tool, source), c], online_context=True,
             max_turns=4)
    (out,) = [o for o in c.outcomes() if o["kind"] == "skill"]
    assert out["outcome"] == outcome


# ================================================================================================ C13
def probe_task(ref):
    return Task(id="p1", instruction=INSTRUCTION.format(name="Acme"), meta={"ref": ref})


def test_a_source_of_the_same_task_ref_is_reported_and_excluded_on_a_frozen_probe(tmp_path):
    """Seed episode 4 ran the task ref ``seed-4``. A run of that ref is told so in the log; a frozen probe
    (``learn=False``) is not served the experience extracted from it, a learning step is; the option overrides."""
    st = seeded(tmp_path, mail_run(4, "Acme"))
    mail = st.plans()["mail"]
    cfg = ControlConfig(policy_sources=False)
    shown = {}
    for name, kw, c_cfg, ref in (("learning", {"learn": True}, cfg, "seed-4"),
                                 ("unknown", {}, cfg, "seed-4"),
                                 ("probe", {"learn": False}, cfg, "seed-4"),
                                 ("probe_other_ref", {"learn": False}, cfg, "seed-99"),
                                 ("probe_opt_out", {"learn": False},
                                  ControlConfig(policy_sources=False, exclude_same_task_sources=False), "seed-4"),
                                 ("learning_opt_in", {"learn": True},
                                  ControlConfig(policy_sources=False, exclude_same_task_sources=True), "seed-4")):
        root = tmp_path / name
        shutil.copytree(tmp_path / "experience", root / "experience")
        c, ep, _ = run(root, st.repo, Script([GET_MAIL]), cfg=c_cfg, episode=f"ws:{name}", task=probe_task(ref), **kw)
        rec = by_id(decisions(root)[0])[mail]
        same = ["ws:seed0004"] if ref == "seed-4" else []
        assert set(rec["source_episodes"]) == {"ws:seed0001", "ws:seed0002", "ws:seed0004"}
        assert rec["same_task_source"] == ["ws:seed0004"]   # always reported (same ref, or the very same wording)
        epi = [x for x in log_lines(root) if x["type"] == "episode"][0]["same_task_sources"]
        assert epi["ref"] == ref and epi["episodes_same_ref"] == same and mail in epi["items"]
        assert epi["episodes_same_instruction"] == ([] if same else ["ws:seed0004"])
        shown[name] = mail in c.shown
        if not shown[name]:
            assert rec["reason"] == "status:same_task_source" and mail in epi["excluded"]
            assert all(x["reason"] == "status:same_task_source" for x in decisions(root)[0]["candidates"]
                       if x["source"] == "experience" and "ws:seed0004" in x["source_episodes"])
    assert shown == {"learning": True, "unknown": True, "probe": False, "probe_other_ref": True,
                     "probe_opt_out": True, "learning_opt_in": False}


def test_matching_never_uses_the_instruction_of_an_episode_of_the_same_task_ref(tmp_path):
    st = seeded(tmp_path, mail_run(4, "Acme"))
    c = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:m", learn=True)
    c.brief(probe_task("seed-4"))
    plan = next(x for x in c.pool if x.id == st.plans()["mail"])
    assert "Borealis" in plan.search_text and "Cirrus" in plan.search_text     # the other source tasks' wording
    assert "Acme" not in plan.search_text                                       # never its own
    c2 = Controller(tmp_path, st.repo, SCOPE, cfg=ControlConfig(policy_sources=False), episode="ws:m2")
    c2.brief(probe_task("seed-77"))
    assert "Acme" in next(x for x in c2.pool if x.id == st.plans()["mail"]).search_text
    # the helper itself
    class C:  # noqa: D401
        kind, search_text = "procedure", "goal"
        meta = {"payload": {"sources": [{"episode": "a", "role": "origin", "score": 1.0},
                                        {"episode": "b", "role": "support", "score": 1.0}]}}
    x = C()
    assert add_source_instructions([x], {"a": "alpha task", "b": "bravo task"}, skip={"a"}) == 1
    assert x.search_text == "goal bravo task"


def test_an_identical_instruction_without_a_ref_is_reported(tmp_path):
    """The task ref is the criterion for exclusion; a source episode with the very same instruction is still
    named in the log when the running task carries no ref."""
    st = seeded(tmp_path, mail_run(4, "Acme"))
    c, _, _ = run(tmp_path, st.repo, Script([GET_MAIL]), cfg=ControlConfig(policy_sources=False), learn=False)
    rec = by_id(decisions(tmp_path)[0])[st.plans()["mail"]]
    assert rec["selected"] and rec["same_task_source"] == ["ws:seed0004"]
    assert c.same_task["episodes_same_instruction"] == ["ws:seed0004"] and c.same_task["excluded"] == []


# ================================================================================================ SM2-K1
def test_steps_are_keyed_with_the_maps_operation_key_and_match_its_templates():
    """The structural map names an operation by its route resolution; the controller's steps carry that id
    (``swm2.smap.routes.operation_key`` with the snapshot's routing) and a map id with ``{id}`` slots matches the
    same call keyed with less routing knowledge."""
    from swm2.smap.routes import operation_key
    url = "https://demo.docusign.test/restapi/v2.1/accounts/default/envelopes"
    args = {"method": "GET", "url": url}
    ev = ActionExecuted(action="api_fetch", args=args, ok=True, observation=json.dumps({"envelopes": []}))
    st, _ = FastLearner(TaskState(), EventBus()).step_of(ev)
    assert st.op == operation_key("api_fetch", args, None)
    template = st.op.replace("/default/", "/{id}/")
    assert template != st.op and st.is_op(template) and st.is_op(st.op) and st.is_op("api_fetch")
    assert not st.is_op(template.replace("envelopes", "templates")) and not st.is_op("")
    assert not st.is_op(template.replace("get_", "post_"))
    # a second source of the map's id (the live map plugin) is an alias of the step
    st2, _ = FastLearner(TaskState(), EventBus(), op_keyer=lambda a, kw: "get_docusign/custom/{id}").step_of(ev)
    assert st2.is_op("get_docusign/custom/{id}") and "get_docusign/custom/{id}" in st2.alt
    # a step without ids behaves as before
    s = Step(0, "api_fetch", "post_fakecrm/v1/quotes", "post_fakecrm/v1/quotes", "fakecrm", True, False)
    assert s.is_op("post_fakecrm/v1/quotes") and not s.is_op("post_fakecrm/v1/quote")


def test_an_executed_map_operation_with_an_id_slot_is_logged_as_followed(tmp_path):
    """End to end: the map knows ``get_fakecrm/v1/accounts/{id}`` (learned by a real run); the executor executes
    exactly that operation; the ``smap:`` item is ``followed`` and its ``not_done`` predicate turns."""
    one = call("GET", f"{CRM}/accounts/A_1001")
    seed = tmp_path / "seed"
    dev = WorkspaceDev()
    env_execute = Workspace.execute

    def execute(self, name, args):
        if str(args.get("url", "")).startswith(f"{CRM}/accounts/"):
            return True, json.dumps({"id": "A_1001", "name": self.name, "tier": "gold"})
        return env_execute(self, name, args)

    Workspace.execute = execute
    try:
        swm = SWMv2(seed, SWMConfig(**{k: v for k, v in R2ISH.items() if k not in ("controller", "online_context")}),
                    executor_llm=Script([GET_MAIL, GET_ACCOUNTS, one, quote(15), None,
                                         GET_MAIL, GET_ACCOUNTS, one, quote(15), None]), is_read=dev.is_read)
        for name in ("borealis", "cirrus"):
            assert swm.step(dev, f"quote-{name}")["feedback"]["score"] == 1.0
        swm.close()
        swm = SWMv2.load(seed, config=SWMConfig(**{**R2ISH, "control": {"policy_sources": False,
                                                                       "kinds": ["map_route"], "max_items": 8,
                                                                       "max_per_kind": 8, "budget_tokens": 800,
                                                                       "min_relevance": 0.0, "min_score": 0.0}}),
                         executor_llm=Script([GET_ACCOUNTS, one, None]), is_read=dev.is_read)
        rec = swm.step(dev, "quote-acme")
    finally:
        Workspace.execute = env_execute
    outs = {o["item"]: o for o in log_lines(seed) if o["type"] == "outcome"}
    op = next(i for i in outs if "accounts/{id}" in i)
    assert outs[op]["outcome"] == "followed" and outs[op]["matched_actions"] == [1], outs[op]
    assert rec["summary"]["actions"] == 2
