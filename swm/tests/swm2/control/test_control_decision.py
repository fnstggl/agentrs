"""The controller and decision-aware experiences: a conditional plan is shown in its "check first" form until the
lookup happened in the running task; then the matching branch is shown as a plan, a branch whose condition is FALSE
never is, and UNKNOWN unlocks nothing. Outcomes of a decision item are attributed to the branch that was taken."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experience"))
from ctl_helpers import Script, Store, log_lines  # noqa: E402
from dec_helpers import SCOPE, cid, episode, instruction, lookup_obs  # noqa: E402

from swm.agent import Task  # noqa: E402
from swm2.control import ControlConfig, Controller  # noqa: E402
from swm2.control.candidates import TRUE, UNKNOWN, FALSE, Pred, evaluate, repo_candidates  # noqa: E402
from swm2.control.overlay import TaskState  # noqa: E402
from swm2.envs.slb import slb_action_key, slb_is_read  # noqa: E402
from swm2.experience import all_experiences  # noqa: E402
from swm2.experience import decision as D  # noqa: E402
from swm2.runtime.loop import CONTEXT_HEADER, run_task  # noqa: E402

SC = SCOPE["slb"]
N = 77


def _tool(name, *req):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {r: {"type": "string"} for r in req}, "required": list(req)}}}


class Desk:
    """One case; ``right`` is the write that scores."""

    def __init__(self, right="escalate_case", **case):
        self.right, self.case, self.calls = right, case, []

    def tool_schemas(self):
        return [_tool("get_case_details", "case_id"), _tool("approve_case", "case_id"),
                _tool("escalate_case", "case_id"), _tool("finish")]

    def execute(self, name, args):
        self.calls.append(name)
        if name == "get_case_details":
            return True, lookup_obs(N, **self.case)
        return True, json.dumps({"decision": "recorded"}) if name != "finish" else "The episode has ended."

    def score(self):
        return 1.0 if self.right in self.calls else 0.0


LOOK = ("get_case_details", {"case_id": cid(N)})
APPROVE, ESCALATE, FINISH = ("approve_case", {"case_id": cid(N)}), ("escalate_case", {"case_id": cid(N)}), ("finish", {})
TASK = Task(id="t-dec", instruction=instruction(N))


def store(tmp_path, *eps):
    return Store(tmp_path).add(*eps)


def branches(tmp_path):
    """approve when level = low, escalate when level = high (documentation attests the enum)."""
    return store(tmp_path, episode("slb", 1, "approve", level="low", docs=True),
                 episode("slb", 2, "escalate", level="high", docs=True))


def controller(tmp_path, st, episode_id="slb:t", **cfg):
    return Controller(tmp_path, st.repo, SC, cfg=ControlConfig(policy_sources=False, **cfg), keyer=slb_action_key,
                      is_read=slb_is_read, episode=episode_id)


def ids(st):
    return {("approve" if "approve_case" in [s["key"] for s in e.payload["pattern"]] else "escalate"): e.id
            for e in all_experiences(st.repo) if e.payload["polarity"] == "positive"}


def run(c, env, steps):
    sc = Script(steps)
    ep, _ = run_task(sc, env, TASK, [c], online_context=True, max_turns=8)
    system = sc.seen[0]["messages"][0]["content"]
    notes = [m["content"].split(CONTEXT_HEADER, 1)[1] for m in ep.messages
             if m["role"] == "tool" and CONTEXT_HEADER in m["content"]]
    return system, notes


# ------------------------------------------------------------------------------------------------ (e)
def test_before_the_lookup_a_decision_group_is_one_check_first_item_never_a_plan(tmp_path):
    st = branches(tmp_path)
    c = controller(tmp_path, st)
    text = c.brief(TASK)
    assert text.count("[1]") == 1 and "[2]" not in text                         # ONE item for the group
    assert f"Check first ({D.CHECK_LINE}); look up: get_case_details (fields that mattered: level)." in text
    assert "- if level = <enum:low> -> approve_case -> finish (1/1 full score)" in text
    assert "- if level = <enum:high> -> escalate_case -> finish (1/1 full score)" in text
    assert "- otherwise decide from what the lookup shows" in text
    assert "Call mechanics (how the calls are made, not which one to make): approve_case: case_id=<id_1>" in text
    assert "Plan (" not in text and "1. " not in text
    d = c.decisions[0].record()
    assert [s["id"] for s in d["selected"]] == [c.decisions[0].selected[0].cand.id]
    assert d["selected"][0]["id"].startswith("dg:")
    why = {x["id"]: x["reason"] for x in d["candidates"]}
    assert all(why[i].startswith("applicability_unknown:decision(") for i in ids(st).values())   # plans: locked


def test_after_an_observation_matching_branch_b_only_b_is_shown_as_a_plan(tmp_path):
    st = branches(tmp_path)
    c = controller(tmp_path, st)
    env = Desk(level="high")
    system, notes = run(c, env, [LOOK, ESCALATE, FINISH])
    assert "Check first" in system and "Plan (" not in system
    assert "When level = <enum:high> (it holds here): Plan (worked in 1 full-score run" in notes[0]
    assert "1. escalate_case: case_id=<id_1" in notes[0] and not any("approve_case" in n for n in notes)
    assert all(n.startswith(" plan [") for n in notes[1:])                      # only the plan's own reminders
    c.finish(env.score(), True)
    x = ids(st)
    dec = [r for r in log_lines(tmp_path) if r["type"] == "decision"]
    after = {a["id"]: a for a in dec[1]["candidates"]}
    assert after[x["approve"]]["reason"].startswith("not_applicable:decision(") and not after[x["approve"]]["selected"]
    assert after[x["escalate"]]["selected"] and after[x["escalate"]]["triggered"]
    assert x["approve"] not in c.shown and x["escalate"] in c.shown             # branch A was never shown
    outs = {o["item"]: o for o in log_lines(tmp_path) if o["type"] == "outcome"}
    assert outs[x["escalate"]]["outcome"] == "followed"
    group = next(o for i, o in outs.items() if i.startswith("dg:"))
    assert group["outcome"] == "followed" and group["branch"] == x["escalate"]  # the lookup was made; B was taken


def test_unknown_stays_check_first_and_unlocks_no_write_step(tmp_path):
    st = branches(tmp_path)
    c = controller(tmp_path, st)
    system, notes = run(c, Desk(level="medium"), [LOOK, ESCALATE, FINISH])     # a value no earlier run saw
    assert "Check first" in system and notes == []
    assert set(c.shown) == {next(i for i in c.shown if i.startswith("dg:"))}
    for d in c.decisions[1:]:
        for s in d.scored:
            if s.cand.id in ids(st).values():
                assert s.reason.startswith(("applicability_unknown:decision(", "not_applicable:open("))
    # the predicate itself, against the task-local observations
    p = next(e.payload for e in all_experiences(st.repo) if e.id == ids(st)["approve"])
    state = TaskState(TASK.instruction)
    pred = Pred("decision", "x", True, p)
    assert evaluate(pred, state)[0] == UNKNOWN                                   # before the lookup
    state.obs.add("get_case_details", lookup_obs(N, level="medium"))
    assert evaluate(pred, state)[0] == UNKNOWN
    state.obs.add("get_case_details", lookup_obs(N, level="high"))
    assert evaluate(pred, state)[0] == UNKNOWN                                   # low|high: not a value it saw
    fresh = TaskState(TASK.instruction)
    fresh.obs.add("get_case_details", lookup_obs(N, level="low"))
    assert evaluate(pred, fresh)[0] == TRUE
    other = TaskState(TASK.instruction)
    other.obs.add("get_case_details", lookup_obs(N, level="high"))
    assert evaluate(pred, other)[0] == FALSE


def test_without_online_context_a_conditional_plan_is_only_ever_shown_check_first(tmp_path):
    st = branches(tmp_path)
    c = controller(tmp_path, st)
    sc = Script([LOOK, ESCALATE, FINISH])
    ep, _ = run_task(sc, Desk(level="high"), TASK, [c], max_turns=8)            # no decision boundary after start
    assert all("Plan (" not in m["content"] for m in ep.messages)
    assert "Check first" in sc.seen[0]["messages"][0]["content"]


def test_a_shown_branch_is_withdrawn_when_a_later_observation_makes_its_condition_false(tmp_path):
    st = branches(tmp_path)
    c = controller(tmp_path, st)

    class Changing(Desk):
        def execute(self, name, args):
            if name == "get_case_details":
                self.calls.append(name)
                return True, lookup_obs(N, level="high" if self.calls.count(name) == 1 else "low")
            return super().execute(name, args)
    env = Changing()
    run(c, env, [LOOK, LOOK, LOOK, FINISH])
    x = ids(st)
    assert c.shown[x["escalate"]].withdrawn["reason"].startswith("condition_not_true:decision(")
    assert x["approve"] not in c.shown                                          # low|high is not a value A saw


@pytest.mark.parametrize("state", ["conditional_unknown", "ambiguous"])
def test_ambiguous_and_conditional_unknown_experiences_have_no_plan_candidate(tmp_path, state):
    eps = [episode("slb", 1, "approve")] + ([episode("slb", 2, "approve", 0.0)] if state == "ambiguous" else [])
    st = store(tmp_path, *eps)
    (e,) = all_experiences(st.repo)
    assert e.payload["decision_state"] == state
    inside, _, _ = repo_candidates(st.repo.view, SC, context=None, now_t=None, quarantined=set(), cfg=ControlConfig())
    assert [(c.id, c.expect["type"]) for c in inside] == [(f"{e.id}#check", "check")]
    c = controller(tmp_path, st)
    system, notes = run(c, Desk(right="approve_case"), [LOOK, APPROVE, FINISH])
    assert "Check first" in system and "Plan (" not in system and notes == []
    assert "approve_case: case_id=<id_1>" in system                             # the mechanics still transfer
    want = "worked once; the situation it fit was not recorded" if state == "conditional_unknown" else \
        "no recorded field separates the outcomes"
    assert want in system


def test_an_unconditional_experience_is_still_a_plan(tmp_path):
    st = store(tmp_path, episode("slb", 1, "approve"), episode("slb", 2, "approve"))
    c = controller(tmp_path, st)
    text = c.brief(TASK)
    assert "Plan (worked in 2 full-score runs" in text and "Check first" not in text


# ------------------------------------------------------------------------------------------------ utility
def test_followed_and_failed_outcomes_go_to_the_branch_that_was_taken_and_feed_the_review_flag(tmp_path):
    st = store(tmp_path, episode("slb", 1, "approve"), episode("slb", 2, "approve", 0.0),
               episode("slb", 3, "escalate"))                                   # an ambiguous group of two
    x = ids(st)
    for k in range(5):
        c = controller(tmp_path, st, episode_id=f"slb:u{k}", learn_utility=True)
        env = Desk(right="escalate_case")
        system, _ = run(c, env, [LOOK, APPROVE, FINISH])                        # takes alternative A; it scores 0
        assert "Check first" in system
        fin = c.finish(env.score(), False)
        assert fin["utility_update"]["applied"]
    u = c.utility
    a = u.stats(x["approve"])
    assert (a.shown, a.followed, a.followed_sum) == (5, 5, 0.0)                 # attributed to branch A ...
    assert u.stats(x["escalate"]).shown == 0                                    # ... not to B
    assert all(not i.startswith("dg:") for i in u.items())                      # ... and not to the group item
    assert u.flagged(x["approve"]) and not u.flagged(x["escalate"])             # the existing quarantine review
    outs = [o for o in log_lines(tmp_path) if o["type"] == "outcome"]
    assert all(o["branch"] == x["approve"] and o["item"].startswith("dg:") for o in outs)


# ------------------------------------------------------------------------------------------------ dev runner rows
def test_dev_rows_count_followed_items_from_the_outcome_records_and_the_utilization_report(tmp_path, capsys):
    import gzip
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "swm3"))
    import dev as swm3dev
    st = branches(tmp_path / "sys")
    out = tmp_path / "out"
    for k, (level, steps, right) in enumerate([("high", [LOOK, ESCALATE, FINISH], "escalate_case"),
                                               ("high", [LOOK, APPROVE, FINISH], "escalate_case"),
                                               ("medium", [APPROVE, FINISH], "approve_case")]):
        c = controller(tmp_path / "sys", st, episode_id=f"slb:p{k}")
        env = Desk(right=right, level=level)
        run(c, env, steps)
        c.finish(env.score(), env.score() >= 1.0)
        ctl = [r for r in log_lines(tmp_path / "sys") if r.get("episode") == f"slb:p{k}"]
        # the old row read ``followed`` from the decision records' ``selected`` items, where it never is
        assert sum(1 for d in ctl for it in (d.get("selected") or []) if it.get("followed") is True) == 0
        want = {"followed": sum(o["outcome"] == "followed" for o in ctl if o["type"] == "outcome"),
                "ignored": sum(o["outcome"] == "ignored" for o in ctl if o["type"] == "outcome"), "unassessed": 0}
        assert swm3dev.follow_counts(ctl) == want and (want["followed"] > 0) == (k < 2)
        (out / "traces" / "R2").mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "traces" / "R2" / f"r1_task{k}.json.gz", "wt") as f:
            json.dump({"trace": {"feedback": {"score": env.score()}}, "control": ctl}, f)
    (out / "traces" / "R0").mkdir(parents=True)
    with gzip.open(out / "traces" / "R0" / "r1_task0.json.gz", "wt") as f:
        json.dump({"trace": {"feedback": {"score": 1.0}}, "control": []}, f)
    assert swm3dev.main(["utilization", "--out", str(out)]) == 0
    rep = json.loads((out / "utilization.json").read_text())
    assert "OBSERVATIONAL" in rep["basis"] and json.loads(capsys.readouterr().out) == rep
    r2 = rep["per_arm"]["R2"]
    assert r2["episodes"] == 3 and r2["shown_by_kind"]["procedure"]["shown"] == r2["items_shown"] == 5
    assert (r2["followed"], r2["ignored"], r2["unassessed"]) == (3, 2, 0)   # group item x3, shown branch plan x2
    assert r2["episodes_any_item_followed"] == {"n": 2, "mean_score": 0.5}
    assert r2["episodes_items_shown_none_followed"] == {"n": 1, "mean_score": 1.0}
    assert rep["per_arm"]["R0"]["episodes_nothing_shown"] == {"n": 1, "mean_score": 1.0}


def test_a_single_experiences_check_item_shares_the_utility_record_of_its_experience(tmp_path):
    st = store(tmp_path, episode("slb", 1, "approve"), episode("slb", 2, "approve", 0.0))   # ambiguous, no group
    (e,) = all_experiences(st.repo)
    for k in range(5):
        c = controller(tmp_path, st, episode_id=f"slb:s{k}", learn_utility=True)
        env = Desk(right="escalate_case")
        run(c, env, [LOOK, APPROVE, FINISH])
        assert set(c.shown) == {f"{e.id}#check"}
        c.finish(env.score(), False)
    u = c.utility
    assert u.stats(e.id).followed == 5 and u.flagged(e.id) and f"{e.id}#check" not in u.items()
    c = controller(tmp_path, st, episode_id="slb:after")
    c.brief(TASK)
    (s,) = [x for x in c.decisions[0].scored if x.cand.id == f"{e.id}#check"]
    assert s.utility_stats["quarantine_review"] is True and s.utility_stats["followed"] == 5
    assert s.components["risk"] >= 1.0                                           # the full risk penalty applies


# ------------------------------------------------------------------------------------------------ gates, preamble
def _gated_rule(st, id, brief):
    from swm2.knowledge import Entry, Scope
    with st.repo.transaction(f"add {id}", t=1, author="learner/L2") as tx:
        tx.add(Entry(id=id, kind="rule", status="confirmed", brief=brief, scope=Scope(paths=[SC]),
                     meta={"control": {"applies": [{"pred": "not_done", "arg": "approve_case", "gate": True}]}}))


def test_a_satisfied_gate_is_necessary_not_sufficient_for_stored_knowledge(tmp_path):
    st = store(tmp_path, episode("slb", 1, "approve"), episode("slb", 2, "approve"))
    _gated_rule(st, "r-irrelevant", "Never archive quarterly spreadsheets before the auditors signed the ledger")
    _gated_rule(st, "r-relevant", "Never settle the open request on a case before the customer was looked up")
    c = controller(tmp_path, st)
    c.brief(TASK)
    by = {s.cand.id: s for s in c.decisions[0].scored}
    assert by["r-irrelevant"].triggered and by["r-irrelevant"].reason == "irrelevant"   # its gate holds; no relevance
    assert by["r-relevant"].triggered and by["r-relevant"].reason == "selected"
    assert 0 < by["r-relevant"].relevance < 1.0                                  # lexical, not "its trigger fired"
    old = controller(tmp_path, st, episode_id="slb:old", gate_is_relevance=True)
    old.brief(TASK)
    by = {s.cand.id: s for s in old.decisions[0].scored}
    assert by["r-irrelevant"].relevance == 1.0 and by["r-irrelevant"].reason != "irrelevant"   # the old behaviour
    assert ControlConfig().gate_is_relevance is False


def test_the_service_match_alone_does_not_clear_the_relevance_floor():
    from swm2.control.candidates import Candidate, LexIndex
    from swm2.control.select import decide
    cfg = ControlConfig()
    weak = Candidate(id="weak", kind="fact", source="knowledge", scope="", render=lambda mt: "x", confidence=0.9,
                     search_text="desk", status="confirmed", services=("desk",), relevance_hint=cfg.min_relevance / 2)
    good = Candidate(id="good", kind="fact", source="knowledge", scope="", render=lambda mt: "x", confidence=0.9,
                     search_text="desk", status="confirmed", services=("desk",), relevance_hint=cfg.min_relevance * 2)
    state = TaskState("use the desk")
    d = decide([weak, good], LexIndex([weak, good]), state, cfg, known_services={"desk"})
    by = {s.cand.id: s for s in d.scored}
    assert by["weak"].structural == 1.0 and by["weak"].relevance > cfg.min_relevance     # 0.25 from the service ...
    assert by["weak"].reason == "below_relevance_floor"                                  # ... is not enough
    assert by["good"].reason != "below_relevance_floor"


def test_a_pitfall_and_an_overlay_fact_keep_the_trigger_behaviour():
    from swm2.control.candidates import Candidate, LexIndex
    from swm2.control.select import decide
    cfg = ControlConfig()
    def cand(id, kind, source):
        return Candidate(id=id, kind=kind, source=source, scope="", render=lambda mt: "x", confidence=0.9,
                         search_text="zzz", status="confirmed", applies=[Pred("no_write_yet", None, True)])
    cs = [cand("pf", "pitfall", "experience"), cand("ov", "fact", "overlay"), cand("kn", "fact", "knowledge")]
    d = decide(cs, LexIndex(cs), TaskState("settle the case"), cfg)
    by = {s.cand.id: s for s in d.scored}
    assert by["pf"].relevance == by["ov"].relevance == 1.0 and by["kn"].reason == "irrelevant"


def test_the_task_start_preamble_is_read_from_principles_md_within_its_token_limit(tmp_path):
    from swm2.knowledge.schema import approx_tokens
    st = branches(tmp_path)
    (tmp_path / "control").mkdir(exist_ok=True)
    lines = ["Principles:", "- Look the record up before any write.", "- " + "Never guess an identifier. " * 40]
    (tmp_path / "control" / "principles.md").write_text("\n".join(lines))
    c = controller(tmp_path, st)                                                # default: no preamble
    assert "Principles:" not in c.brief(TASK) and "preamble_tokens" not in c.trace
    c = controller(tmp_path, st, episode_id="slb:pre", preamble_tokens=40)
    text = c.brief(TASK)
    assert text.startswith("Principles:\n- Look the record up before any write.\n\n=== Selected from earlier runs")
    assert "Never guess" not in text                                            # whole lines only, within the limit
    assert c.trace["preamble_tokens"] == approx_tokens("\n".join(lines[:2])) <= 40
    assert c.tokens_injected >= c.trace["preamble_tokens"] + c.decisions[0].tokens
    empty = Store(tmp_path / "empty")
    (tmp_path / "empty" / "control").mkdir(parents=True, exist_ok=True)
    (tmp_path / "empty" / "control" / "principles.md").write_text("\n".join(lines))
    c = controller(tmp_path / "empty", empty, preamble_tokens=40)               # nothing selected: preamble alone
    assert c.brief(TASK) == "\n".join(lines[:2])
    c = controller(tmp_path / "empty", empty, episode_id="slb:off", preamble_tokens=40, serve=False)
    assert c.brief(TASK) == ""                                                  # retrieval disabled: nothing at all
    c = controller(tmp_path / "none", Store(tmp_path / "none"), preamble_tokens=40)
    assert c.brief(TASK) == ""                                                  # no file: nothing


def test_a_check_first_item_is_followed_when_its_first_and_half_of_its_lookups_were_made(tmp_path):
    st = store(tmp_path, episode("slb", 1, "approve", account=True))            # lookups: case, then account
    (e,) = all_experiences(st.repo)
    c = controller(tmp_path, st)
    env = Desk(right="approve_case")
    run(c, env, [LOOK, APPROVE, FINISH])                                        # this request needs no account lookup
    c.finish(env.score(), True)
    (o,) = [x for x in log_lines(tmp_path) if x["type"] == "outcome"]
    assert o["item"] == f"{e.id}#check" and o["outcome"] == "followed" and o["detail"].startswith("1/2 lookups")
    c2 = controller(tmp_path, st, episode_id="slb:none")
    env = Desk(right="approve_case")
    run(c2, env, [APPROVE, FINISH])                                             # no lookup at all: ignored
    c2.finish(env.score(), True)
    assert [x["outcome"] for x in log_lines(tmp_path) if x["type"] == "outcome" and x["episode"] == "slb:none"] == \
        ["ignored"]
