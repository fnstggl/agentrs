"""PC (2026-12-04): plan commitment.

Measured in live runs 1-18 (``discord-100-live-*``): the backbone writes an ordered sequence of calls per sample - its
first call is the action now, the later ones its next steps (``agent.AgentProposer.last_votes``) - but every decision
executed one call and the next decision re-deliberated from scratch. A sign-up is navigate -> fill -> fill -> click;
in run 18 the backbone wrote [fill username, fill password] in four decisions (27, 29, 33, 35) and none of them was
carried to the end: 5 account credentials were created and no sign-up form was ever submitted, and nothing was
published, sent or registered in any run. With ``plan_commitment`` the rest of the executed call's own sample is CAM's
plan: its next step is the next decision's only candidate, and the plan ends at the first step that is infeasible or
does not succeed. These tests drive the real agent (tiny backbone) through propose -> evaluate -> select ->
record_result.
"""
from __future__ import annotations

import json

from cam_live.agent import PROV_PLAN, CamLiveAgent, normalise_proposal
from cam_live.contracts import (ActionResult, Cost, Level, Limits, Modality, Observation, SimClock, TaskSpec,
                                ToolDescriptor)
from int_helpers import agent_config


def _tools(include_post: bool = True):
    obj = lambda **p: {"type": "object", "properties": p, "required": list(p)[:1]}           # noqa: E731
    out = [ToolDescriptor("api.read_page", Modality.API, "Read a page.", obj(url={"type": "string"}),
                          Level.PRIMITIVE, "http.read", "external_read", Cost(seconds=1.0)),
           ToolDescriptor("api.fill", Modality.API, "Type text into a field of the current page.",
                          obj(field={"type": "string"}, text={"type": "string"}), Level.PRIMITIVE, "browser.write",
                          "local", Cost(seconds=1.0)),
           ToolDescriptor("internal.t0", Modality.INTERNAL, "Internal tool.", obj(text={"type": "string"}),
                          Level.PRIMITIVE, "", "none", Cost(seconds=0.1))]
    if include_post:
        out.append(ToolDescriptor("api.post", Modality.API, "Submit the current form.", obj(form={"type": "string"}),
                                  Level.PRIMITIVE, "browser.write", "external_write", Cost(seconds=1.0)))
    return out


PLAN = [{"operation": "api.read_page", "arguments": {"url": "https://example.org/signup"}},
        {"operation": "api.fill", "arguments": {"field": "username", "text": "cam"}},
        {"operation": "api.fill", "arguments": {"field": "password", "text": "x"}},
        {"operation": "api.post", "arguments": {"form": "signup"}}]


def _agent(tmp_path, **kw):
    task = TaskSpec(objective_id="obj_pc", objective="Do the thing.", success={"metric": "m", "target": 1},
                    interfaces=["api", "internal"], limits=Limits(duration_s=3600.0, max_decisions=40),
                    mode="staging")
    a = dict(use_backbone=True, planner=False, proposer_max_new_tokens=8, plan_commitment=True)
    a.update(kw)
    agent = CamLiveAgent(agent_config(**a), str(tmp_path / "a"), clock=SimClock(start=1000.0), task=task)
    text = "\n".join(json.dumps(x) for x in PLAN)              # one sample: the four calls in order
    calls = []

    def generate(prompts, **gkw):
        calls.append(len(prompts))
        n = int(gkw.get("num_return_sequences", 1) or 1)
        return [[text] * n for _ in prompts]
    agent.model.generate = generate
    agent.ingest([Observation(obs_id="obs_1", ts=agent.clock.now(), kind="metric", text="nothing yet")])
    return agent, calls


def _result(agent, d, ok=True, detail=""):
    t0 = agent.clock.now()
    return ActionResult(action_id=d.chosen.action_id, status="ok" if ok else "failed",
                        failure_class="none" if ok else "wrong_site_assumption", failure_detail=detail,
                        started=t0, ended=t0 + 1.0)


def _start(agent, tools):
    """A deliberated decision that executes the sample's first call (forced: the only evaluation given)."""
    cands = agent.propose(tools, 12)
    first = [c for c in cands if c.operation == "api.read_page" and "backbone" in c.provenance.split("+")]
    assert first, [c.operation + ":" + c.provenance for c in cands]
    evals = [e for e in agent.evaluate(cands) if e.action.action_id == first[0].action_id]
    return agent.select(evals)


def test_the_rest_of_the_executed_sample_runs_as_the_next_decisions_without_redeliberation(tmp_path):
    agent, calls = _agent(tmp_path)
    tools = _tools()
    try:
        d0 = _start(agent, tools)
        assert d0.chosen.operation == "api.read_page"
        assert [s.operation for s in agent.plan["steps"]] == ["api.fill", "api.fill", "api.post"]
        assert d0.diagnostics["plan"]["committed_steps"] == ["api.fill", "api.fill", "api.post"]
        agent.record_result(d0, _result(agent, d0))
        n_gen = len(calls)
        executed = []
        for i in range(3):
            cands = agent.propose(tools, 12)
            assert len(cands) == 1 and PROV_PLAN in cands[0].provenance.split("+")   # the plan's step, alone
            assert cands[0].parent_decision_id == d0.decision_id
            d = agent.select(agent.evaluate(cands))
            assert d.chosen.action_id == cands[0].action_id and abs(d.probabilities[0] - 1.0) < 1e-9
            assert d.diagnostics["offer"]["provenance"] == [cands[0].provenance]
            executed.append((d.chosen.operation, d.chosen.arguments))
            agent.record_result(d, _result(agent, d))
        assert len(calls) == n_gen                                  # no generation for the committed steps
        assert executed == [(p["operation"], p["arguments"]) for p in PLAN[1:]]       # in the order written
        assert agent.plan is None and agent.counters["plans_completed"] == 1
        cands = agent.propose(tools, 12)                            # the plan is done: CAM deliberates again
        assert len(calls) > n_gen and len(cands) > 1
        assert all(PROV_PLAN not in c.provenance.split("+") for c in cands)
        assert "executed api.read_page, api.fill, api.fill, api.post; completed" in agent._digest_block_text()
    finally:
        agent.close()


def test_a_step_that_does_not_succeed_ends_the_plan_and_the_next_decision_deliberates(tmp_path):
    agent, calls = _agent(tmp_path)
    tools = _tools()
    try:
        d0 = _start(agent, tools)
        agent.record_result(d0, _result(agent, d0))
        d1 = agent.select(agent.evaluate(agent.propose(tools, 12)))
        assert d1.chosen.operation == "api.fill"
        agent.record_result(d1, _result(agent, d1, ok=False, detail="no field named username on this page"))
        assert agent.plan is None and agent.counters["plans_ended_early"] == 1
        block = agent._digest_block_text()                         # what was not executed, and why (data)
        assert "not executed: api.fill, api.post - api.fill ended failed (no field named username" in block
        n_gen = len(calls)
        cands = agent.propose(tools, 12)
        assert len(calls) > n_gen and all(PROV_PLAN not in c.provenance.split("+") for c in cands)
    finally:
        agent.close()


def test_a_step_that_is_not_executable_now_ends_the_plan_within_the_same_decision(tmp_path):
    agent, calls = _agent(tmp_path)
    try:
        d0 = _start(agent, _tools())
        agent.record_result(d0, _result(agent, d0))
        # the environment's structural validation refuses the next step for the interface it shows now
        agent.validate_fn = lambda a: (["ref e12 is not on the current page"] if a.operation == "api.fill" else [])
        n_gen = len(calls)
        cands = agent.propose(_tools(), 12)
        assert len(calls) > n_gen and len(cands) > 1                # deliberated in the same decision
        assert all(PROV_PLAN not in c.provenance.split("+") for c in cands)
        assert agent.plan is None and "ref e12 is not on the current page" in agent._digest_block_text()
        # a tool that is not available any more: the same
        agent.validate_fn = None
        d0 = _start(agent, _tools())
        agent.record_result(d0, _result(agent, d0))
        for _ in range(2):
            d = agent.select(agent.evaluate(agent.propose(_tools(), 12)))
            assert d.chosen.operation == "api.fill"
            agent.record_result(d, _result(agent, d))
        cands = agent.propose(_tools(include_post=False), 12)
        assert all(PROV_PLAN not in c.provenance.split("+") for c in cands) and agent.plan is None
        assert "not executed: api.post - step api.post not executable now: tool_not_available" \
            in agent._digest_block_text()
    finally:
        agent.close()


def test_a_deliberated_choice_ends_a_plan_and_off_means_no_plan(tmp_path):
    agent, _ = _agent(tmp_path, plan_max_steps=2)
    tools = _tools()
    try:
        d0 = _start(agent, tools)
        assert [s.operation for s in agent.plan["steps"]] == ["api.fill", "api.fill"]      # bounded
        agent.record_result(d0, _result(agent, d0, ok=False, detail="404"))   # the first call itself failed
        assert agent.plan is None
        assert "not executed: api.fill, api.fill - api.read_page ended failed (404)" in agent._digest_block_text()
    finally:
        agent.close()
    agent, calls = _agent(tmp_path / "off", plan_commitment=False)
    try:
        d0 = _start(agent, tools)
        assert agent.plan is None and "plan" not in d0.diagnostics
        agent.record_result(d0, _result(agent, d0))
        n_gen = len(calls)
        assert len(agent.propose(tools, 12)) > 1 and len(calls) > n_gen
    finally:
        agent.close()


def test_a_secret_reference_written_as_text_is_the_secret_argument():
    """Live run 18, decision 35: ``browser.fill`` with ``text: "secret:acct.<host>.<n>"`` would have typed the
    reference itself as the account's password."""
    t = ToolDescriptor("browser.fill", Modality.STRUCTURED_BROWSER, "Fill.", {
        "type": "object", "additionalProperties": False,
        "properties": {"ref": {"type": "string"}, "text": {"type": "string"}, "secret": {"type": "string"}}})
    notes = {}
    out = normalise_proposal({"operation": "browser.fill",
                              "arguments": {"ref": "e183", "text": " secret:acct.news.ycombinator.com.1 "}},
                             {"browser.fill": t}, notes)
    assert out["arguments"] == {"ref": "e183", "secret": "secret:acct.news.ycombinator.com.1"}
    assert notes == {"secret_ref_from_text:browser.fill": 1}
    for args in ({"ref": "e1", "text": "my secret: hunter2"}, {"ref": "e1", "text": "secret:a", "secret": "secret:b"}):
        assert normalise_proposal({"operation": "browser.fill", "arguments": dict(args)},
                                  {"browser.fill": t}, {})["arguments"] == args            # unchanged
