"""``swm2.envs.slb``: hold-out refusal, what crosses to the system, the official acting protocol under our loop."""
from __future__ import annotations

import json
import sys
from typing import Any

import pytest

pytest.importorskip("servelearnbench")

from swm.llm import ChatResult, Usage
from swm2.envs.slb import (DEV_SCENARIOS, RESERVED_SCENARIOS, ReservedScenarioError, SLBDev, check_scenario,
                           slb_is_read)
from swm2.runtime.loop import run_task


@pytest.mark.parametrize("scenario", list(RESERVED_SCENARIOS) + ["pitch_l9", "nonsense"])
def test_reserved_scenarios_are_refused_before_anything_is_imported(scenario):
    with pytest.raises(ReservedScenarioError):
        SLBDev(scenario)
    with pytest.raises(ReservedScenarioError):
        check_scenario(scenario)
    for mod in ("servelearnbench.domains.banking.l3", "servelearnbench.domains.retail.l2",
                "servelearnbench.domains.retail.l3", "servelearnbench.domains.pitch.world"):
        assert not any(m == mod or m.startswith(mod + ".") for m in sys.modules), mod
    assert set(DEV_SCENARIOS) == {"banking_l1", "banking_l2", "retail_l1"}


def test_stream_shape_and_opaque_refs(dev):
    assert dev.n_windows == 4
    assert [len(dev.serving_refs(w)) for w in range(4)] == [84, 84, 84, 84]
    assert [len(dev.test_refs(w)) for w in range(4)] == [41, 47, 42, 48]
    assert dev.serving_refs()[0] == "s0001" and dev.test_refs(1)[0] == "w1t000"
    env, task = dev.make("s0001")
    assert task.id == "s0001" and task.instruction.startswith("Current timestamp: 1\n\n")
    assert set(task.meta) == {"ref", "t", "system"} and task.meta["t"] == 1
    assert task.meta["system"] == dev.system_prompt
    _, t2 = dev.make("w0t000")
    assert t2.instruction.startswith("Current timestamp: 84\n\n")  # a test task carries its window's end position
    names = [s["function"]["name"] for s in env.tool_schemas()]
    assert names[-1] == "finish" and "approve_case" in names
    assert slb_is_read("get_case_details") and slb_is_read("read_docs")
    assert not slb_is_read("approve_case") and not slb_is_read("finish")
    assert dev.scope(task) == "slb/banking" and dev.action_key("approve_case", {"case_id": "x"})[0] == "approve_case"
    assert dev.eval_meta("w0t000")["phase"] == "test" and dev.eval_meta("s0001")["category"] in ("hidden",
                                                                                                "fully_specified")


def test_finish_contract_feedback_and_tool_budget(dev):
    env, task = dev.make("s0001")
    ok, obs = env.execute("finish", {"answer": 1})          # banking finish takes no arguments
    assert not ok and obs.startswith("not executed") and not env.finished
    ok, obs = env.execute("no_such_tool", {})
    assert not ok and "unknown tool" in obs
    ok, obs = env.execute("get_case_details", {"case_id": "NOPE-1"})
    assert not ok and obs.startswith("Error")
    for _ in range(60):
        ok, obs = env.execute("get_case_details", {"case_id": "NOPE-1"})
    assert "budget (50) exhausted" in obs                   # upstream Env enforces the 50-call budget
    ok, obs = env.execute("finish", {})
    assert ok and json.loads(obs) == {"accepted": True} and env.finished
    ok, obs = env.execute("approve_case", {"case_id": "x"})
    assert not ok and "already ended" in obs
    fb = dev.evaluate("s0001", env)
    assert fb.text in ("Score: 0/100.", "Score: 100/100.") and fb.score in (0.0, 1.0)
    assert fb.success == (fb.score == 1.0)
    assert dev.record("s0001", env, fb.score).endswith(fb.text)


def _res(calls: list[tuple[str, dict[str, Any]]], text: str = "") -> ChatResult:
    tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
           for i, (n, a) in enumerate(calls)]
    return ChatResult(text, "", Usage(prompt_tokens=10, completion_tokens=2, calls=1),
                      {"choices": [{"message": {"content": text}}]}, tcs)


class Script:
    def __init__(self, turns: list[Any]) -> None:
        self.turns, self.n, self.messages = turns, 0, []

    def chat(self, messages, **kw):
        self.messages = [dict(m) for m in messages]
        self.n += 1
        return self.turns[self.n - 1] if self.n <= len(self.turns) else _res([], "extra call")


def test_official_turn_rules_under_our_loop(dev):
    """Several environment calls in one turn execute nothing; a turn without a call gets the corrective message;
    after an accepted finish no further model call is made."""
    env, task = dev.make("s0002")
    ident = task.instruction.split("\n\n", 1)[1]
    case = next(tok.strip(",.") for tok in ident.split() if tok[:4] in ("TXN-", "LIM-", "TRF-"))
    script = Script([
        _res([("get_case_details", {"case_id": case}), ("approve_case", {"case_id": case})]),   # refused: 2 calls
        _res([], "thinking aloud, no call"),                                                     # nudged
        _res([("get_case_details", {"case_id": case})]),
        _res([("approve_case", {"case_id": case})]),
        _res([("finish", {})])])
    llm = dev.executor(script)
    ep, _ = run_task(llm, env, task, [], env_name=dev.name, max_turns=100, max_actions=None, obs_limit=dev.obs_limit)
    acts = [(t.action, t.ok) for t in ep.transitions]
    assert acts == [("get_case_details", False), ("approve_case", False), ("get_case_details", True),
                    ("approve_case", True), ("finish", True)]
    assert "only ONE call per turn" in ep.transitions[0].observation
    assert script.n == 5 and ep.stopped == "final" and env.finished and env.nudges == 1
    assert any(m["role"] == "user" and m["content"].startswith("No tool call was received")
               for m in script.messages)
    assert ep.usage.calls == 5                                # the nudged call is booked, the closing turn is free
    assert [s["kind"] for s in env.trace] == ["invalid", "invalid", "invalid", "tool", "tool", "finish"]


def test_unfinished_episode_scores_zero_after_the_nudge_limit(dev):
    env, task = dev.make("s0003")
    script = Script([_res([], "no call")] * 10)
    ep, _ = run_task(dev.executor(script, max_nudges=2), env, task, [], env_name=dev.name, max_turns=100)
    assert script.n == 3 and env.nudges == 2 and not env.finished and ep.stopped == "final"
    assert dev.evaluate("s0003", env).score == 0.0
