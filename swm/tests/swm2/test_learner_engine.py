"""Learning engines E1/E2 over learner tools (scripted LLM, no network)."""
import json

from swm.llm import ChatResult, Usage
from swm2.learner import AgentEngine, LearnBudget, LearnSession, SingleCallEngine
from swm2.runtime import ToolResult, ToolSpec


def _tools(store):
    def write(s, a):
        store[a["id"]] = a["text"]
        return ToolResult(True, f"wrote {a['id']}")

    def read(s, a):
        return ToolResult(a["id"] in store, store.get(a["id"], "missing"))
    obj = {"type": "object", "properties": {"id": {"type": "string"}, "text": {"type": "string"}}}
    return [ToolSpec("write", "write an entry", obj, write), ToolSpec("read", "read an entry", obj, read)]


class LLM:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    def chat(self, messages, *, purpose, tools=None, max_tokens=0, json_mode=False, meta=None, **kw):
        self.calls += 1
        t = self.turns.pop(0)
        u = Usage(prompt_tokens=5, completion_tokens=1, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": f"x{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
               for i, (n, a) in enumerate(t)]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


def test_single_call_engine_executes_plan_in_order():
    store = {}
    llm = LLM([json.dumps({"calls": [{"tool": "write", "args": {"id": "r1", "text": "x"}},
                                     {"tool": "nope", "args": {}}], "summary": "s"})])
    rep = SingleCallEngine(llm).learn(LearnSession("L2", "m", _tools(store), LearnBudget()), "learn")
    assert store == {"r1": "x"} and rep.tool_calls == 2 and rep.ok_calls == 1 and rep.final == "s"


def test_agent_engine_reads_back_and_respects_budget():
    store = {}
    llm = LLM([[("write", {"id": "r1", "text": "x"})], [("read", {"id": "r1"})], "finished"])
    rep = AgentEngine(llm).learn(LearnSession("L2", "m", _tools(store), LearnBudget()), "learn")
    assert rep.stopped == "final" and rep.turns == 3 and rep.ok_calls == 2
    assert rep.log[1]["result"] == "x"
    llm = LLM([[("write", {"id": f"r{i}", "text": "x"}) for i in range(5)], "unused"])
    rep = AgentEngine(llm).learn(LearnSession("L2", "m", _tools({}), LearnBudget(max_tool_calls=3)), "learn")
    assert rep.stopped == "tool_budget" and rep.ok_calls == 3 and rep.tool_calls == 5
