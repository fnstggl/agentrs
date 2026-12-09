"""Harness + learner wiring test with a scripted fake LLM (no API spend)."""
import json
from swm.agent import Task
from swm.harness import Condition, Run
from swm.learner import Outcome
from swm.llm import ChatResult, Usage


class FakeLLM:
    alias = "fake"
    provider = "fake"

    def __init__(self):
        self.n = 0

    def chat(self, messages, *, purpose, tools=None, **kw):
        self.n += 1
        u = Usage(10, 0, 5, 0, 0.0001, 1, 0.0)
        if purpose == "act":
            if messages[-1]["role"] == "user":
                tc = [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{\"x\": \"1\"}"}}]
                raw = {"choices": [{"message": {"content": "", "tool_calls": tc}}]}
                return ChatResult("", "", u, raw, tc)
            raw = {"choices": [{"message": {"content": "done"}}]}
            return ChatResult("done", "", u, raw, [])
        if purpose == "learn_rules":
            txt = json.dumps({"analysis": "a", "edits": [{"op": "add", "kind": "policy", "statement": "always ping",
                                                           "when": "any task", "then": "call ping"}]})
        elif purpose == "learn_map":
            txt = json.dumps({"entries": [{"action": "ping", "summary": "pings", "errors": []}]})
        elif purpose == "learn_skills":
            txt = json.dumps({"skills": []})
        else:
            txt = "- note"
        return ChatResult(txt, "", u, {"choices": [{"message": {"content": txt}}]}, [])


class Env:
    def tool_schemas(self):
        return [{"type": "function", "function": {"name": "ping", "description": "ping",
                 "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}]

    def execute(self, name, args):
        return True, "pong"


class Adapter:
    name = "fake"

    def make(self, ref):
        return Env(), Task(id=f"t{ref}", instruction="do the thing")

    def evaluate(self, ref, env, ep):
        return Outcome(success=ep.n_reasoned_actions > 0, score=1.0)

    def feedback(self, ref, outcome):
        return outcome

    def action_descriptions(self):
        return {"ping": "ping"}


def test_run_swm_and_notes(tmp_path):
    for mem in ("swm", "notes", "rag", "none", "notes_skills"):
        llm = FakeLLM()
        run = Run(f"t_{mem}", Adapter(), Condition(mem, mem), llm, llm, out_root=tmp_path, workers=2)
        out = run.run([1, 2, 3], [10, 11], checkpoints=[0, 2, 3])
        assert [c["ckpt"] for c in out] == [0, 2, 3]
        assert all(c["success"] == 1.0 for c in out)
        rows = [json.loads(l) for l in (tmp_path / f"t_{mem}" / "episodes.jsonl").read_text().splitlines()]
        assert sum(r["phase"] == "learn" for r in rows) == 3
        assert sum(r["phase"] == "test" for r in rows) == 6
    swm_json = json.loads((tmp_path / "t_swm" / "memory" / "final" / "swm.json").read_text())
    assert any(r["statement"] == "always ping" for r in swm_json["rules"].values())
