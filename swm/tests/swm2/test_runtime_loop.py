"""Runtime loop: dispatch, transition log, in-task notes, System-1 accounting (no network)."""
import json

import pytest

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.runtime import BasePlugin, ToolResult, ToolSpec, run_task


class ToyEnv:
    """A counter store: get(key) / put(key, value); put on a locked key fails."""

    def __init__(self):
        self.d = {"a": 1}
        self.locked = {"z"}

    def tool_schemas(self):
        mk = lambda n, props: {"type": "function", "function": {"name": n, "description": n, "parameters": {
            "type": "object", "properties": props}}}
        return [mk("get", {"key": {"type": "string"}}), mk("put", {"key": {"type": "string"}, "value": {"type": "integer"}})]

    def execute(self, name, args):
        if name == "get":
            return (args["key"] in self.d), json.dumps({"value": self.d.get(args["key"])})
        if name == "put":
            if args["key"] in self.locked:
                return False, "error: key is locked"
            self.d[args["key"]] = args["value"]
            return True, "ok"
        return False, f"unknown action {name}"


class ScriptedLLM:
    """Returns a fixed list of turns; each turn is a list of (tool, args) or a final string."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        self.seen.append([m.copy() for m in messages])
        t = self.turns.pop(0)
        u = Usage(prompt_tokens=10, completion_tokens=2, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
               for i, (n, a) in enumerate(t)]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


class Recorder(BasePlugin):
    name = "rec"

    def __init__(self):
        self.before, self.after, self.ended = [], [], []

    def brief(self, task):
        return "BRIEF-TEXT"

    def before_action(self, ctx, action, args):
        self.before.append(action)

    def after_action(self, ctx, tr):
        self.after.append((tr.action, tr.ok, tr.source))
        if not tr.ok:
            return f"{tr.action} failed; the key may be locked"
        return None

    def on_task_end(self, ctx, ep):
        self.ended.append(ep.task.id)


class SkillPlugin(BasePlugin):
    name = "skills"

    def tools(self, task):
        def copy_key(ctx, args):
            ok, obs = ctx.execute("get", {"key": args["src"]}, source="skill:copy_key")
            if not ok:
                return ToolResult(False, "source missing")
            v = json.loads(obs)["value"]
            ok, obs = ctx.execute("put", {"key": args["dst"], "value": v}, source="skill:copy_key")
            return ToolResult(ok, obs)
        return [ToolSpec("skill_copy_key", "copy a key", {"type": "object", "properties": {}}, copy_key)]


def test_loop_records_transitions_notes_and_sources():
    env, rec = ToyEnv(), Recorder()
    llm = ScriptedLLM([[("get", {"key": "a"})], [("put", {"key": "z", "value": 3})],
                       [("skill_copy_key", {"src": "a", "dst": "b"})], "done"])
    ep, ctx = run_task(llm, env, Task("t1", "copy a to b"), [rec, SkillPlugin()], env_name="toy")
    assert ep.stopped == "final" and ep.final == "done" and ep.n_turns == 4
    assert [t.action for t in ep.transitions] == ["get", "put", "get", "put"]
    assert ep.actions_by_source() == {"llm": 2, "skill": 2}
    assert rec.before == ["get", "put", "get", "put"]
    assert rec.after[1] == ("put", False, "llm")
    # the in-task note follows the failed action and reaches the executor in the next observation
    assert len(ep.notes) == 1 and ep.notes[0].step == 1
    tool_msgs = [m for m in llm.seen[2] if m["role"] == "tool"]
    assert "[note from your world model] put failed" in tool_msgs[-1]["content"]
    assert "BRIEF-TEXT" in llm.seen[0][0]["content"]
    assert env.d["b"] == 1 and rec.ended == ["t1"]
    assert ep.summary()["plugin_tool_calls"] == 1
    assert ep.usage.calls == 4


def test_plugin_tool_may_not_shadow_env_action():
    class Bad(BasePlugin):
        name = "bad"

        def tools(self, task):
            return [ToolSpec("get", "x", {"type": "object", "properties": {}}, lambda c, a: ToolResult(True, ""))]
    with pytest.raises(ValueError):
        run_task(ScriptedLLM(["x"]), ToyEnv(), Task("t", "x"), [Bad()])


def test_action_budget_and_bad_json_and_plugin_exception():
    class Boom(BasePlugin):
        name = "boom"

        def tools(self, task):
            def h(ctx, a):
                raise RuntimeError("kaput")
            return [ToolSpec("boom", "x", {"type": "object", "properties": {}}, h)]
    llm = ScriptedLLM([[("get", {"key": "a"}), ("get", {"key": "a"})], [("boom", {})], "end"])
    llm.turns[1] = [("boom", {})]
    ep, ctx = run_task(llm, ToyEnv(), Task("t", "x"), [Boom()], max_actions=1)
    assert len(ep.transitions) == 1  # the second get hit the budget and was not executed
    assert any(e["kind"] == "tool_exception" for e in ep.events)
    assert ep.stopped == "final"
