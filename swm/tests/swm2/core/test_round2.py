"""Round 2 (ARCHITECTURE_V2 §14): executor protocol R2.0, learned procedures R2.1, L1 gate R2.5, task flags R2.6.
Fake LLMs only, no network."""
import json
import re
from pathlib import Path

import pytest

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
from swm2.envs.ab import AB_PROTOCOL, AB_UNSATISFIABLE_DEV_TASKS, ABDev, ab_task_flags
from swm2.envs.toy import ToyShopDev
from swm2.learner.levels import InTaskLearner, diagnostic_only, error_states_cause
from swm2.learner.procedure_tools import procedure_tools
from swm2.learner.tools import LearnContext
from swm2.runtime import budget_line, run_task
from swm2.runtime.procedures import (DSLError, Procedure, ProcedurePlugin, compile_expr, evaluate,
                                     instruction_values)

SRC = Path(__file__).resolve().parents[3] / "src"


class KV:
    def __init__(self):
        self.d = {"a": 1}

    def tool_schemas(self):
        mk = lambda n: {"type": "function", "function": {"name": n, "description": n,  # noqa: E731
                                                         "parameters": {"type": "object", "properties": {}}}}
        return [mk("get"), mk("put")]

    def execute(self, name, args):
        if name == "get":
            return True, json.dumps({"value": self.d.get(args.get("key"))})
        self.d[args["key"]] = args.get("value")
        return True, "ok"


class Script:
    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        self.seen.append([dict(m) for m in messages])
        t = self.turns.pop(0) if self.turns else "done"
        u = Usage(prompt_tokens=10, completion_tokens=2, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
               for i, (n, a) in enumerate(t)]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


# ------------------------------------------------------------------------------------------------ R2.0
def test_budget_counts_responses_runs_parallel_calls_and_skips_the_last_turn():
    llm = Script([[("get", {"key": "a"})] * 3, [("put", {"key": "b", "value": 1})]])
    ep, ctx = run_task(llm, KV(), Task(id="t", instruction="x"), [], max_turns=2, max_actions=None,
                       execute_final_turn=False, show_budget=True)
    assert len(ep.transitions) == 3  # three parallel calls in one turn, all executed, one turn used
    assert ep.stopped == "max_turns" and ep.n_turns == 2  # the second (last) response's call was not executed
    tool_msgs = [m for m in llm.seen[-1] if m["role"] == "tool"]
    assert len(tool_msgs) == 3 and all(m["content"].endswith(budget_line(
        1, 2, 3 if i == 2 else i + 1, None, final_turn_executes=False)) for i, m in enumerate(tool_msgs))
    assert "1 of 2 turns left" in tool_msgs[0]["content"] and "no action cap" in tool_msgs[0]["content"]
    assert any(e["kind"] == "final_turn_calls_not_executed" for e in ctx.events)
    # the old behaviour stays available: last turn executed, action cap enforced, no budget line
    llm = Script([[("get", {"key": "a"})] * 3, [("put", {"key": "b", "value": 1})]])
    ep, _ = run_task(llm, KV(), Task(id="t", instruction="x"), [], max_turns=2, max_actions=2)
    assert len(ep.transitions) == 2 and "[budget]" not in json.dumps(llm.seen)


def test_protocol_resolution():
    assert AB_PROTOCOL["max_turns"] == 50 and ABDev.protocol is AB_PROTOCOL
    p = SWMConfig().protocol(ABDev)
    assert (p["max_turns"], p["max_actions"], p["execute_final_turn"], p["show_budget"]) == (50, 0, False, True)
    p = SWMConfig(max_turns=20, max_actions=40).protocol(ABDev)
    assert (p["max_turns"], p["max_actions"], p["source"]) == (20, 40, "config")
    assert SWMConfig().protocol(None)["max_turns"] == 30 and SWMConfig().protocol(None)["execute_final_turn"]


def test_flags_never_exclude():
    assert len(AB_UNSATISFIABLE_DEV_TASKS) == 4
    assert ab_task_flags("sales.champion_change_alert") == ["unsatisfiable_slack_channel_check"]
    assert ab_task_flags("sales.some_other_task") == []


# ------------------------------------------------------------------------------------------------ R2.1 DSL
def test_dsl_is_a_whitelist():
    e = compile_expr("budget_used >= 0.5 and writes == 0 or not last_ok")
    assert evaluate(e, {"budget_used": 0.6, "writes": 0, "last_ok": 1})
    assert compile_expr("0 < reads - writes <= 10").names == {"reads", "writes"}
    for bad in ('__import__("os")', "().__class__", "reads[0]", '"x" == "x"', "lambda: 1", "reads ** 9",
                "nope > 1", "w_writes > 0", "x if reads else 1", "[reads]", "reads.real", "a" * 400):
        with pytest.raises(DSLError):
            compile_expr(bad)
    assert compile_expr("w_writes >= 1", window=True).names == {"w_writes"}


def test_instruction_values():
    v = instruction_values('Send "Q3 Renewal" to ana@x.com on 2026-12-11 for $1,200.50 (15%), ref 7; '
                           "see https://a.b/c, the customer's file.")
    assert v == ["Q3 Renewal", "ana@x.com", "https://a.b/c", "2026-12-11", "$1,200.50", "15%"]


def test_procedure_fires_once_injects_the_learned_text_and_logs_compliance():
    proc = Procedure.from_entry("p-write-after-two-reads", "After two reads with no write, write what you have.",
                                {"trigger": "reads >= 2 and writes == 0", "expect": "w_writes >= 1", "k": 1})
    tr: dict = {}
    plug = ProcedurePlugin([proc], is_write=lambda n, a: n == "put", instruction='set "key b" to 12', trace=tr)
    llm = Script([[("get", {"key": "a"})], [("get", {"key": "a"})], [("put", {"key": "b", "value": 1})],
                  [("get", {"key": "a"})], [("get", {"key": "a"})], "done"])
    ep, _ = run_task(llm, KV(), Task(id="t", instruction='set "b" to 1'), [plug], max_turns=10)
    tool_msgs = [m["content"] for m in llm.seen[-1] if m["role"] == "tool"]
    hits = [i for i, c in enumerate(tool_msgs) if "Learned procedure [p-write-after-two-reads]" in c]
    assert hits == [1]  # after the second read, exactly once
    assert "After two reads with no write, write what you have." in tool_msgs[1]
    assert tr["fired"][0]["vars"] == {"reads": 2, "writes": 0}
    assert tr["compliance"] == [{"id": "p-write-after-two-reads", "window": 1, "window_complete": True,
                                 "complied": True, "window_vars": {"w_actions": 1, "w_reads": 0, "w_writes": 1,
                                                                   "w_ok_writes": 1, "w_errors": 0}}]
    assert tr["named_values"] == 2


def _toy(root, **cfg):
    dev = ToyShopDev(n_tasks=6, seed=0)
    swm = SWMv2(root, SWMConfig(**{"engine": "E4", "l3_every": 0, **cfg}), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    return dev, swm


def test_no_procedures_no_procedure_notes(tmp_path):
    dev, swm = _toy(tmp_path / "s")
    swm.run_stream(dev, dev.task_refs()[:4], stream="s")
    assert not swm.repo.view.ids(kinds=("procedure",))  # the system wrote none
    for p in sorted((tmp_path / "s" / "episodes").glob("*.json")):
        tr = json.loads(p.read_text())
        assert tr["procedures"].get("retrieved") == [] and not tr["procedures"].get("fired")
        assert "Learned procedure" not in json.dumps(tr)
    swm.close()


def test_learner_tool_writes_a_procedure_and_runtime_uses_it(tmp_path):
    dev, swm = _toy(tmp_path / "s")
    swm.run_stream(dev, dev.task_refs()[:1], stream="s")
    scope = swm.state["scopes"][0]
    lc = LearnContext(repo=swm.repo, wm=swm.wm, resolve=swm.resolve, level="L2", t=1, episode="toyshop:ep0001",
                      scope=scope, session_id="s1")
    tool = {t.name: t for t in procedure_tools(lc)}["kn_write_procedure"]
    bad = tool.handler(None, {"brief": "x", "trigger": "open('f')", "evidence": ["toyshop:ep0001"]})
    assert not bad.ok and "rejected" in bad.observation
    nev = tool.handler(None, {"brief": "x", "trigger": "reads > 1", "evidence": ["nope:ep9"]})
    assert not nev.ok and "unknown evidence" in nev.observation
    ok = tool.handler(None, {"brief": "Write once you have the order.", "trigger": "reads >= 1 and writes == 0",
                             "expect": "w_writes >= 1", "k": 2, "evidence": ["toyshop:ep0001"],
                             "id": "p-write-once-order-known"})
    assert ok.ok, ok.observation
    e = swm.repo.view.peek("p-write-once-order-known")
    assert e.kind == "procedure" and e.status == "hypothesis" and e.payload["trigger"] == "reads >= 1 and writes == 0"
    assert [j["author"] for j in swm.repo.journal() if "p-write-once-order-known" in json.dumps(j)] == ["learner/L2"]
    assert [p.id for p in swm.procedures_for(scope)] == ["p-write-once-order-known"]
    swm.run_stream(dev, dev.task_refs()[:2], stream="s", learn=False)
    tr = json.loads(sorted((tmp_path / "s" / "episodes").glob("*.json"))[-1].read_text())
    assert tr["procedures"]["retrieved"] == ["p-write-once-order-known"]
    assert tr["procedures"]["fired"] and tr["procedures"]["compliance"]
    swm.close()


def test_only_the_learner_tool_writes_procedures():
    hits = []
    for p in (SRC / "swm2").rglob("*.py"):
        if "/tests/" in str(p):
            continue
        if re.search(r"kind\s*=\s*[\"']procedure[\"']", p.read_text()):
            hits.append(p.relative_to(SRC).as_posix())
    assert hits == ["swm2/learner/procedure_tools.py"]


# ------------------------------------------------------------------------------------------------ R2.5
class _Rep:
    def __init__(self, events=()):
        self.events = list(events)


class _Ev:
    def __init__(self, score):
        self.kind, self.score, self.id, self.target = "mispredicted", score, "ev1", "status"
        self.observed, self.predicted = "ok", "err"


def test_l1_gate():
    l1 = InTaskLearner(llm=None, threshold_bits=3.0)
    l1.reset_task("t")
    surprise = _Rep([_Ev(9.0)])
    assert l1.trigger("t", surprise, "get_x", "ok", is_read=True, observation="[]") is None  # successful read
    assert l1.gated["successful_read"] == 1
    assert l1.trigger("t", surprise, "post_x", "ok", is_read=False, observation="{}") is not None  # a write may
    l1b = InTaskLearner(llm=None)
    l1b.reset_task("t")
    stated = 'Error 401: No Zoom account is connected for this user'
    for _ in range(3):
        assert l1b.trigger("t", _Rep(), "post_zoom", "err:401", is_read=False, observation=stated) is None
    assert l1b.gated["error_states_cause"] == 3
    unclear = "Error 500"
    assert l1b.trigger("t", _Rep(), "post_y", "err:500", is_read=False, observation=unclear) is None
    assert l1b.trigger("t", _Rep(), "post_y", "err:500", is_read=False, observation=unclear)["why"] == "repeated_error"
    assert error_states_cause("field 'email' is required") and not error_states_cause("Internal error")


def test_l1_notes_diagnose_only():
    kept, dropped = diagnostic_only("The query matched no rows because the filter uses a name. "
                                    "Re-run the query with the id. Update the lead to closed.")
    assert kept == "The query matched no rows because the filter uses a name."
    assert len(dropped) == 2
