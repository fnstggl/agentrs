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


# ------------------------------------------------------------------------------------------------ R2.2-R2.4 integration
def _seed(swm, *entries, t=1):
    with swm.repo.transaction("test seed", t=t, author="test") as tx:
        for e in entries:
            tx.add(e)


def test_episode_scoped_entries_are_served_only_in_their_own_episode(tmp_path):
    from swm2.core.plugins import KnowledgePlugin
    from swm2.knowledge import Entry, Scope
    from swm2.knowledge.hygiene import episode_scope

    dev, swm = _toy(tmp_path / "s")
    swm.run_stream(dev, dev.task_refs()[:1], stream="s")
    scope, ep = swm.state["scopes"][0], "toyshop:ep0001"
    here = episode_scope(Scope(paths=[scope]), ep)
    _seed(swm, Entry(id="f-here-only", kind="fact", status="hypothesis", brief="stock counts lag in this run",
                     scope=here, derived_from=[ep], evidence_for=[ep]),
          Entry(id="p-here-only", kind="procedure", status="hypothesis", brief="Check stock first.", scope=here,
                derived_from=[ep], evidence_for=[ep], payload={"trigger": "actions >= 0", "k": 1},
                payload_type="swm2.procedure/1"))
    env, task = dev.make(dev.task_refs()[1])

    def served(episode):
        kp = next(p for p in swm.plugins(task, dev=dev, env=env, episode=episode) if isinstance(p, KnowledgePlugin))
        return kp.package(task).catalog_ids, [p.id for p in swm.procedures_for(scope, context=swm.situation(episode))]

    (cat1, procs1), (cat2, procs2) = served(ep), served("toyshop:ep0002")
    assert "f-here-only" in cat1 and procs1 == ["p-here-only"]
    assert "f-here-only" not in cat2 and procs2 == [] and set(cat1) - set(cat2) == {"f-here-only"}
    assert [p.id for p in swm.procedures_for(scope)] == ["p-here-only"]  # no situation given: not filtered
    swm.run_stream(dev, dev.task_refs()[1:2], stream="next", learn=False)  # the next episode, end to end
    tr = json.loads((tmp_path / "s" / "episodes" / "ep0002.json").read_text())
    assert tr["knowledge"]["package"]["context"] == {"episode": "toyshop:ep0002"}
    assert "f-here-only" not in tr["knowledge"]["package"]["catalog_ids"]
    assert tr["procedures"]["retrieved"] == []
    swm.close()


def test_write_policy_is_a_config_fixed_at_repository_creation(tmp_path):
    _, plain = _toy(tmp_path / "plain")
    assert plain.repo.config.get("write_policy", "off") == "off"
    plain.close()
    dev, swm = _toy(tmp_path / "e", knowledge_write_policy="enforce", l3_every=2)
    assert swm.repo.config["write_policy"] == "enforce"
    swm.run_stream(dev, dev.task_refs()[:4], stream="s")  # L0, L2 and two L3 runs under the enforced policy
    assert swm.state["l3_runs"] == 2
    from swm2.knowledge import promotion_check
    for i in swm.repo.view.ids(statuses=("confirmed",)):
        e = swm.repo.view.peek(i)
        if e.kind in ("fact", "rule", "example", "mechanism", "procedure"):
            assert not promotion_check(swm.repo.view, e), i
    swm.save()
    swm.close()
    again = SWMv2.load(tmp_path / "e", executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(),
                       l1_llm=ScriptedL1())
    assert again.config.knowledge_write_policy == "enforce"
    again.close()
    with pytest.raises(ValueError, match="fixed when the repository is created"):
        SWMv2(tmp_path / "e", SWMConfig(knowledge_write_policy="off"))
    with pytest.raises(ValueError, match="knowledge_write_policy"):
        SWMv2(tmp_path / "x", SWMConfig(knowledge_write_policy="strict"))


def test_l3_signature_dedup_merges_a_fact_and_a_rule_that_state_one_claim(tmp_path):
    from swm2.knowledge import Entry, Scope, find_near_duplicates
    from swm2.learner.levels import Consolidator

    dev, swm = _toy(tmp_path / "s")
    swm.run_stream(dev, dev.task_refs()[:2], stream="s", learn=False)
    sc = Scope(paths=[swm.state["scopes"][0]])
    _seed(swm, Entry(id="f-fetch-before-update", kind="fact", status="hypothesis", scope=sc,
                     brief="An order must be fetched before it is updated", evidence_for=["toyshop:ep0001"],
                     derived_from=["toyshop:ep0001"]),
          Entry(id="r-fetch-before-update", kind="rule", status="hypothesis", scope=sc,
                brief="Orders must be fetched before they are updated", evidence_for=["toyshop:ep0002"],
                derived_from=["toyshop:ep0002"]))
    assert not find_near_duplicates(swm.repo.view)  # the lexical finder never groups two kinds
    rep = Consolidator().run(swm.repo, swm.wm, t=3)
    op = next(o for o in rep["ops"] if o["op"] == "deduplicate")
    assert sorted(op["ids"]) == ["f-fetch-before-update", "r-fetch-before-update"] and op["kinds"] == "mixed"
    kept, gone = op["keep"], next(i for i in op["ids"] if i != op["keep"])
    assert swm.repo.view.peek(gone).status == "retired" and swm.repo.view.peek(gone).superseded_by == kept
    assert set(swm.repo.view.peek(kept).evidence_for) == {"toyshop:ep0001", "toyshop:ep0002"}
    swm.close()


def test_l3_holds_an_unsupported_merged_entry_as_a_hypothesis_under_the_enforced_policy(tmp_path):
    from swm2.knowledge import Entry, Repository, Scope
    from swm2.learner.levels import _hold_unsupported_promotion

    repo = Repository.init(tmp_path / "k", config={"write_policy": "enforce"})
    with repo.transaction("t", t=1, author="test") as tx:
        tx.add(Entry(id="r-general", kind="rule", status="confirmed", scope=Scope(paths=["toy"]),
                     brief="Orders are fetched before updates", evidence_for=["toy:ep0001", "toy:ep0001:s3"],
                     derived_from=["toy:ep0001"]))
        why = _hold_unsupported_promotion(tx, "r-general", __import__("swm2.knowledge", fromlist=["x"]).policy_of(tx))
    assert why and "distinct episode" in why[0]
    assert repo.view.peek("r-general").status == "hypothesis"


def test_procedure_tool_uses_the_write_policy_and_distinct_from(tmp_path):
    dev, swm = _toy(tmp_path / "s")
    swm.run_stream(dev, dev.task_refs()[:2], stream="s", learn=False)
    lc = LearnContext(repo=swm.repo, wm=swm.wm, resolve=swm.resolve, level="L2", t=2, episode="toyshop:ep0002",
                      scope=swm.state["scopes"][0], session_id="s2")
    tool = {t.name: t for t in procedure_tools(lc)}["kn_write_procedure"]
    first = tool.handler(None, {"brief": "Write the order once its record has been read.", "trigger": "reads >= 1",
                                "evidence": ["toyshop:ep0001"], "id": "p-one"})
    assert first.ok, first.observation
    args = {"brief": "Write the order once its record has been read.", "trigger": "reads >= 2 and writes == 0",
            "evidence": ["toyshop:ep0002"], "id": "p-two"}
    again = tool.handler(None, args)
    assert not again.ok and again.observation.startswith("not written [duplicate]") and "p-one" in again.observation
    ok = tool.handler(None, {**args, "distinct_from": ["p-one"]})
    assert ok.ok, ok.observation
    assert "p-one" in swm.repo.view.peek("p-two").links.get("related", [])
    scoped = tool.handler(None, {**args, "id": "p-three", "episode_scoped": True})
    assert not scoped.ok and "episode-scoped" in scoped.observation
    swm.close()


def test_l2_prompt_names_every_refusal_tag():
    from swm2.learner.levels import L2_INSTRUCTIONS
    for word in ("[outcome]", "[ids]", "[duplicate]", "[scope]", "[promotion]", "kn_close_question", "same_as",
                 "distinct_from", "episode_scoped", "pending"):
        assert word in L2_INSTRUCTIONS, word


def test_harness_fixture_conforms_to_the_enforced_policy_and_refusals_are_counted(tmp_path):
    """experiments/p2/acceptance.py: conform_fixture (H distractors under --write-policy enforce) and write_refusals
    (the round-2 diagnostic). Run in a subprocess: the harness module pins process-wide settings on import."""
    import subprocess
    import sys
    code = f"""
import json, sys
from pathlib import Path
sys.argv = ["acceptance.py"]
sys.path.insert(0, {str(SRC.parent / "experiments" / "p2")!r})
import acceptance as acc
from swm2.knowledge import Entry, Repository, Scope, synth
repo = Repository.init({str(tmp_path / "k")!r}, config={{"write_policy": "enforce"}})
syn = [e for e in synth.generate(seed=7).entries if e.kind != "question"]
with repo.transaction("fixture", author="harness/test") as tx:
    for e in syn:
        tx.add(e)
    out = acc.conform_fixture(tx)
plain = Repository.init({str(tmp_path / "p")!r})
with plain.transaction("fixture", author="harness/test") as tx:
    tx.add(next(e for e in syn if e.kind == "fact" and e.status == "confirmed" and not e.links.get("supersedes")))
    off = acc.conform_fixture(tx)
ep = Path({str(tmp_path / "b" / "system" / "episodes")!r}); ep.mkdir(parents=True)
log = [{{"kind": "tool", "tool": "kn_add", "t": 1.0, "turn": 0, "args": {{"brief": "b"}}, "result": "not written [outcome]: x"}},
       {{"kind": "tool", "tool": "kn_add", "t": 2.0, "turn": 1, "args": {{}}, "result": "merged into [r-a] as a restatement"}},
       {{"kind": "tool", "tool": "kn_search", "t": 3.0, "turn": 1, "args": {{}}, "result": "not written [ids]: y"}}]
(ep / "ep0001.json").write_text(json.dumps({{"episode": "ep0001", "l2": {{"log": log}}}}))
cp = Path({str(tmp_path / "b" / "probe" / "episodes")!r}); cp.mkdir(parents=True)
(cp / "ep0001.json").write_text((ep / "ep0001.json").read_text())  # a probe copy repeats the episode
wr = acc.write_refusals(Path({str(tmp_path / "b")!r}))
print(json.dumps({{"out": out, "off": off, "wr": {{k: v for k, v in wr.items() if k != "sample"}}}}))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                       env={**__import__("os").environ, "PYTHONPATH": str(SRC)})
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["off"] == {}
    assert got["out"] == {"confirmed_held_as_hypothesis": 682, "episode_scoped_for_identifiers": 150}
    assert got["wr"] == {"write_calls": 2, "refused": 1, "refusal_rate": 0.5, "merged_at_write": 1,
                         "by_tag": {"outcome": 1}, "by_tool": {"kn_add": 1}}


def test_fixture_transaction_keeps_generated_statuses_under_the_enforced_policy(tmp_path):
    """Round-2 H fixtures (coordinator decision 1): inserted through the repository API with author ``fixture:H``,
    bypassing the learner write path, statuses kept; counted apart from human and learner content."""
    from swm2.core.fixtures import fixture_transaction
    from swm2.knowledge import Entry, Repository, Scope, ValidationError, authorship_report

    repo = Repository.init(tmp_path / "k", config={"write_policy": "enforce"})
    e = Entry(id="f-synthetic", kind="fact", status="confirmed", scope=Scope(paths=["other"]),
              brief="Widgets ship from bay 4 after ep0007", evidence_for=["synth:ep0007"],
              derived_from=["synth:ep0007"])
    with pytest.raises(ValidationError):  # the ordinary path refuses it under the enforced policy
        with repo.transaction("plain", author="test") as tx:
            tx.add(e)
    with pytest.raises(ValueError, match="fixture"):
        with fixture_transaction(repo, "not a fixture author", author="learner/l2"):
            pass
    with fixture_transaction(repo, "H fixture D1", author="fixture:H") as tx:
        tx.add(e)
    assert repo.view.peek("f-synthetic").status == "confirmed"
    assert repo.config["write_policy"] == "enforce"
    assert json.loads((tmp_path / "k" / "repo.json").read_text())["write_policy"] == "enforce"
    with pytest.raises(ValidationError):  # the policy is back for the next ordinary transaction
        with repo.transaction("plain again", author="test") as tx:
            tx.add(Entry(id="f-other", kind="fact", status="confirmed", scope=Scope(paths=["other"]),
                         brief="Gadgets ship from bay 5", evidence_for=["synth:ep0008"],
                         derived_from=["synth:ep0008"]))
    rep = authorship_report(repo)
    assert rep["by_class"].get("fixture") == 1 and rep["content_by_class"].get("fixture") == 1
    assert rep["no_human_content"] and "learner" not in rep["content_by_class"]


def test_round2_driver_d2_raw_write_path_and_g_r2_on_toy(tmp_path):
    """experiments/p2/round2.py at $0 (toy, scripted LLMs): D2 fixtures, the raw write path restores the learner
    tools, and A-R2 (three arms) followed by G-R2 (raw replay, probes, recoverability) runs end to end."""
    import subprocess
    import sys
    code = f"""
import json, sys
sys.path.insert(0, {str(SRC.parent / "experiments" / "p2")!r})
import round2 as r2
from swm2.learner import tools as T
d2 = r2.d2_entries(40)
assert len(d2) == 40 and len({{e.id for e in d2}}) == 40
assert all(e.id.startswith("d2-") and all(p.split("/")[:2] == ["ab", "hr"] for p in e.scope.paths) for e in d2)
assert all(e.active and not any(e.links.values()) for e in d2)
before = T.write_refusal
with r2.raw_write_path():
    assert T.write_refusal is not before and T.write_duplicates() == []
assert T.write_refusal is before
out = {str(tmp_path)!r}
common = ["--env", "toy", "--llm", "fake", "--reps", "1", "--workers", "2", "--out", out,
          "--size", "a_stream=0:4", "--size", "a_probes=4:6"]
r2.main(["A"] + common)
r2.main(["G"] + common)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env={**__import__("os").environ, "PYTHONPATH": str(SRC)})
    assert r.returncode == 0, r.stderr[-3000:]
    a = json.loads((tmp_path / "A" / "toy_fake" / "summary.json").read_text())
    assert a["write_policy"] == "enforce"
    m = a["measured"]
    assert set(m["mean_score_by_arm"]) == {"learned", "fresh", "plain"}
    assert set(m["probe_units_complete"].values()) == {2}
    for k in ("learned_minus_fresh", "learned_minus_plain", "fresh_minus_plain"):
        assert m[k]["reading"] in ("helps", "hurts", "inconclusive")
    plain = json.loads(next((tmp_path / "A" / "toy_fake" / "probe_plain_r0" / "episodes").glob("ep*.json"))
                       .read_text())
    assert not (plain.get("knowledge") or {}).get("package") and not (plain.get("procedures") or {}).get("retrieved")
    g = json.loads((tmp_path / "G" / "toy_fake" / "summary.json").read_text())["measured"]
    assert g["replay"]["episodes"] == 4 and g["removed_from_deployed"]["not_recoverable"] == []
    assert set(g["probe_scores"]) == {"deployed", "raw"} and g["equivalence_margin"] == -0.10
    assert g["probe_scores"]["deployed"] == m["probe_scores_by_arm"]["learned"]  # the deployed arm reuses A's runs


def test_round2_driver_i_r2_kills_inside_l2_and_resumes_on_toy(tmp_path):
    """experiments/p2/round2.py I (r2_stream_worker.py) at $0: SIGKILL inside the L2 session of task k, resume from
    the checkpoint, digests equal at restart, the stream completes."""
    import subprocess
    import sys
    code = f"""
import sys
sys.path.insert(0, {str(SRC.parent / "experiments" / "p2")!r})
import round2 as r2
r2.main(["I", "--env", "toy", "--llm", "fake", "--out", {str(tmp_path)!r}, "--size", "i_tasks=5", "--size", "i_kill=3"])
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env={**__import__("os").environ, "PYTHONPATH": str(SRC)})
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "I" / "toy_fake" / "summary.json").read_text())
    m = s["measured"]
    assert s["pass"] and m["killed_rc"] == -9 and m["resumed_rc"] == 0
    assert m["killed_in_l2_of"] == "ep0003" and m["restart_pos"] == 2 and m["final_pos"] == 5
    assert all(m["equal_at_restart"].values())
