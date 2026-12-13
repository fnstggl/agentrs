"""Continual Learning Bench adapter (swm2.clb): stores, template check, reuse counting, and one respond/observe/learn
cycle with stand-in benchmark classes and a scripted model (no network, no benchmark checkout)."""
from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

pydantic = pytest.importorskip("pydantic")

from swm.llm import ChatResult, Usage  # noqa: E402
from swm2.clb import system as S  # noqa: E402
from swm2.clb.learner import MemoryTools, compact  # noqa: E402
from swm2.clb.stores import Stores, verdict  # noqa: E402


class Act(pydantic.BaseModel):
    action: str = pydantic.Field(description="QUERY or ANSWER")
    content: str = pydantic.Field(description="text")


class Base:
    def record_usage_event(self, e: Any) -> None:
        self.__dict__.setdefault("_ev", []).append(e)


@dataclasses.dataclass
class Resp:
    action: Any
    metadata: dict | None = None


@dataclasses.dataclass
class Ev:
    call_type: str
    model: str
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    pricing_source: str = ""
    metadata: dict | None = None


@dataclasses.dataclass
class Q:
    prompt: str
    instance_id: str
    response_schema: type = Act
    metadata: dict | None = None


@dataclasses.dataclass
class Obs:
    content: str
    instance_complete: bool = True
    metadata: dict | None = None


class FakeLLM:
    provider, model = "fake", "fake-1"

    def __init__(self, script: list[Any]) -> None:
        self.script, self.calls, self.total = list(script), [], Usage()

    def chat(self, messages: list[dict], *, purpose: str, tools: Any = None, **kw: Any) -> ChatResult:
        self.calls.append((purpose, messages))
        out = self.script.pop(0)
        if isinstance(out, list):   # tool calls of a learner turn
            tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                   for i, (n, a) in enumerate(out)]
            return ChatResult("", "", Usage(10, 0, 5, 0, 0.0, 1, 0.0), {"choices": [{"message": {"content": ""}}]}, tcs)
        return ChatResult(out, "", Usage(10, 0, 5, 0, 0.0, 1, 0.0), {"choices": [{"message": {"content": out}}]})


def test_pieces_are_mined_from_two_verified_requests(tmp_path: Any) -> None:
    st = Stores(tmp_path, {"map": 200, "knowledge": 200, "skills": 200})
    q = lambda sql, obs="ok": {"action": {"action": "QUERY", "content": sql}, "obs": obs}  # noqa: E731
    assert st.add_verified(1, [q("SELECT COUNT(*) FROM reviews r JOIN items i ON i.id = r.item_id WHERE i.price > 50")]) == []
    assert st.add_verified(2, [q("SELECT bogus FROM reviews r JOIN items i ON i.id = r.item_id", "ERROR: no column")]) == []
    assert st.add_verified(3, [q("select avg(r.stars)\n from reviews r join items i on i.id = r.item_id where r.year = 2020")]) == ["p1"]
    p = st.state["skills"]["p1"]
    assert p["uses"] == 2 and p["seen"] == [1, 3] and "join items i on i.id = r.item_id" in p["text"]
    assert Stores.applied({"action": "QUERY", "content": "SELECT 1 FROM reviews r JOIN items i ON i.id=r.item_id WHERE 1"}, st.state["skills"]) == ["p1"]
    assert Stores.applied({"action": "QUERY", "content": "SELECT 1 FROM items"}, st.state["skills"]) == []
    st.mark_changed(4, "notice", everything=True)
    assert st.state["skills"]["p1"]["stale"] and "STALE" in st.render() and st.state["change"]["inspected"] is False
    st.add_verified(5, [q("SELECT 2 FROM reviews r JOIN items i ON i.id = r.item_id WHERE r.x = 1")])
    assert "stale" not in st.state["skills"]["p1"] and st.state["skills"]["p1"]["uses"] == 3   # seen working again
    assert verdict("Question 3: INCORRECT. Correct answer: 4") is False and verdict("Question 3: CORRECT!") is True
    assert verdict("noted") is None


def test_overflow_is_kept_then_compacted_and_notes_evict(tmp_path: Any) -> None:
    st = Stores(tmp_path, {"map": 200, "knowledge": 60, "skills": 200})
    m = MemoryTools(st, 3, max_writes=20, history=[])
    assert m.know_set(None, {"key": "a", "text": "x" * 160}).ok
    r = m.know_set(None, {"key": "b", "text": "y" * 120})
    assert r.ok and "OVER BUDGET" in r.observation and st.over() == ["knowledge"]     # kept, not dropped
    assert not m.know_set(None, {"key": "c", "text": "z" * 400}).ok                     # far over: refused, said so
    fake = FakeLLM([[("know_del", {"key": "a"}), ("know_set", {"key": "ab", "text": "merged"}),
                     ("know_del", {"key": "b"}), ("note_add", {"text": "one request failed"})], "done"])
    out = compact(st, fake, 3)
    assert st.over() == [] and set(st.state["knowledge"]) == {"ab"} and out["evicted"] == {} and len(st.state["notes"]) == 1
    for i in range(12):
        st.add_note(f"note {i}", i)
    assert len(st.state["notes"]) == 8 and "note 11" in st.render() and "note 2" not in st.render()
    st.put("knowledge", "big", {"text": "w" * 300, "t": 9})
    assert compact(st, FakeLLM(["nothing to do"]), 9)["evicted"]["knowledge"]            # failed compaction: oldest go, logged
    assert st.over() == []


def test_respond_observe_learn_cycle_with_change(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda plan, uses, a, c: json.dumps({"plan": plan, "uses": uses, "action": a, "content": c})  # noqa: E731
    sql = "SELECT COUNT(*) FROM orders o JOIN users u ON u.id = o.user_id WHERE o.status = '{}'"
    script = [
        act("look", [], "QUERY", sql.format("open")), act("done", [], "ANSWER", "7"),
        [("map_set", {"entity": "orders", "text": "table orders(status TEXT, user_id)"})], "saved",
        act("again", ["map:orders"], "QUERY", sql.format("closed")), act("done", [], "ANSWER", "3"),
        "nothing new",
        act("skip", [], "ANSWER", "1"),                     # after the notice: a final result first -> sent back
        act("inspect", [], "QUERY", "SELECT name FROM catalog WHERE kind = 'table' ORDER BY name"),
        act("use", ["piece:p1", "map:orders", "map:nope"], "QUERY", sql.format("late")), act("done", [], "ANSWER", "2")]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    sysm.llm._base = 0.0

    def serve(iid: str, text: str, feedback: str, nxt: Any, n_queries: int = 1) -> None:
        for k in range(n_queries):
            assert sysm.respond(Q(f"{text}\nused {k}/15", iid)).action.action == "QUERY"
            sysm.observe(Obs("rows", instance_complete=False))
        assert sysm.respond(Q(f"{text}\nused {n_queries}/15", iid)).action.action == "ANSWER"
        sysm.observe(Obs(feedback), nxt)

    serve("a", "Question 1\nhow many open?", "Question 1: CORRECT!", Q("q2", "b"))
    assert "how many open" not in fake.calls[1][1][-1]["content"]          # the repeated request is not resent
    assert set(sysm.stores.state["map"]) == {"orders"} and sysm.stores.state["skills"] == {}
    serve("b", "Question 2\nhow many closed?", "Question 2: CORRECT!", Q("q3", "c"))
    assert list(sysm.stores.state["skills"]) == ["p1"]                      # the same piece in two confirmed requests
    assert sysm.instance_log[-1]["pieces_admitted"] == ["p1"] and sysm.instance_log[-1]["skill_applications"] == 0
    serve("c", "NOTICE: The database schema may have changed since earlier.\n\nQuestion 3\nhow many late?",
          "Question 3: CORRECT!", None, n_queries=2)
    row = sysm.instance_log[-1]
    assert row["events"] == ["change:notice", "inspect_forced"] and row["stale_at_start"] == {"map": 1, "skills": 1}
    assert row["skills_applied"] == ["p1"] and row["skill_applications"] == 1 and row["map_entities_named"] == ["orders"]
    assert row["cited"] == ["map:orders", "piece:p1"] and row["memory_at_start"]["skills"] == 1
    assert "re-inspect" in fake.calls[-4][1][0]["content"] and sysm.stores.state["change"]["inspected"] is True
    assert "stale" not in sysm.stores.state["skills"]["p1"]                 # applied again in a confirmed request
    sysm.reset()
    assert sysm.stores.empty() and sysm.stores.render() == ""


def test_change_notice_wording() -> None:
    assert S.change_notice("NOTICE: The live database schema or contents may have changed since before.\nQ 21", ["Q 20"])
    assert S.change_notice("There was a migration of the orders database last night.", [])
    assert not S.change_notice("How many products changed price? Explore the schema to find the tables.", [])
    assert not S.change_notice("Which data is updated most often?", [])
    assert not S.change_notice("The schema has changed.", ["note: The schema has changed. Q1"])   # not new


def test_only_and_continuation() -> None:
    assert S.parse_only("1-3,21") == {1, 2, 3, 21} and S.parse_only("") is None
    assert S.continuation("a\nb\nused 0", "a\nb\nused 1") == "used 1"


def test_transient_errors_are_retried() -> None:
    class Flaky:
        provider, model, n = "x", "y", 0

        def chat(self, *a: Any, **k: Any) -> str:
            self.n += 1
            if self.n < 3:
                raise RuntimeError("Error code: 500 - Internal server error")
            return "ok"
    r = S.Retrying(Flaky(), base_s=0.0)
    assert r.chat([]) == "ok" and r.retries == 2 and r.model == "y"

    class Bad:
        def chat(self, *a: Any, **k: Any) -> str:
            raise ValueError("bad request")
    with pytest.raises(ValueError):
        S.Retrying(Bad(), base_s=0.0).chat([])


class Cmd(pydantic.BaseModel):
    thought: str = pydantic.Field(description="why")
    command: str = pydantic.Field(description="one bash command")


def test_code_skills_are_read_from_commands_and_settled() -> None:
    from swm2.clb import codeskills as cs
    from swm2.clb.stores import structural_error
    write = "mkdir -p skills && cat <<'EOF' > skills/fit.py\n\"\"\"Fit growth. Inputs: csv path. Output: rates.json.\"\"\"\nimport json\nprint(1)\nEOF"
    assert list(cs.files_written(write)) == ["skills/fit.py"] and cs.files_run(write) == []
    assert cs.files_run("cd /w && python3 -u ./skills/fit.py data.csv; bash run.sh")[0] == ("skills/fit.py", "python3 -u ./skills/fit.py data.csv")
    assert cs.inline_code_lines("python3 -c \"import x\nprint(2)\"") == 2
    assert cs.imports("python3 -c 'from skills.fit import go'", ["skills/fit.py"]) == ["skills/fit.py"]
    assert cs.same_file("/app/skills/fit.py", "skills/fit.py") and not cs.same_file("xfit.py", "fit.py")
    assert cs.outcome_of("Recorded. Composite score: -0.31.", None) == -0.31 and cs.outcome_of("CORRECT", True) == 1.0
    assert structural_error("<returncode>1</returncode>\nKeyError: 'store'") and not structural_error("ERROR: query exceeded 10s timeout")
    assert not structural_error("ERROR: Only SELECT statements are allowed") and not structural_error("<returncode>0</returncode> not found")
    st: dict[str, Any] = {}

    def serve(t: int, cmds: list[tuple[str, bool]], score: float) -> tuple[Any, dict]:
        ic = cs.InstanceCode(st.get("code", {}))
        for c, ok in cmds:
            ic.action(c, ok, st.get("files", {}))
        return ic, cs.settle(st, ic, t, score)

    ic, ev = serve(1, [(write, True), ("python3 skills/fit.py a.csv", True)], 0.40)
    assert ev == {"registered": ["skills/fit.py"]} and ic.new_lines == 3 and ic.called == set()
    e = st["code"]["skills/fit.py"]
    assert e["text"].startswith("Fit growth") and e["usage"] == "python3 skills/fit.py a.csv" and e["lines"] == 3
    ic, ev = serve(2, [("python3 /app/skills/fit.py b.csv", True)], 0.55)       # called, no new code, better
    assert ic.called == {"skills/fit.py"} and ic.new_lines == 0 and ev == {"reverified": ["skills/fit.py"]} and e["calls"] == [2]
    _, ev = serve(3, [("python3 skills/fit.py c.csv", True)], 0.10)              # its use preceded a worse outcome
    assert ev == {"flagged": ["skills/fit.py"]} and e["status"] == "flagged" and "FLAGGED" in cs.line("skills/fit.py", e)
    fix = write.replace("print(1)", "print(1)\nprint('fixed')")
    ic, ev = serve(4, [(fix, True), ("python3 skills/fit.py d.csv", True)], 0.60)  # rewritten, good again
    assert ev["repaired"] == ["skills/fit.py"] and e["status"] == "ok" and ic.new_lines == 1 and e["lines"] == 4
    serve(5, [("python3 skills/fit.py", True)], 0.05)
    _, ev = serve(6, [("python3 skills/fit.py", True)], -0.20)
    assert ev == {"retired": ["skills/fit.py"]} and cs.InstanceCode(st["code"]).available == []
    _, ev = serve(7, [("cat <<'EOF' > bad.py\nx\nEOF", True), ("python3 bad.py", False)], 0.9)
    assert "bad.py" not in st["code"]                                             # it never ran without error


def test_shell_instance_registers_and_calls_a_code_skill(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda c: json.dumps({"plan": "p", "uses": [], "thought": "t", "command": c})  # noqa: E731
    write = "cat <<'EOF' > model.py\n# Forecast items. Inputs: year. Output: table on stdout.\nprint(42)\nEOF"
    fake = FakeLLM([act(write), act("python3 model.py 2027"), act("echo DONE"),
                    [("skill_doc", {"path": "model.py", "text": "forecast table for a year; run: python3 model.py <year>"})], "ok",
                    act("python3 model.py 2028"), act("echo DONE")])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    rc = "<returncode>0</returncode>\n<output>\n42\n</output>"
    for _ in range(2):
        sysm.respond(Q("year 1: forecast", "y1", Cmd))
        sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 1: forecast", "y1", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.52.\n\nMoving on"), Q("year 2", "y2", Cmd))
    row = sysm.instance_log[-1]
    assert row["code_events"] == {"registered": ["model.py"]} and row["new_code_lines"] == 2 and row["outcome"] == 0.52
    assert sysm.stores.state["code"]["model.py"]["text"].startswith("forecast table") and row["act_usage"]["calls"] == 3
    sysm.respond(Q("year 2: forecast", "y2", Cmd))
    assert "CODE SKILLS" in fake.calls[-1][1][0]["content"] and "python3 model.py 2027" in fake.calls[-1][1][0]["content"]
    sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 2: forecast", "y2", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.61."), None)
    row = sysm.instance_log[-1]
    assert row["code_skills_available"] == 1 and row["code_skills_called"] == ["model.py"] and row["new_code_lines"] == 0
    assert row["actions"] == 2 and row["code_events"] == {"reverified": ["model.py"]}


def test_a_changed_reply_form_is_announced(tmp_path: Any, monkeypatch: Any) -> None:
    class Row(pydantic.BaseModel):
        name: str
        items: float

    class Table(pydantic.BaseModel):
        rows: list[Row]
    cls = S.make_system_class(Base, Resp, Ev, plain=True)
    fake = FakeLLM([json.dumps({"plan": "p", "uses": [], "thought": "t", "command": "echo DONE"}),
                    json.dumps({"plan": "p", "uses": [], "rows": [{"name": "a", "value": 1}]}),      # wrong key
                    json.dumps({"plan": "p", "uses": [], "rows": [{"name": "a", "items": 1}]})])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    sysm.respond(Q("do it", "i1", Cmd))
    sysm.observe(Obs("give the table now", instance_complete=False))
    out = sysm.respond(Q("Provide the table", "i1", Table))
    assert out.action.rows[0].items == 1.0
    asked = fake.calls[1][1][-1]["content"]
    assert "different form" in asked and '"items"' in asked and "Provide the table" in asked    # the nested schema is shown
    assert "items" in fake.calls[2][1][-1]["content"] and "Field required" in fake.calls[2][1][-1]["content"]


def test_unedited_calls_are_counted_apart_from_edit_then_run() -> None:
    from swm2.clb import codeskills as cs
    skill = "import sys, json\nBASE = json.load(open('base.json'))\ny0 = int(sys.argv[1])\nprint(y0, BASE)\n"
    st: dict[str, Any] = {}
    ic = cs.InstanceCode({})
    ic.action(f"cat <<'EOF' > f.py\n{skill}EOF", True, {})
    ic.action("python3 f.py 2027", True, {})
    assert cs.settle(st, ic, 1, 0.5) == {"registered": ["f.py"]}
    assert st["code"]["f.py"]["signature"] == {"args": ["argv[1]"], "reads": ["base.json"]}
    assert "arguments: argv[1]; reads: base.json" in cs.line("f.py", st["code"]["f.py"])
    ic = cs.InstanceCode(st["code"])                      # new data, same code: an unedited call
    ic.action("cat <<'EOF' > base.json\n{\"a\": 1}\nEOF", True, st["files"])
    ic.action("python3 f.py 2028", True, st["files"])
    assert ic.clean_calls == {"f.py"} and ic.edited_calls == set() and ic.new_lines == 0 and ic.data_lines == 1
    cs.settle(st, ic, 2, 0.6)
    ic = cs.InstanceCode(st["code"])                      # code rewritten, then run: edit-then-run
    ic.action(f"cat <<'EOF' > f.py\n{skill}print('more')\nEOF\npython3 f.py 2029", True, st["files"])
    assert ic.edited_calls == {"f.py"} and ic.clean_calls == set() and ic.new_lines == 1
    fixed = "B = {'a': 120}\nG = 1.08\nprint(B['a'] * G)\n"
    assert cs.values_only_edit(fixed, fixed.replace("120", "133").replace("1.08", "1.11"))
    assert not cs.values_only_edit(fixed, skill) and not cs.values_only_edit(fixed, fixed)
    assert "takes NO inputs yet" in cs.line("g.py", {"lines": 3, "t": 1, "outcomes": [[1, 0.5]], "calls": [], "status": "ok",
                                                     "text": "d", "signature": cs.signature(fixed)})


def test_code_skills_can_be_switched_off(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda c: json.dumps({"plan": "p", "uses": [], "thought": "t", "command": c})  # noqa: E731
    fake = FakeLLM([act("cat <<'EOF' > m.py\nprint(4)\nEOF"), act("python3 m.py"), act("echo DONE"), "nothing",
                    act("echo DONE")])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", code_skills="off")
    rc = "<returncode>0</returncode>\n<output>\n4\n</output>"
    for _ in range(2):
        sysm.respond(Q("year 1", "y1", Cmd))
        sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 1", "y1", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.52."), Q("year 2", "y2", Cmd))
    row = sysm.instance_log[-1]
    assert "code_events" not in row and sysm.stores.state["code"] == {} and row["new_code_lines"] == 1   # still counted
    assert "CODE SKILLS" not in fake.calls[0][1][0]["content"] and "skill_doc" not in fake.calls[3][1][0]["content"]
    sysm.respond(Q("year 2", "y2", Cmd))
    assert "CODE SKILLS" not in fake.calls[-1][1][0]["content"]


def test_learner_can_have_its_own_thinking_client(tmp_path: Any, monkeypatch: Any) -> None:
    made = []

    def client(model: str, **k: Any) -> FakeLLM:
        made.append(k.get("thinking"))
        return FakeLLM([])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", client)
    sysm = S.make_system_class(Base, Resp, Ev)(model="ds-flash", root=str(tmp_path), run_id="t", thinking="off",
                                               learner_thinking="on")
    assert made == [False, True] and sysm.learner_llm is not None and sysm.learner_llm is not sysm.llm


def test_arch_switches(tmp_path: Any, monkeypatch: Any) -> None:
    """The architecture switches (swm3/arch): surprise-triggered learning with a sparse periodic pass, repeated
    request wording shown once, graded-use counts on knowledge, open questions, system-kept evidence, and the second
    look at a final result. With no switch the system is the round-6 one (the tests above)."""
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda plan, uses, kind, content, **kw: json.dumps(  # noqa: E731
        {"plan": plan, "uses": uses, "action": kind, "content": content, **kw})
    script = [
        act("look", [], "QUERY", "SELECT 1"), act("done", [], "ANSWER", "7", gaps=["table t has a unit column"]),
        [("map_set", {"entity": "t", "text": "table t"}), ("know_set", {"key": "unit", "text": "t.v is in cents"}),
         ("open_add", {"key": "u2", "text": "is t2.v in cents too? compare min/max"}),
         ("observe", {"entity": "t", "sightings": "t=1: size=10; t=1: size=12"})], "saved",
        act("use", ["knowledge:unit"], "ANSWER", "3"),             # proposed final -> review asks for a check
        act("the unit of t2.v is unverified", [], "QUERY", "SELECT min(v), max(v) FROM t2"),
        act("done", ["knowledge:unit"], "ANSWER", "4"), act("submit", [], "ANSWER", "4"),
        "nothing new",
        act("use", ["knowledge:unit"], "ANSWER", "5"), act("submit", [], "ANSWER", "5"),
        "rewritten",
    ]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="trigger,dedup,support,open,evidence,review")
    sysm.llm._base = 0.0
    boiler = "You have a database.\nRules: be careful.\n"
    sysm.respond(Q(boiler + "Question 1\nhow many?\nused 0", "a"))
    assert '"gaps"' in fake.calls[0][1][0]["content"]
    sysm.observe(Obs("rows", instance_complete=False))
    sysm.respond(Q(boiler + "Question 1\nhow many?\nused 1", "a"))
    sysm.observe(Obs("Question 1: CORRECT!"), Q("q2", "b"))                 # no memory yet + a reported gap -> session
    st = sysm.stores
    assert sysm.learn_log[-1]["why"] == ["memory gap reported", "no memory yet"] and set(st.state["open"]) == {"u2"}
    assert st.state["map"]["t"]["obs"]["n"] == 1 and "EVIDENCE" in st.render() and "OPEN QUESTIONS" in st.render()
    assert "unconfirmed" in st.render()                                    # a graded result exists, none relied on it
    assert sysm.respond(Q(boiler + "Question 2\nhow much?\nused 0", "b")).action.action == "QUERY"   # the review's check
    sysm.observe(Obs("rows", instance_complete=False))
    assert sysm.respond(Q(boiler + "Question 2\nhow much?\nused 1", "b")).action.content == "4"
    sysm.observe(Obs("Question 2: CORRECT!"), Q("q3", "c"))                 # nothing unexpected: the periodic pass
    assert len(sysm.learn_log) == 2 and sysm.learn_log[-1]["why"] == [] and "confirmed 1x" in st.render()
    assert st.state["sched"]["interval"] == 2                              # ... and the next one comes later
    assert sysm.instance_log[-1]["events"] == ["review:check", "review:submit"]
    sysm.respond(Q(boiler + "Question 3\nhow few?\nused 0", "c"))
    sysm.observe(Obs("Question 3: INCORRECT. Correct answer: 6"), Q("q4", "d"))   # a rejected result -> session at once
    assert len(sysm.learn_log) == 3 and sysm.learn_log[-1]["why"] == ["result rejected"]
    assert "DISPUTED" in st.line("knowledge", "unit", st.state["knowledge"]["unit"])
    blk = json.loads((st.root / "blocks" / "b003.json").read_text())["material"]
    assert blk.count("Rules: be careful.") == 2      # once in the table (the first request), once for reference
    assert "same wording as the request before" in blk and "WHY THIS SESSION" in blk
    st.mark_changed(4, "notice", everything=True)
    assert st.state["skills"]["p1"]["stale"] and "STALE" in st.render() and st.state["change"]["inspected"] is False
    st.add_verified(5, [q("SELECT 2 FROM reviews r JOIN items i ON i.id = r.item_id WHERE r.x = 1")])
    assert "stale" not in st.state["skills"]["p1"] and st.state["skills"]["p1"]["uses"] == 3   # seen working again
    assert verdict("Question 3: INCORRECT. Correct answer: 4") is False and verdict("Question 3: CORRECT!") is True
    assert verdict("noted") is None


def test_overflow_is_kept_then_compacted_and_notes_evict(tmp_path: Any) -> None:
    st = Stores(tmp_path, {"map": 200, "knowledge": 60, "skills": 200})
    m = MemoryTools(st, 3, max_writes=20, history=[])
    assert m.know_set(None, {"key": "a", "text": "x" * 160}).ok
    r = m.know_set(None, {"key": "b", "text": "y" * 120})
    assert r.ok and "OVER BUDGET" in r.observation and st.over() == ["knowledge"]     # kept, not dropped
    assert not m.know_set(None, {"key": "c", "text": "z" * 400}).ok                     # far over: refused, said so
    fake = FakeLLM([[("know_del", {"key": "a"}), ("know_set", {"key": "ab", "text": "merged"}),
                     ("know_del", {"key": "b"}), ("note_add", {"text": "one request failed"})], "done"])
    out = compact(st, fake, 3)
    assert st.over() == [] and set(st.state["knowledge"]) == {"ab"} and out["evicted"] == {} and len(st.state["notes"]) == 1
    for i in range(12):
        st.add_note(f"note {i}", i)
    assert len(st.state["notes"]) == 8 and "note 11" in st.render() and "note 2" not in st.render()
    st.put("knowledge", "big", {"text": "w" * 300, "t": 9})
    assert compact(st, FakeLLM(["nothing to do"]), 9)["evicted"]["knowledge"]            # failed compaction: oldest go, logged
    assert st.over() == []


def test_respond_observe_learn_cycle_with_change(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda plan, uses, a, c: json.dumps({"plan": plan, "uses": uses, "action": a, "content": c})  # noqa: E731
    sql = "SELECT COUNT(*) FROM orders o JOIN users u ON u.id = o.user_id WHERE o.status = '{}'"
    script = [
        act("look", [], "QUERY", sql.format("open")), act("done", [], "ANSWER", "7"),
        [("map_set", {"entity": "orders", "text": "table orders(status TEXT, user_id)"})], "saved",
        act("again", ["map:orders"], "QUERY", sql.format("closed")), act("done", [], "ANSWER", "3"),
        "nothing new",
        act("skip", [], "ANSWER", "1"),                     # after the notice: a final result first -> sent back
        act("inspect", [], "QUERY", "SELECT name FROM catalog WHERE kind = 'table' ORDER BY name"),
        act("use", ["piece:p1", "map:orders", "map:nope"], "QUERY", sql.format("late")), act("done", [], "ANSWER", "2")]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    sysm.llm._base = 0.0

    def serve(iid: str, text: str, feedback: str, nxt: Any, n_queries: int = 1) -> None:
        for k in range(n_queries):
            assert sysm.respond(Q(f"{text}\nused {k}/15", iid)).action.action == "QUERY"
            sysm.observe(Obs("rows", instance_complete=False))
        assert sysm.respond(Q(f"{text}\nused {n_queries}/15", iid)).action.action == "ANSWER"
        sysm.observe(Obs(feedback), nxt)

    serve("a", "Question 1\nhow many open?", "Question 1: CORRECT!", Q("q2", "b"))
    assert "how many open" not in fake.calls[1][1][-1]["content"]          # the repeated request is not resent
    assert set(sysm.stores.state["map"]) == {"orders"} and sysm.stores.state["skills"] == {}
    serve("b", "Question 2\nhow many closed?", "Question 2: CORRECT!", Q("q3", "c"))
    assert list(sysm.stores.state["skills"]) == ["p1"]                      # the same piece in two confirmed requests
    assert sysm.instance_log[-1]["pieces_admitted"] == ["p1"] and sysm.instance_log[-1]["skill_applications"] == 0
    serve("c", "NOTICE: The database schema may have changed since earlier.\n\nQuestion 3\nhow many late?",
          "Question 3: CORRECT!", None, n_queries=2)
    row = sysm.instance_log[-1]
    assert row["events"] == ["change:notice", "inspect_forced"] and row["stale_at_start"] == {"map": 1, "skills": 1}
    assert row["skills_applied"] == ["p1"] and row["skill_applications"] == 1 and row["map_entities_named"] == ["orders"]
    assert row["cited"] == ["map:orders", "piece:p1"] and row["memory_at_start"]["skills"] == 1
    assert "re-inspect" in fake.calls[-4][1][0]["content"] and sysm.stores.state["change"]["inspected"] is True
    assert "stale" not in sysm.stores.state["skills"]["p1"]                 # applied again in a confirmed request
    sysm.reset()
    assert sysm.stores.empty() and sysm.stores.render() == ""


def test_change_notice_wording() -> None:
    assert S.change_notice("NOTICE: The live database schema or contents may have changed since before.\nQ 21", ["Q 20"])
    assert S.change_notice("There was a migration of the orders database last night.", [])
    assert not S.change_notice("How many products changed price? Explore the schema to find the tables.", [])
    assert not S.change_notice("Which data is updated most often?", [])
    assert not S.change_notice("The schema has changed.", ["note: The schema has changed. Q1"])   # not new


def test_only_and_continuation() -> None:
    assert S.parse_only("1-3,21") == {1, 2, 3, 21} and S.parse_only("") is None
    assert S.continuation("a\nb\nused 0", "a\nb\nused 1") == "used 1"


def test_transient_errors_are_retried() -> None:
    class Flaky:
        provider, model, n = "x", "y", 0

        def chat(self, *a: Any, **k: Any) -> str:
            self.n += 1
            if self.n < 3:
                raise RuntimeError("Error code: 500 - Internal server error")
            return "ok"
    r = S.Retrying(Flaky(), base_s=0.0)
    assert r.chat([]) == "ok" and r.retries == 2 and r.model == "y"

    class Bad:
        def chat(self, *a: Any, **k: Any) -> str:
            raise ValueError("bad request")
    with pytest.raises(ValueError):
        S.Retrying(Bad(), base_s=0.0).chat([])


class Cmd(pydantic.BaseModel):
    thought: str = pydantic.Field(description="why")
    command: str = pydantic.Field(description="one bash command")


def test_code_skills_are_read_from_commands_and_settled() -> None:
    from swm2.clb import codeskills as cs
    from swm2.clb.stores import structural_error
    write = "mkdir -p skills && cat <<'EOF' > skills/fit.py\n\"\"\"Fit growth. Inputs: csv path. Output: rates.json.\"\"\"\nimport json\nprint(1)\nEOF"
    assert list(cs.files_written(write)) == ["skills/fit.py"] and cs.files_run(write) == []
    assert cs.files_run("cd /w && python3 -u ./skills/fit.py data.csv; bash run.sh")[0] == ("skills/fit.py", "python3 -u ./skills/fit.py data.csv")
    assert cs.inline_code_lines("python3 -c \"import x\nprint(2)\"") == 2
    assert cs.imports("python3 -c 'from skills.fit import go'", ["skills/fit.py"]) == ["skills/fit.py"]
    assert cs.same_file("/app/skills/fit.py", "skills/fit.py") and not cs.same_file("xfit.py", "fit.py")
    assert cs.outcome_of("Recorded. Composite score: -0.31.", None) == -0.31 and cs.outcome_of("CORRECT", True) == 1.0
    assert structural_error("<returncode>1</returncode>\nKeyError: 'store'") and not structural_error("ERROR: query exceeded 10s timeout")
    assert not structural_error("ERROR: Only SELECT statements are allowed") and not structural_error("<returncode>0</returncode> not found")
    st: dict[str, Any] = {}

    def serve(t: int, cmds: list[tuple[str, bool]], score: float) -> tuple[Any, dict]:
        ic = cs.InstanceCode(st.get("code", {}))
        for c, ok in cmds:
            ic.action(c, ok, st.get("files", {}))
        return ic, cs.settle(st, ic, t, score)

    ic, ev = serve(1, [(write, True), ("python3 skills/fit.py a.csv", True)], 0.40)
    assert ev == {"registered": ["skills/fit.py"]} and ic.new_lines == 3 and ic.called == set()
    e = st["code"]["skills/fit.py"]
    assert e["text"].startswith("Fit growth") and e["usage"] == "python3 skills/fit.py a.csv" and e["lines"] == 3
    ic, ev = serve(2, [("python3 /app/skills/fit.py b.csv", True)], 0.55)       # called, no new code, better
    assert ic.called == {"skills/fit.py"} and ic.new_lines == 0 and ev == {"reverified": ["skills/fit.py"]} and e["calls"] == [2]
    _, ev = serve(3, [("python3 skills/fit.py c.csv", True)], 0.10)              # its use preceded a worse outcome
    assert ev == {"flagged": ["skills/fit.py"]} and e["status"] == "flagged" and "FLAGGED" in cs.line("skills/fit.py", e)
    fix = write.replace("print(1)", "print(1)\nprint('fixed')")
    ic, ev = serve(4, [(fix, True), ("python3 skills/fit.py d.csv", True)], 0.60)  # rewritten, good again
    assert ev["repaired"] == ["skills/fit.py"] and e["status"] == "ok" and ic.new_lines == 1 and e["lines"] == 4
    serve(5, [("python3 skills/fit.py", True)], 0.05)
    _, ev = serve(6, [("python3 skills/fit.py", True)], -0.20)
    assert ev == {"retired": ["skills/fit.py"]} and cs.InstanceCode(st["code"]).available == []
    _, ev = serve(7, [("cat <<'EOF' > bad.py\nx\nEOF", True), ("python3 bad.py", False)], 0.9)
    assert "bad.py" not in st["code"]                                             # it never ran without error


def test_shell_instance_registers_and_calls_a_code_skill(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda c: json.dumps({"plan": "p", "uses": [], "thought": "t", "command": c})  # noqa: E731
    write = "cat <<'EOF' > model.py\n# Forecast items. Inputs: year. Output: table on stdout.\nprint(42)\nEOF"
    fake = FakeLLM([act(write), act("python3 model.py 2027"), act("echo DONE"),
                    [("skill_doc", {"path": "model.py", "text": "forecast table for a year; run: python3 model.py <year>"})], "ok",
                    act("python3 model.py 2028"), act("echo DONE")])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    rc = "<returncode>0</returncode>\n<output>\n42\n</output>"
    for _ in range(2):
        sysm.respond(Q("year 1: forecast", "y1", Cmd))
        sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 1: forecast", "y1", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.52.\n\nMoving on"), Q("year 2", "y2", Cmd))
    row = sysm.instance_log[-1]
    assert row["code_events"] == {"registered": ["model.py"]} and row["new_code_lines"] == 2 and row["outcome"] == 0.52
    assert sysm.stores.state["code"]["model.py"]["text"].startswith("forecast table") and row["act_usage"]["calls"] == 3
    sysm.respond(Q("year 2: forecast", "y2", Cmd))
    assert "CODE SKILLS" in fake.calls[-1][1][0]["content"] and "python3 model.py 2027" in fake.calls[-1][1][0]["content"]
    sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 2: forecast", "y2", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.61."), None)
    row = sysm.instance_log[-1]
    assert row["code_skills_available"] == 1 and row["code_skills_called"] == ["model.py"] and row["new_code_lines"] == 0
    assert row["actions"] == 2 and row["code_events"] == {"reverified": ["model.py"]}


def test_a_changed_reply_form_is_announced(tmp_path: Any, monkeypatch: Any) -> None:
    class Row(pydantic.BaseModel):
        name: str
        items: float

    class Table(pydantic.BaseModel):
        rows: list[Row]
    cls = S.make_system_class(Base, Resp, Ev, plain=True)
    fake = FakeLLM([json.dumps({"plan": "p", "uses": [], "thought": "t", "command": "echo DONE"}),
                    json.dumps({"plan": "p", "uses": [], "rows": [{"name": "a", "value": 1}]}),      # wrong key
                    json.dumps({"plan": "p", "uses": [], "rows": [{"name": "a", "items": 1}]})])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t")
    sysm.respond(Q("do it", "i1", Cmd))
    sysm.observe(Obs("give the table now", instance_complete=False))
    out = sysm.respond(Q("Provide the table", "i1", Table))
    assert out.action.rows[0].items == 1.0
    asked = fake.calls[1][1][-1]["content"]
    assert "different form" in asked and '"items"' in asked and "Provide the table" in asked    # the nested schema is shown
    assert "items" in fake.calls[2][1][-1]["content"] and "Field required" in fake.calls[2][1][-1]["content"]


def test_unedited_calls_are_counted_apart_from_edit_then_run() -> None:
    from swm2.clb import codeskills as cs
    skill = "import sys, json\nBASE = json.load(open('base.json'))\ny0 = int(sys.argv[1])\nprint(y0, BASE)\n"
    st: dict[str, Any] = {}
    ic = cs.InstanceCode({})
    ic.action(f"cat <<'EOF' > f.py\n{skill}EOF", True, {})
    ic.action("python3 f.py 2027", True, {})
    assert cs.settle(st, ic, 1, 0.5) == {"registered": ["f.py"]}
    assert st["code"]["f.py"]["signature"] == {"args": ["argv[1]"], "reads": ["base.json"]}
    assert "arguments: argv[1]; reads: base.json" in cs.line("f.py", st["code"]["f.py"])
    ic = cs.InstanceCode(st["code"])                      # new data, same code: an unedited call
    ic.action("cat <<'EOF' > base.json\n{\"a\": 1}\nEOF", True, st["files"])
    ic.action("python3 f.py 2028", True, st["files"])
    assert ic.clean_calls == {"f.py"} and ic.edited_calls == set() and ic.new_lines == 0 and ic.data_lines == 1
    cs.settle(st, ic, 2, 0.6)
    ic = cs.InstanceCode(st["code"])                      # code rewritten, then run: edit-then-run
    ic.action(f"cat <<'EOF' > f.py\n{skill}print('more')\nEOF\npython3 f.py 2029", True, st["files"])
    assert ic.edited_calls == {"f.py"} and ic.clean_calls == set() and ic.new_lines == 1
    fixed = "B = {'a': 120}\nG = 1.08\nprint(B['a'] * G)\n"
    assert cs.values_only_edit(fixed, fixed.replace("120", "133").replace("1.08", "1.11"))
    assert not cs.values_only_edit(fixed, skill) and not cs.values_only_edit(fixed, fixed)
    assert "takes NO inputs yet" in cs.line("g.py", {"lines": 3, "t": 1, "outcomes": [[1, 0.5]], "calls": [], "status": "ok",
                                                     "text": "d", "signature": cs.signature(fixed)})


def test_code_skills_can_be_switched_off(tmp_path: Any, monkeypatch: Any) -> None:
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda c: json.dumps({"plan": "p", "uses": [], "thought": "t", "command": c})  # noqa: E731
    fake = FakeLLM([act("cat <<'EOF' > m.py\nprint(4)\nEOF"), act("python3 m.py"), act("echo DONE"), "nothing",
                    act("echo DONE")])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", code_skills="off")
    rc = "<returncode>0</returncode>\n<output>\n4\n</output>"
    for _ in range(2):
        sysm.respond(Q("year 1", "y1", Cmd))
        sysm.observe(Obs(rc, instance_complete=False))
    sysm.respond(Q("year 1", "y1", Cmd))
    sysm.observe(Obs("Recorded. Composite score: 0.52."), Q("year 2", "y2", Cmd))
    row = sysm.instance_log[-1]
    assert "code_events" not in row and sysm.stores.state["code"] == {} and row["new_code_lines"] == 1   # still counted
    assert "CODE SKILLS" not in fake.calls[0][1][0]["content"] and "skill_doc" not in fake.calls[3][1][0]["content"]
    sysm.respond(Q("year 2", "y2", Cmd))
    assert "CODE SKILLS" not in fake.calls[-1][1][0]["content"]


def test_learner_can_have_its_own_thinking_client(tmp_path: Any, monkeypatch: Any) -> None:
    made = []

    def client(model: str, **k: Any) -> FakeLLM:
        made.append(k.get("thinking"))
        return FakeLLM([])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", client)
    sysm = S.make_system_class(Base, Resp, Ev)(model="ds-flash", root=str(tmp_path), run_id="t", thinking="off",
                                               learner_thinking="on")
    assert made == [False, True] and sysm.learner_llm is not None and sysm.learner_llm is not sysm.llm


def test_arch_switches(tmp_path: Any, monkeypatch: Any) -> None:
    """The architecture switches (swm3/arch): surprise-triggered learning with a sparse periodic pass, repeated
    request wording shown once, graded-use counts on knowledge, open questions, system-kept evidence, and the second
    look at a final result. With no switch the system is the round-6 one (the tests above)."""
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda plan, uses, kind, content, **kw: json.dumps(  # noqa: E731
        {"plan": plan, "uses": uses, "action": kind, "content": content, **kw})
    script = [
        act("look", [], "QUERY", "SELECT 1"), act("done", [], "ANSWER", "7", gaps=["table t has a unit column"]),
        [("map_set", {"entity": "t", "text": "table t"}), ("know_set", {"key": "unit", "text": "t.v is in cents"}),
         ("open_add", {"key": "u2", "text": "is t2.v in cents too? compare min/max"}),
         ("observe", {"entity": "t", "sightings": "t=1: size=10; t=1: size=12"})], "saved",
        act("use", ["knowledge:unit"], "ANSWER", "3"),             # proposed final -> review asks for a check
        act("the unit of t2.v is unverified", [], "QUERY", "SELECT min(v), max(v) FROM t2"),
        act("done", ["knowledge:unit"], "ANSWER", "4"), act("submit", [], "ANSWER", "4"),
        "nothing new",
        act("use", ["knowledge:unit"], "ANSWER", "5"), act("submit", [], "ANSWER", "5"),
        "rewritten",
    ]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="trigger,dedup,support,open,evidence,review")
    sysm.llm._base = 0.0
    boiler = "You have a database.\nRules: be careful.\n"
    sysm.respond(Q(boiler + "Question 1\nhow many?\nused 0", "a"))
    assert '"gaps"' in fake.calls[0][1][0]["content"]
    sysm.observe(Obs("rows", instance_complete=False))
    sysm.respond(Q(boiler + "Question 1\nhow many?\nused 1", "a"))
    sysm.observe(Obs("Question 1: CORRECT!"), Q("q2", "b"))                 # no memory yet + a reported gap -> session
    st = sysm.stores
    assert sysm.learn_log[-1]["why"] == ["memory gap reported", "no memory yet"] and set(st.state["open"]) == {"u2"}
    assert st.state["map"]["t"]["obs"]["n"] == 1 and "EVIDENCE" in st.render() and "OPEN QUESTIONS" in st.render()
    assert "unconfirmed" in st.render()                                    # a graded result exists, none relied on it
    assert sysm.respond(Q(boiler + "Question 2\nhow much?\nused 0", "b")).action.action == "QUERY"   # the review's check
    sysm.observe(Obs("rows", instance_complete=False))
    assert sysm.respond(Q(boiler + "Question 2\nhow much?\nused 1", "b")).action.content == "4"
    sysm.observe(Obs("Question 2: CORRECT!"), Q("q3", "c"))                 # nothing unexpected: the periodic pass
    assert len(sysm.learn_log) == 2 and sysm.learn_log[-1]["why"] == [] and "confirmed 1x" in st.render()
    assert st.state["sched"]["interval"] == 2                              # ... and the next one comes later
    assert sysm.instance_log[-1]["events"] == ["review:check", "review:submit"]
    sysm.respond(Q(boiler + "Question 3\nhow few?\nused 0", "c"))
    sysm.observe(Obs("Question 3: INCORRECT. Correct answer: 6"), Q("q4", "d"))   # a rejected result -> session at once
    assert len(sysm.learn_log) == 3 and sysm.learn_log[-1]["why"] == ["result rejected"]
    assert "DISPUTED" in st.line("knowledge", "unit", st.state["knowledge"]["unit"])
    blk = json.loads((st.root / "blocks" / "b003.json").read_text())["material"]
    assert blk.count("Rules: be careful.") == 2 and  # once in the table (first request), once for reference
    assert "same wording as the request before" in blk and "WHY THIS SESSION" in blk
    st.mark_changed(4, "notice", everything=True)
    assert "FROM BEFORE THE CHANGE" in st.render()
