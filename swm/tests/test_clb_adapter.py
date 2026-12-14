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
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="trigger,dedup,support,open,evidence,review,standing,budget", max_reviews=2)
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
    assert "FROM BEFORE THE CHANGE" in st.render()


def test_assembler_checks_and_first_use(tmp_path: Any, monkeypatch: Any) -> None:
    """Round 2 of swm3/arch: the learner's assembler program (sandbox only) gives the default reply; a first use of
    unprofiled fields is sent back once; a check keyed to an entity is shown with the result of an action on it."""
    from swm2.clb import assembler as A
    code = ("import json,sys\nd=json.load(sys.stdin)\n"
            "n=sum(e['n'] for e in d['entities'].values())\nprint(json.dumps({'action':'ANSWER','content':str(n)}))\n")
    probe, err = A.run_code(code, {"entities": {"t": {"n": 2}}})
    if probe is None and "sandbox unavailable" in err:
        pytest.skip("no sandbox here: " + err)
    assert probe == {"action": "ANSWER", "content": "2"}
    cls = S.make_system_class(Base, Resp, Ev)
    act = lambda plan, kind, content, **kw: json.dumps({"plan": plan, "uses": [], "action": kind, "content": content, **kw})  # noqa: E731
    script = [
        act("look", "QUERY", "SELECT price FROM t"), act("done", "ANSWER", "7"),
        [("map_set", {"entity": "t", "text": "table t(price, qty)"}), ("observe", {"entity": "t", "sightings": "t=1: price=5"}),
         ("check_set", {"key": "cents", "entities": "t", "text": "t.price is in cents"}),
         ("assembler_set", {"code": "print(1/0)", "note": "broken"}), ("assembler_set", {"code": code, "note": "count"})], "saved",
        act("ok", "ANSWER", "ignored", assembled="accept"),                       # instance 2: the assembled result
        "nothing",
        act("q", "QUERY", "SELECT qty FROM t"), act("fast", "ANSWER", "9"),       # instance 3: first use of t.qty -> sent back
        act("same", "ANSWER", "9"),
    ]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="evidence,assemble,checks,profile")
    sysm.llm._base = 0.0
    sysm.respond(Q("Q1 how many?\nused 0", "a")); sysm.observe(Obs("rows", instance_complete=False))
    sysm.respond(Q("Q1 how many?\nused 1", "a")); sysm.observe(Obs("Question 1: CORRECT!"), Q("q2", "b"))
    st = sysm.stores.state
    assert st["assembler"]["active"] == 2 and st["assembler"]["versions"][0]["status"] == "rejected"
    assert "cents" in st["checks"] and st["touched"] == {}                       # t was not in the map during request 1
    r = sysm.respond(Q("Q2 how many?\nused 0", "b"))
    assert r.action.content == "1" and "ASSEMBLED RESULT" in fake.calls[-1][1][1]["content"]
    sysm.observe(Obs("Question 2: CORRECT!"), Q("q3", "c"))
    assert st["assembler"]["versions"][-1]["accepted"] == 1 and st["assembler"]["versions"][-1]["outcomes"] == [1.0]
    sysm.respond(Q("Q3 how much?\nused 0", "c")); sysm.observe(Obs("rows", instance_complete=False))
    assert "CHECKS for the entities" in sysm._pending_obs and "cents" in sysm._pending_obs
    assert sysm.respond(Q("Q3 how much?\nused 1", "c")).action.content == "9"
    assert any(e.startswith("first_use:t") for e in sysm._events)
    sysm.observe(Obs("Question 3: CORRECT!"), None)
    assert "qty" in st["touched"]["t"]


def test_assembler_flags_contradiction_and_rolls_back(tmp_path: Any) -> None:
    """Round 3: a program whose output ignores what the newest request showed is flagged to the learner; with graded
    feedback a version that does worse than its predecessor is rolled back; a failed run withdraws a version."""
    from swm2.clb import assembler as A
    st = Stores(tmp_path, {"map": 500, "knowledge": 500, "skills": 500})
    st.arch = {"evidence", "assemble"}
    st.reply_schema = (Act, ["action", "content"])
    st.state["map"]["t"] = {"text": "thing", "t": 1}
    st.observe("t", "t=1: size=10; t=2: size=12", 2)
    st.state["recent"] = [{"t": 1, "request": "hdr\nseen 41.5 at 17.25 and 93.75"}, {"t": 2, "request": "hdr\nseen 42.5 at 18.25 and 94.75"}]
    blind = "import json,sys\njson.load(sys.stdin)\nprint(json.dumps({'action':'ANSWER','content':'7'}))\n"
    ok, msg = A.propose(st, blind, "ignores everything", 2)
    if not ok and "sandbox unavailable" in msg:
        pytest.skip("no sandbox here")
    assert ok and "WARNING" in msg and "NONE of the" in msg and "WARNING" in A.status_text(st)   # flagged, not blocked
    seeing = ("import json,sys,re\nd=json.load(sys.stdin)\nn=re.findall(r'\\d+\\.\\d+', d['request'].splitlines()[-1])\n"
              "print(json.dumps({'action':'ANSWER','content':' '.join(n)}))\n")
    ok, msg = A.propose(st, seeing, "reads the request", 2)
    assert ok and "NONE of the" not in msg
    asm = st.state["assembler"]
    assert asm["active"] == 2 and A.record_outcome(st, True, 0.9) == "" and A.record_outcome(st, True, 0.8) == ""
    ok, _ = A.propose(st, blind, "a worse idea", 3)
    assert ok and asm["active"] == 3
    msg = A.record_outcome(st, True, 0.2)                                  # worse than version 2's 0.85: rolled back
    assert "rolled_back" in msg and asm["active"] == 2 and asm["versions"][-1]["status"] == "rolled_back"
    assert "rolled_back" in A.status_text(st)                              # ... and the learner is told
    assert A.record_outcome(st, False, 0.5) == "" and asm["own_outcomes"] == [0.5]
    assert "active again" in A.withdraw(st, "crashed") or asm["active"] is None
    cmd, ver = None, None
    st.state["shell"] = True
    ok, msg = A.propose(st, "def broken(:\n", "syntax", 4)
    assert not ok and "not valid Python" in msg
    ok, msg = A.propose(st, seeing, "container", 4)
    assert ok and "probation" in msg
    cmd, ver = A.container_command(st, "the request", 5)
    assert "SWM_ASM_EOF" in cmd and ".swm_assembler/assembler.py" in cmd and ver == asm["active"]
    assert A.parse_output("<returncode>0</returncode>\n<output>\nnoise\n{\"predictions\": [1]}\n</output>") == {"predictions": [1]}
    assert A.parse_output("<returncode>1</returncode>\n<output>Traceback</output>") is None


def test_system_runs_the_assembler_in_the_command_field(tmp_path: Any, monkeypatch: Any) -> None:
    """Round 4: in a command environment the system's own first action carries the program in the field the
    environment executes, not in the (longer) reasoning field."""
    class Cmd(pydantic.BaseModel):
        thought: str
        command: str
    cls = S.make_system_class(Base, Resp, Ev)
    rep = lambda thought, command: json.dumps({"plan": "p", "uses": [], "thought": thought, "command": command})  # noqa: E731
    code = "import json,sys\njson.load(sys.stdin)\nprint(json.dumps({'thought':'t','command':'echo DONE'}))\n"
    fake = FakeLLM([rep("a very long thought " * 20, "ls"), rep("finish", "echo DONE"),
                    [("assembler_set", {"code": code, "note": "n"})], "saved", rep("ok", "echo DONE")])
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="assemble", code_skills="off")
    sysm.llm._base = 0.0
    sysm.respond(Q("year 1", "a", Cmd)); sysm.observe(Obs("<returncode>0</returncode>\n<output>files</output>", instance_complete=False))
    sysm.respond(Q("year 1", "a", Cmd)); sysm.observe(Obs("Recorded. Composite score: 0.5"), Q("year 2", "b", Cmd))
    if not sysm.stores.state["assembler"]["active"]:
        pytest.skip("no sandbox here")
    r = sysm.respond(Q("year 2", "b", Cmd))
    assert r.metadata.get("assembler") and ".swm_assembler/assembler.py" in r.action.command and "SWM_ASM_EOF" not in r.action.thought
    assert len(fake.calls) == 4                                   # no model call for the system's action


def test_presenter_is_checked_against_the_record_and_guard_labels(tmp_path: Any) -> None:
    """Round 5: a presenter program computes the evidence table and decides nothing; the system refuses a table that
    drops an entity or misstates the record; the guard marks a thing whose rate is far below what recurs."""
    from swm2.clb import assembler as A
    st = Stores(tmp_path, {"map": 2000, "knowledge": 500, "skills": 500})
    st.arch = {"evidence", "present", "guard"}
    for k in ("a", "b", "c", "x"):
        st.state["map"][k] = {"text": k, "t": 1}
    for k in ("a", "b", "c"):
        st.observe(k, "; ".join(f"t={t}: size={10 + t % 3}" for t in range(1, 21, 2)), 20)
    st.observe("x", "t=2: size=99", 20)
    st.state["episodes"] = ["e"] * 20
    assert "far below what recurs here" in st.line("map", "x", st.state["map"]["x"])
    assert "far below" not in st.line("map", "a", st.state["map"]["a"])
    st.state["recent"] = [{"t": 20, "request": "now: size=11"}]
    good = ("import json,sys,statistics\nd=json.load(sys.stdin)\nrows=[{'entity':k,'n':e['n'],'of':d['t_now']-e['first']+1,"
            "'last':e['last'],'values':{p:statistics.median(v) for p,v in e['props'].items()}} for k,e in sorted(d['entities'].items())]\n"
            "print(json.dumps({'rows':rows,'current':'one reading of 11'}))\n")
    ok, msg = A.propose_presenter(st, good, "all rows", 20)
    if not ok and "sandbox unavailable" in msg:
        pytest.skip("no sandbox here")
    assert ok and "seen 1 of 19" in msg                                       # x is listed, with its rate
    table, _ = A.present(st, "now: size=12", 20)
    assert "- x: seen 1 of 19" in table and "THIS REQUEST" in table
    drops = good.replace("for k,e in sorted(d['entities'].items())]", "for k,e in sorted(d['entities'].items()) if e['n']>1]")
    ok, msg = A.propose_presenter(st, drops, "thresholds", 20)
    assert not ok and "no row for ['x']" in msg and st.state["presenter"]["v"] == 1   # a table may not leave things out
    lies = good.replace("'n':e['n']", "'n':e['n']+3")
    ok, msg = A.propose_presenter(st, lies, "inflated", 20)
    assert not ok and "recorded" in msg
    st.state["final_fields"] = ["predictions"]
    assert "final result" in A.fits_final(st, {"thought": "t", "command": "c"}) and A.fits_final(st, {"predictions": []}) == ""


def test_system_record_has_authority_over_a_frozen_list(tmp_path: Any, monkeypatch: Any) -> None:
    """Round 6: the failure seen on deepseek-flash, scripted -- the learner tries to freeze a list that includes
    one-off detections. The write is sent back once with the system's counts; whatever is then written is shown to
    the executor with the record beside it, one-offs marked LOW; and a separate learner model can be configured."""
    st = Stores(tmp_path, {"map": 4000, "knowledge": 1500, "skills": 500})
    st.arch = {"evidence", "authority"}
    real = {"tx-a": 10.0, "tx-b": 30.0, "tx-c": 50.0, "tx-d": 70.0}
    junk = {"cand-1": 17.0, "cand-2": 41.5, "cand-3": 63.0}
    for k in list(real) + list(junk):
        st.state["map"][k] = {"text": k, "t": 1}
    for k, c in real.items():
        st.observe(k, "; ".join(f"t={t}: center={c + (t % 3) * 0.2}, width=12" for t in range(1, 40, 3)), 40)
    for i, (k, c) in enumerate(junk.items()):
        st.observe(k, f"t={5 + i}: center={c}, width=3", 40)
    st.state["episodes"] = ["e"] * 40
    assert st.mentions("the slot near 41.5 and tx-a") == ["tx-a", "cand-2"]      # by identifying value, and by name
    assert st.mentions("widths of 12 are common") == []                          # a value shared by several is no name
    m = MemoryTools(st, 40, max_writes=10, history=[])
    frozen = ("FIXED UNION of 7 slots, once added they stay forever, reuse verbatim: 10.2, 30.2, 50.2, 70.2, "
              "17.0, 41.5, 63.0")
    r = m.know_set(None, {"key": "inventory", "text": frozen})
    assert not r.ok and "NOT written yet" in r.observation and "cand-2 (seen 1 of" in r.observation
    assert "inventory" not in st.state["knowledge"]
    r = m.know_set(None, {"key": "inventory", "text": "Report what recurs: 10.2, 30.2, 50.2, 70.2."})   # rewritten: fine
    assert r.ok and "LOW" not in st.render() and "[system record: tx-a seen 13 of 40" in st.render()
    r = m.know_set(None, {"key": "doubtful", "text": "17.0, 41.5 and 63.0 were each seen once; probably one-offs."})
    assert not r.ok
    r = m.know_set(None, {"key": "doubtful", "text": "17.0, 41.5 and 63.0 were each seen once; probably one-offs."})
    assert r.ok and st.render().count("LOW") == 3                               # resent unchanged: written, counts beside it
    assert not m.note_add(None, {"text": frozen}).ok                            # notes are covered too
    cls = S.make_system_class(Base, Resp, Ev)
    import swm.llm
    made = []
    monkeypatch.setattr(swm.llm, "LLMClient", lambda model, **k: made.append((model, k.get("run_id"))) or FakeLLM([]))
    sysm = cls(model="ds-flash", root=str(tmp_path / "r"), run_id="t", learner_model="ds-pro", arch="evidence,authority")
    assert ("ds-pro", "t_learner") in made and sysm.learner_llm is not None and "system record" in S.SYSTEM.format(
        reply_shape="", code_rules="", arch_rules=S.ARCH_RULES["authority"])


# ---------------------------------------------------------------------------------------------- semantic layer
class _SqlEnv:
    """A stand-in SQL environment that renders results as a text table (header, rule, rows) or 'ERROR: ...'."""

    def __init__(self) -> None:
        import sqlite3
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "CREATE TABLE things_a(id INTEGER, amt INTEGER, flag TEXT);"
            "CREATE TABLE things_b(id INTEGER, amt REAL, flag INTEGER);"
            "INSERT INTO things_a VALUES (1, 1250, 'true'), (2, 4000, 'false'), (3, 0, 'true'), (4, 999, 'true');"
            "INSERT INTO things_b VALUES (1, 12.5, 1), (2, 40.0, 0);")
        self.sent: list[str] = []

    def run(self, sql: str) -> str:
        self.sent.append(sql)
        try:
            cur = self.db.execute(sql.strip().rstrip(";"))
            rows = cur.fetchmany(50)
        except Exception as e:  # noqa: BLE001
            return f"Query result:\n\nERROR: {e}"
        cols = [d[0] for d in cur.description]
        srows = [["NULL" if v is None else str(v) for v in r] for r in rows]
        w = [max(len(c), *(len(r[i]) for r in srows)) if srows else len(c) for i, c in enumerate(cols)]
        return "Query result:\n\n" + "\n".join([" | ".join(c.ljust(x) for c, x in zip(cols, w)), "-+-".join("-" * x for x in w),
                                                *(" | ".join(v.ljust(x) for v, x in zip(r, w)) for r in srows)])


def test_semantic_tokenizer_prelude_and_probe() -> None:
    from swm2.clb import semantic as M
    assert M.sql_idents("SELECT a.Amt, 'amt_x' FROM \"Things_A\" a -- amt_y\n WHERE [flag] = 'true' /* zz */") == {
        "select", "a", "amt", "from", "things_a", "where", "flag"}
    i = M.SqlInterface()
    views = [("v_a", "SELECT id, amt/100.0 AS amount_units FROM things_a"), ("v_ab", "SELECT * FROM v_a UNION ALL SELECT id, amt FROM things_b")]
    assert i.apply("SELECT 1 FROM things_a", views) == ("SELECT 1 FROM things_a", [])
    sql, used = i.apply("with z as (select * from v_ab) select count(*) from z", views)
    assert used == ["v_a", "v_ab"] and sql.startswith("WITH v_a AS (") and ", z as (select" in sql
    sql, used = i.apply("WITH v_a AS (SELECT 1 AS q) SELECT q FROM v_a", views)       # the action's own name shadows ours
    assert used == [] and i.apply("PRAGMA table_info(v_a)", views)[1] == []
    env = _SqlEnv()
    obs = env.run(i.probe(views, [("v_a.rows", "SELECT count(*) FROM v_a"), ("v_a.c0", "SELECT max(amount_units) < 100 FROM v_a")]))
    assert i.read_probe(obs, ["v_a.rows", "v_a.c0"]) == ({"v_a.rows": "4", "v_a.c0": "1"}, "")
    assert i.read_probe(env.run("SELECT nope FROM things_a"), ["x"])[1]
    assert i.first_row(env.run("SELECT 7 AS n, 'x' AS y")) == (["n", "y"], ["7", "x"])
    assert M.same_value("20.92", "20.9200001") and M.same_value("12", "12.0") and not M.same_value("12", "13") and M.same_value("Abc", "abc")


def test_semantic_layer_verifies_holds_protects_and_reverifies(tmp_path: Any, monkeypatch: Any) -> None:
    """The learner proposes; the system verifies by probe through the action channel before anything is shown;
    a raw read of a replaced field is held once; a verified definition cannot be deleted; after a change the layer
    is re-verified mechanically and only what fails is withdrawn."""
    cls = S.make_system_class(Base, Resp, Ev)
    env = _SqlEnv()
    act = lambda plan, a, c: json.dumps({"plan": plan, "uses": [], "action": a, "content": c})  # noqa: E731
    good = {"name": "v_things_a", "base": "things_a", "sql": "SELECT id, CASE WHEN amt > 0 THEN amt / 100.0 END AS amount_units, CASE flag WHEN 'true' THEN 1 ELSE 0 END AS flag01 FROM things_a",
            "fields": "id = key\namount_units = amount in whole units, NULL when missing [replaces amt]\nflag01 = 0/1 [replaces flag]",
            "checks": "SELECT max(amount_units) < 1000 FROM v_things_a\nSELECT count(*) = 3 FROM v_things_a WHERE flag01 = 1"}
    bad = {"name": "v_broken", "base": "things_b", "sql": "SELECT id, nope AS x FROM things_b", "fields": "id = key\nx = thing", "checks": "SELECT count(x) > 0 FROM v_broken"}
    lying = {"name": "v_lying", "base": "things_b", "sql": "SELECT id, amt AS amount_units FROM things_b", "fields": "id = key; amount_units = units [replaces things_b.amt]",
             "checks": "SELECT min(amount_units) > 100 FROM v_lying"}
    script = [
        act("look", "QUERY", "SELECT avg(amt) AS m FROM things_a WHERE amt > 0"), act("done", "ANSWER", "2083.0"),
        [("view_set", good), ("view_set", bad), ("view_set", lying),
         ("view_set", {**good, "name": "v_same", "fields": "amt = units [replaces amt]"}),
         ("trap_set", {"key": "b_flag", "entity": "things_b", "fields": "flag", "text": "flag is 0/1 here, not text.",
                       "check": "SELECT count(*) = 0 FROM things_b WHERE typeof(flag) = 'text'"})], "proposed",
        act("raw again", "QUERY", "SELECT avg(amt) / 100.0 AS m FROM things_a WHERE amt > 0"),          # held
        act("through the view", "QUERY", "SELECT round(avg(amount_units), 2) AS m FROM v_things_a"), act("done", "ANSWER", "20.83"),
        [("view_del", {"name": "v_things_a"})], "kept",
        act("b flag", "QUERY", "SELECT sum(flag) AS n FROM things_b"), act("done", "ANSWER", "1"),       # answer held once (trap)
        act("done", "ANSWER", "1"),
        "nothing",
        act("inspect", "QUERY", "SELECT name FROM sqlite_master"), act("done", "ANSWER", "x")]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="semantic", code_skills="off")
    sysm.llm._base = 0.0

    def serve(iid: str, text: str, feedback: str, nxt: Any) -> list[str]:
        kinds = []
        while True:
            r = sysm.respond(Q(text, iid))
            kinds.append(("probe" if (r.metadata or {}).get("probe") else r.action.action))
            if r.action.action == "ANSWER":
                sysm.observe(Obs(feedback, instance_complete=True), nxt)
                return kinds
            sysm.observe(Obs(env.run(r.action.content), instance_complete=False))

    assert serve("i1", "mean amount?", "INCORRECT. Your answer: 2083.0 Correct answer: 20.83", Q("next", "i2")) == ["QUERY", "ANSWER"]
    L = sysm.stores.state["sem"]          # (a learner session replaces the state objects: re-read after each)
    assert L["defs"]["v_things_a"]["versions"][0]["status"] == "proposed" and "v_same" not in L["defs"]   # same name as raw: refused
    assert "SCHEMA" not in sysm.stores.render()                                   # nothing is shown before verification
    kinds = serve("i2", "mean amount again?", "CORRECT! Your answer: 20.83", Q("next", "i3"))
    # batch probe fails on v_broken (the error names its column) -> it fails; the rest is probed again and settled
    assert kinds == ["probe", "probe", "QUERY", "ANSWER"], (kinds, L["events"], env.sent[-3:], sysm.instance_log[-1]["events"])
    L = sysm.stores.state["sem"]
    assert L["defs"]["v_things_a"]["active"] == 1 and L["defs"]["v_broken"]["versions"][0]["status"] == "failed"
    assert L["defs"]["v_lying"]["versions"][0]["status"] == "failed" and "check 1 returned" in L["defs"]["v_lying"]["versions"][0]["result"]["why"]
    assert L["traps"]["b_flag"]["status"] == "verified"
    assert L["holds"][0]["key"] == "things_a.amt" and L["holds"][0]["outcome"] == "changed" and L["holds"][0]["verdict"] is True
    assert env.sent[-1].startswith("WITH v_things_a AS (") and "amt / 100.0 AS m" not in env.sent[-1]   # the held action never ran
    row = sysm.instance_log[-1]["sem"]
    assert row["views_used"] == ["v_things_a"] and row["bypassed"] == [] and row["probes"] == 2 and row["queries"] == 1
    assert L["defs"]["v_things_a"]["versions"][0]["uses"] == [[2, True]] and L["tests"][-1]["col"] == "m"
    mem = sysm.stores.render()
    assert "SCHEMA -- CANONICAL VIEWS" in mem and "amount_units [amount in whole units" in mem and "VERIFIED TRAPS" in mem
    assert L["defs"]["v_things_a"]["active"] == 1                                 # view_del of a verified definition: refused
    held_msg = [m["content"] for c in fake.calls if c[0] == "act" for m in c[1] if m["role"] == "user" and "HELD" in m["content"]]
    assert held_msg and "v_things_a.amount_units" in held_msg[0]
    # the trap: a final result behind which stands things_b.flag is held once, then goes through
    assert serve("i3", "how many flagged b?", "CORRECT! Your answer: 1", Q("NOTICE: the database schema has changed. q", "i4")) == ["QUERY", "ANSWER"]
    L = sysm.stores.state["sem"]
    assert [h["kind"] for h in L["holds"]] == ["query", "answer"] and L["holds"][1]["outcome"] == "repeated"
    # the environment changes: the view's base loses a column -> mechanical re-verification withdraws exactly that view
    env.db.executescript("ALTER TABLE things_a RENAME COLUMN flag TO flag_old;")
    kinds = serve("i4", "NOTICE: the database schema has changed. q", "CORRECT!", None)
    from swm2.clb.semantic import Layer
    L = sysm.stores.state["sem"]
    assert kinds[0] == "probe" and L["defs"]["v_things_a"]["active"] is None and L["traps"]["b_flag"]["status"] == "verified"
    assert any("FAILED re-verification" in e["text"] for e in L["events"]) and not Layer(sysm.stores).targets()
    assert "NOT USED BECAUSE" in Layer(sysm.stores).status_text() and "SCHEMA" not in sysm.stores.render()


def test_semantic_fix_replay_regression_and_rollback(tmp_path: Any) -> None:
    from swm2.clb.semantic import Layer
    st = Stores(tmp_path, {"map": 500, "knowledge": 500, "skills": 100})
    st.arch = {"semantic"}
    env, L = _SqlEnv(), Layer(st)
    q = lambda sql, views: {"action": {"action": "QUERY", "content": sql}, "obs": env.run(L.iface.apply(sql, L.active_sql())[0]), "views": views}  # noqa: E731

    def verify(t: int) -> list[str]:
        out = []
        for tg in L.targets():
            sql, ids = L.probe_for([tg])
            vals, err = L.iface.read_probe(env.run(sql), ids)
            out.append(L.settle(tg, vals, err, t))
        return out
    v1 = {"name": "v_a", "base": "things_a", "sql": "SELECT id, amt / 100.0 AS amount_units FROM things_a", "fields": "id = k\namount_units = units [replaces amt]", "checks": ""}
    assert L.propose_view(v1, 1)[0] and verify(1) == ["v_a v1: verified, active"]
    final = "SELECT round(avg(amount_units), 2) AS m FROM v_a"
    L.record(2, [q(final, {"v_a": 1})], "15.62", False, "INCORRECT. Your answer: 15.62 Correct answer: 20.83")
    # a version that claims to fix t=2 but does not reproduce the stated value is refused; one that does replaces v1
    wrong = {**v1, "sql": "SELECT id, amt / 10.0 AS amount_units FROM things_a", "fixes": "t=2: 20.83"}
    assert L.propose_view({**wrong, "fixes": "t=2: 99"}, 2)[0] is False            # the value is not in the feedback
    assert L.propose_view(wrong, 2)[0] and verify(2) == ["v_a v2: not verified"] and L.s["defs"]["v_a"]["active"] == 1
    right = {**v1, "sql": "SELECT id, CASE WHEN amt > 0 THEN amt / 100.0 END AS amount_units FROM things_a", "fixes": "t=2: 20.83"}
    assert L.propose_view(right, 2)[0] and verify(2) == ["v_a v3: verified, active"]
    L.record(3, [q(final, {"v_a": 3})], "20.83", True, "CORRECT!")
    # a later version that breaks the confirmed result of t=3 (and fixes nothing) is refused
    assert L.propose_view({**v1, "sql": "SELECT id, amt * 1.0 AS amount_units FROM things_a"}, 3)[0]
    assert verify(3) == ["v_a v4: not verified"] and "CONFIRMED" in L.version("v_a", 4)["result"]["why"]
    # rollback: version 5 passes its probes but graded results through it are worse than through version 3
    L.record(4, [q(final, {"v_a": 3})], "20.83", True, "CORRECT!")
    L.s["tests"] = []                                                            # (no replay evidence left to stop it)
    assert L.propose_view({**v1, "sql": "SELECT id, amt / 50.0 AS amount_units FROM things_a"}, 4)[0] and verify(4) == ["v_a v5: verified, active"]
    assert L.record(5, [q(final, {"v_a": 5})], "1", False, "INCORRECT.") == []
    msgs = L.record(6, [q(final, {"v_a": 5})], "1", False, "INCORRECT.")
    assert msgs and "ROLLED BACK" in msgs[0] and L.s["defs"]["v_a"]["active"] is None
    assert verify(7) == ["v_a v3: verified, active"] and L.version("v_a", 5)["status"] == "rolled_back"


def test_semantic_nudges_prose_about_uncovered_fields(tmp_path: Any) -> None:
    from swm2.clb.semantic import Layer
    st = Stores(tmp_path, {"map": 500, "knowledge": 500, "skills": 100})
    st.arch = {"semantic", "cover"}
    m = MemoryTools(st, 3, max_writes=20, history=[])
    assert m.map_set(None, {"entity": "things_a", "text": "things_a(id INTEGER, amt INTEGER, flag TEXT)"}).ok
    r = m.know_set(None, {"key": "amounts", "text": "things_a.amt is stored in hundredths; divide by 100."})
    assert r.ok and "no canonical view covers" in r.observation and "things_a.amt" in r.observation
    assert "amounts: things_a.amt" in Layer(st).status_text()
    assert Layer(st).propose_view({"name": "v_things_a", "base": "things_a", "sql": "SELECT id, amt / 100.0 AS amount_units FROM things_a",
                                   "fields": "id = k\namount_units = units [replaces amt]", "checks": ""}, 3)[0]
    r = m.know_set(None, {"key": "amounts", "text": "things_a.amt is stored in hundredths; divide by 100."})
    assert r.ok and "no canonical view" not in r.observation


def test_repair_search_profile_and_misread_hold(tmp_path: Any, monkeypatch: Any) -> None:
    """Round 8: the system reads the schema and profiles a touched entity by probe; after a rejection that states the
    value it finds, with ONE batched probe, the reading that reproduces it and makes it a view version with a trap
    entry; a raw read is then held; a result read off wrongly is classified and its recurrence held once."""
    from swm2.clb import repair as RP
    cls = S.make_system_class(Base, Resp, Ev)
    env = _SqlEnv()
    env.db.executescript("CREATE TABLE goods(id INTEGER, price INTEGER, price_new INTEGER, stock INTEGER);"
                         "INSERT INTO goods VALUES (1, 1000, 1100, 50), (2, 2000, 2300, 0), (3, 3000, 3900, 70), (4, 500, 520, 20);")
    act = lambda plan, a, c: json.dumps({"plan": plan, "uses": [], "action": a, "content": c})  # noqa: E731
    script = [
        act("look", "QUERY", "SELECT round(avg(price), 2) AS m FROM goods"), act("done", "ANSWER", "1625.0"), "nothing",
        act("raw again", "QUERY", "SELECT max(price) AS m FROM goods"),                                   # held
        act("canonical", "QUERY", "SELECT max(price_from_price_new) AS m FROM v_goods_fix"), act("done", "ANSWER", "3900"), "nothing",
        act("list", "QUERY", "SELECT id, stock FROM goods ORDER BY id"), act("done", "ANSWER", "140"), "nothing",
        act("count", "QUERY", "SELECT count(*) AS n FROM goods"), act("done", "ANSWER", "77"), act("done", "ANSWER", "4")]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="semantic,repair,sysprofile", code_skills="off")
    sysm.llm._base = 0.0

    def serve(iid: str, text: str, feedback: str, nxt: Any) -> list[str]:
        kinds = []
        while True:
            r = sysm.respond(Q(text, iid))
            kinds.append(("probe" if (r.metadata or {}).get("probe") else r.action.action))
            if r.action.action == "ANSWER":
                sysm.observe(Obs(feedback, instance_complete=True), nxt)
                return kinds
            sysm.observe(Obs(env.run(r.action.content), instance_complete=False))

    # request 1: after the first working action the system reads the schema and profiles the touched entity
    assert serve("i1", "what is the mean price of the goods on offer, to two places?", "Question 1: INCORRECT.\nYour answer: 1625.0\nCorrect answer: 1955.0\nx", Q("n", "i2")) == [
        "QUERY", "probe", "probe", "ANSWER"]
    rp = sysm.stores.state["sem"]["rep"]
    assert set(rp["schema"]) == {"goods", "things_a", "things_b"} and rp["profile"]["goods"]["n"] == 4
    assert any(c["kind"] == "lookalike" and c["fields"] == ["price", "price_new"] for c in rp["cands"])
    assert rp["jobs"][0]["want"] == "1955.0" and rp["jobs"][0]["cols"] == ["m"] and "OPEN HYPOTHESES" in sysm.stores.render()
    # request 2: ONE batched probe finds the single reading; it is a view version and a trap entry; the raw read is held
    kinds = serve("i2", "what is the highest price?", "CORRECT!", Q("n", "i3"))
    assert kinds == ["probe", "QUERY", "ANSWER"], (kinds, sysm.stores.state["sem"]["rep"]["log"], env.sent[-3:])
    L = sysm.stores.state["sem"]
    v = L["defs"]["v_goods_fix"]["versions"][-1]
    assert L["defs"]["v_goods_fix"]["active"] == v["v"] and v["origin"] == "repair" and "price_new AS price_from_price_new" in v["sql"]
    assert v["uses"] == [[2, True]] and L["traps"]["r1_goods"]["status"] == "verified" and L["holds"][0]["outcome"] == "changed"
    assert L["rep"]["log"][0]["class"] == "repaired" and L["rep"]["log"][0]["kind"] == "field" and L["rep"]["log"][0]["probes"] == 1
    assert L["rep"]["readings"][0]["uses"] == [[2, True]] and env.sent[-1].startswith("WITH v_goods_fix AS (")
    mem = sysm.stores.render()
    assert "READINGS THE SYSTEM FOUND" in mem and "goods.price_new in place of goods.price" in mem and "v_goods_fix" in mem
    # request 3: the stated value stood in the result -> a mis-read, no search
    assert serve("i3", "how much stock has the first of the goods?", "INCORRECT.\nYour answer: 140\nCorrect answer: 50", Q("n", "i4")) == ["QUERY", "ANSWER"]
    L = sysm.stores.state["sem"]
    assert L["rep"]["misreads"][-1]["class"] == "not_in_result" and not L["rep"]["jobs"]
    # request 4: the same way of reading off is about to recur -> held once
    assert serve("i4", "how many goods are there?", "CORRECT!", None) == ["QUERY", "ANSWER"]
    L = sysm.stores.state["sem"]
    assert L["rep"]["holds"] == [{"t": 4, "key": "misread:not_in_result"}] and L["holds"][-1]["verdict"] is True and not fake.script
    assert sysm.get_run_artifacts()["stores"]["sem"]["rep"]["probes"] == {"schema": 1, "profile": 1, "repair": 1}
    # pure functions: competing readings are told apart by what a later action goes through
    r = {"kind": "scale", "entity": "goods", "field": "price", "k": 0.01}
    assert RP.goes_through(r, "SELECT avg(price) / 100.0 FROM goods") and not RP.goes_through(r, "SELECT avg(price) FROM goods")
    assert RP.goes_through({"kind": "present", "entity": "goods", "field": "stock"}, "SELECT count(*) FROM goods WHERE stock > 0")
    assert RP.classify_misread("12.346", "12.35", ["a"], [["12.3456"]]) == "format" and RP.weak("3") and not RP.weak("3.5")
    assert RP.classify_misread("7", "5", ["id", "n"], [["1", "5"], ["2", "7"]]) == "wrong_row"


def test_archive_solves_by_probe_shows_examples_reads_the_cell_and_survives_a_change(tmp_path: Any, monkeypatch: Any) -> None:
    """Round 9: a rejected request becomes an open test; the solver's candidates are run by ONE batched probe at the
    start of the next request and only a reproducing one enters the archive; verified queries are shown as worked
    examples; a final result after a larger result is held once and the cell of a one-cell query is what is
    submitted; after a change the structure is read, broken queries are carried and re-derived, the rest re-run."""
    from swm2.clb import archive as AR
    cls = S.make_system_class(Base, Resp, Ev)
    env = _SqlEnv()
    act = lambda plan, a, c: json.dumps({"plan": plan, "uses": [], "action": a, "content": c})  # noqa: E731
    cand = lambda *qs: json.dumps({"candidates": [{"test": i, "reading": "r", "sql": q} for i, q in qs]})  # noqa: E731
    script = [
        act("count", "QUERY", "SELECT count(*) AS n FROM things_a"), act("done", "ANSWER", "4"), "nothing",
        cand((1, "SELECT 3"), (1, "SELECT count(*) FROM things_a WHERE amt > 0 AND id < 4"), (1, "SELECT count(*) FROM things_a WHERE flag = 'true'")),
        act("list", "QUERY", "SELECT a.id, a.amt, a.flag, b.id AS id2, b.amt AS amt2 FROM things_a a, things_b b ORDER BY 1, 4"), act("done", "ANSWER", "52.5"),      # held: a larger result
        act("one cell", "QUERY", "SELECT sum(amt) AS s FROM things_b"), act("done", "ANSWER", "52.50"), "nothing",
        act("look", "QUERY", "SELECT name FROM sqlite_master"), act("q", "QUERY", "SELECT max(amt) AS m FROM things_b"), act("done", "ANSWER", "40"), "nothing",
        cand((1, "SELECT count(*) FROM things_a WHERE is_on = 'true'")),
        act("q", "QUERY", "SELECT min(amt) AS m FROM things_b"), act("done", "ANSWER", "77"), act("done", "ANSWER", "12.5")]
    fake = FakeLLM(script)
    import swm.llm
    monkeypatch.setattr(swm.llm, "LLMClient", lambda *a, **k: fake)
    sysm = cls(model="ds-flash", root=str(tmp_path), run_id="t", arch="archive", code_skills="off")
    sysm.llm._base = 0.0

    def serve(iid: str, text: str, feedback: str, nxt: Any) -> list[str]:
        kinds = []
        while True:
            r = sysm.respond(Q(text, iid))
            kinds.append(("probe" if (r.metadata or {}).get("probe") else r.action.action))
            if r.action.action == "ANSWER":
                sysm.observe(Obs(feedback, instance_complete=True), nxt)
                return kinds + [r.action.content]
            sysm.observe(Obs(env.run(r.action.content), instance_complete=False))

    frame = "\nYou may run queries against the persistent environment before the final result."
    assert serve("i1", "how many of the things in set a are switched on?" + frame, "Question 1: INCORRECT.\nYour answer: 4\nCorrect answer: 3\nx", Q("n", "i2")) == ["QUERY", "ANSWER", "4"]
    ar = sysm.stores.state["archive"]
    t1 = ar["tests"][0]
    assert t1["status"] == "open" and t1["value"] == "3" and len(ar["pending"]) == 2 and "REFUSED" in t1["tries"][0]["got"]
    # request 2: one batched probe; the reproducing candidate is the solution; the example is shown; the cell is submitted
    kinds = serve("i2", "what do the amounts of the things in set b add up to?" + frame, "CORRECT!", Q("n", "i3"))
    assert kinds == ["probe", "probe", "QUERY", "QUERY", "ANSWER", "52.5"], kinds
    assert t1["status"] == "solved" and t1["sql"].endswith("flag = 'true'") and "steps" not in t1 and not ar["pending"]
    first = next(m for p, ms in fake.calls if p == "act" for m in ms[1:2] if "set b" in m["content"])["content"]
    assert "WORKED EXAMPLES" in first and "flag = 'true'" in first and "value: 3" in first
    row = sysm.instance_log[-1]
    assert row["arc"]["hold"] and row["arc"]["final"] == "cell" and row["arc"]["examples"] == [1] and row["arc"]["probes"] == ["schema", "solve"]
    t2 = ar["tests"][1]
    assert t2["status"] == "solved" and t2["sql"] == "SELECT sum(amt) AS s FROM things_b" and t2["source"] == "accepted"
    # the change: one field is renamed; the structure is read, the query that names it is carried, the other re-run
    env.db.execute("ALTER TABLE things_a RENAME COLUMN flag TO is_on")
    env.db.execute("ALTER TABLE things_b RENAME COLUMN flag TO is_on")
    kinds = serve("i3", "NOTICE: the database schema has changed.\nwhat is the largest amount among the things in set b?" + frame, "CORRECT!", Q("n", "i4"))
    assert kinds == ["probe", "probe", "QUERY", "QUERY", "ANSWER", "40.0"], kinds
    assert ar["stage"] == 1 and t1["status"] == "open" and t1["carried"] and "flag" in t1["broke"] and t2["survived"] and t2["vstage"] == 1
    assert "NOTICE" not in ar["tests"][2]["q"] and len(ar["pending"]) == 1
    # request 4: the carried test is re-derived on the new structure; a final result that differs from the cell is held
    kinds = serve("i4", "what is the smallest amount among the things in set b?" + frame, "CORRECT!", None)
    assert kinds == ["probe", "QUERY", "ANSWER", "12.5"], kinds
    assert t1["status"] == "solved" and "is_on" in t1["sql"] and t1["vstage"] == 1 and sysm.instance_log[-1]["arc"]["diff_hold"]
    ex = sysm.get_run_artifacts()["stores"]["archive"]
    assert ex["solved_by_solver"] == 0 and ex["carried_resolved"] == 1 and ex["survived_change"] == 1 and ex["solved_own_query"] == 3
    assert ex["counts"]["solve_probes"] == 2 and ex["counts"]["schema_probes"] == 2 and ex["counts"]["recheck_probes"] == 1 and not fake.script
    # pure functions
    assert AR.agrees("12.3456", "12.35") and not AR.agrees("12.36", "12.3") and AR.agrees("1234.0", "1234") and not AR.agrees("1235", "1234")
    assert AR.agrees("FENDER", "Fender") and AR.weak("7") and not AR.weak("7.5")
    assert AR.lint("SELECT count(*) FROM t WHERE x > 5254", "5254", "how many?") and not AR.lint("SELECT count(*) FROM t WHERE y < 2015", "5254", "before 2015?")
    assert AR.own_solution("SELECT a, b FROM t", "a | b\n--+--\n1 | 7\n2 | 9", "9") == ('SELECT "b" FROM (SELECT a, b FROM t) LIMIT 1 OFFSET 1', True)
    assert AR.culprits("table c5r1k0 has 2 values for 1 columns", [("c5r1k0", "x"), ("c6r1k0", "y")]) == ["c5r1k0"]
    assert AR.verdict_of(1, "9623.0", "96.23")[1].count("10^2") == 1
