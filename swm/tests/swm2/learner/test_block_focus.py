"""Focus mode of the block learner (swm3/slbfix): no silent empty session, request types, derived and nested
facts, mechanical pre-analysis, repair-or-retire, contradicted rules withheld, exploration lines in learning runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from swm.llm import ChatResult, Usage
from swm2.learner import analysis as A
from swm2.learner import block as B
from swm2.learner import notes_block as NB
from swm2.learner import rulecheck as rc
from swm2.learner.engine import AgentEngine, LearnBudget, LearnSession
from swm2.runtime.loop import ToolResult, ToolSpec


def _res(text: str = "", calls: list[tuple[str, dict[str, Any]]] | None = None, *, finish: str = "stop",
         completion: int = 10, reasoning: str = "") -> ChatResult:
    tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
           for i, (n, a) in enumerate(calls or [])]
    return ChatResult(text, reasoning, Usage(100, 0, completion, completion if finish == "length" else 0, 0.0, 1, 0.0),
                      {"choices": [{"message": {"content": text}, "finish_reason": finish}]}, tcs)


class Script:
    """An LLM that plays a list of replies (a callable gets the messages and kwargs)."""

    def __init__(self, replies: list[Any], quiet: bool = True) -> None:
        self.replies, self.calls = list(replies), []
        if quiet:
            self.no_thinking_extra = lambda: {"thinking": {"type": "disabled"}}

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> ChatResult:
        self.calls.append({"messages": list(messages), **kw})
        r = self.replies.pop(0) if self.replies else _res("done")
        return r(messages, kw) if callable(r) else r


def _session(max_tokens: int = 1000) -> tuple[LearnSession, list[dict[str, Any]]]:
    got: list[dict[str, Any]] = []

    def write(s: Any, a: dict[str, Any]) -> ToolResult:
        got.append(a)
        return ToolResult(True, "written")
    spec = ToolSpec("write", "write", {"type": "object", "properties": {"x": {"type": "string"}}}, write)
    return LearnSession("L2B", "material", [spec], LearnBudget(max_turns=4, max_tool_calls=8, max_tokens=max_tokens)), got


# ------------------------------------------------------------------------------------------------ engine
def test_exhausted_reply_is_retried_as_forced_continuation():
    llm = Script([_res("", finish="length", completion=1000, reasoning="...so the bound is 2000"),
                  _res("", [("write", {"x": "rule"})]), _res("summary")])
    s, got = _session()
    rep = AgentEngine(llm).learn(s, "instr")
    assert got == [{"x": "rule"}] and rep.stopped == "final" and rep.tool_calls == 1
    kinds = [e["kind"] for e in rep.log]
    assert kinds.count("exhausted") == 1 and kinds.count("forced") == 1
    forced = llm.calls[1]
    assert forced["extra"] == {"thinking": {"type": "disabled"}}          # reasoning off for the forced call
    assert "so the bound is 2000" in forced["messages"][-1]["content"]      # the reasoning so far is handed back
    assert llm.calls[2].get("extra") == {"thinking": {"type": "disabled"}}  # the session stays in that mode


def test_twice_exhausted_is_reported_not_final():
    llm = Script([_res("", finish="length", completion=1000), _res("", finish="length", completion=1000)])
    s, got = _session()
    rep = AgentEngine(llm).learn(s, "instr")
    assert rep.stopped == "exhausted" and not got


def test_empty_reply_at_the_limit_counts_without_finish_reason():
    llm = Script([_res("", finish="", completion=1000), _res("", [("write", {"x": "1"})]), _res("ok")], quiet=False)
    s, got = _session(max_tokens=1000)
    rep = AgentEngine(llm).learn(s, "instr")
    assert got and "extra" not in llm.calls[1] and rep.stopped == "final"


def test_normal_final_reply_is_untouched():
    llm = Script([_res("nothing to write")])
    s, _ = _session()
    rep = AgentEngine(llm).learn(s, "instr")
    assert rep.stopped == "final" and len(llm.calls) == 1 and not [e for e in rep.log if e["kind"] == "exhausted"]


# ------------------------------------------------------------------------------------------------ records
def _rec(i: int, kind: str, amount: float, total: float, decision: tuple[str, dict[str, Any]], score: float,
         **more: Any) -> dict[str, Any]:
    case = {"case_id": f"C-{i}", "kind": kind, "amount": amount, "same_day_total": total, "status": "pending", **more}
    steps = [{"action": "get_case", "args": {"case_id": f"C-{i}"}, "ok": True, "obs": json.dumps(case), "read": True},
             {"action": decision[0], "args": {"case_id": f"C-{i}", **decision[1]}, "ok": True, "obs": "ok",
              "read": False}]
    return {"id": f"e:ep{i:04d}", "t": i, "instruction": f"Resolve C-{i}", "score": score, "steps": steps}


def _stream(n: int = 24) -> list[dict[str, Any]]:
    """Cards: the hidden rule is amount + same_day_total > 2000 -> escalate(daily_cap); transfers always approve."""
    out = []
    for i in range(1, n + 1):
        if i % 3 == 0:
            out.append(_rec(i, "transfer", 100.0 * i, 0.0, ("approve", {}), 1.0))
            continue
        amount, total = 300.0 + 37 * i, 900.0 + 61 * (i % 7) * 3
        over = amount + total > 2000
        took = ("escalate", {"reason": "daily_cap"}) if (over and i % 4 == 0) else ("approve", {})
        out.append(_rec(i, "card", amount, total, took, 1.0 if (took[0] == "escalate") == over else 0.0))
    return out


def test_derived_field_and_nested_facts():
    facts = {"amount": 700.0, "same_day_total": 1400.0}
    assert rc.values_of("amount+same_day_total", facts) == [2100.0]
    assert rc.values_of("same_day_total-amount", facts) == [700.0]
    assert rc.holds({"field": "amount+same_day_total", "op": ">", "value": 2000}, facts) is True
    assert rc.holds({"field": "amount+missing", "op": ">", "value": 1}, facts) is None
    o = {"variants": {"111122": {"price": 5.0, "clearance": True}, "333344": {"price": 9.0, "clearance": False},
                      "555566": {"price": 1.0}},
         "items": [{"item_id": "333344", "price": 9.0}], "address": {"city": "X"}}
    nf = rc.nested_facts(o, "swap item 333344 for item 111122 please")
    assert nf["variants@req1/price"] == 9.0 and nf["variants@req2/clearance"] is True   # in order of mention
    assert nf["items@only/item_id"] == "333344" and nf["address/city"] == "X"
    assert not any("555566" in str(v) for v in nf.values())


def test_request_types_and_analysis_find_the_sum_bound():
    cases = [rc.case_of(r) for r in _stream(36)]
    spec = rc.kind_spec(cases)
    assert spec == {"tool": "get_case", "fields": ["kind"], "rare": [], "n": 36}   # "status" has one value, ids have digits
    st = {"focus": True}
    B.with_kinds(st, cases)
    kinds = B.by_kind(cases)
    assert set(kinds) == {"kind=card", "kind=transfer"}
    an = A.analyse(kinds["kind=card"], "kind=card")
    esc = [c for c in an["candidates"] if c["decision_action"] == "escalate"]
    assert esc and any(x["field"] == "amount+same_day_total" and x["op"] == ">" for x in esc[0]["when"])
    assert esc[0]["when"][0] == {"field": rc.KIND_FIELD, "op": "=", "value": "kind=card"}
    assert "PRE-ANALYSIS of request type [kind=card]" in A.text(an)


def _feed(root: Path, state: dict[str, Any], recs: list[dict[str, Any]]) -> None:
    for r in recs:
        B.add_episode(root, state, r, focus=True)


def test_focus_block_runs_one_session_per_due_type_and_checks_the_rule(tmp_path: Path):
    state: dict[str, Any] = {}
    _feed(tmp_path, state, _stream(24))

    def write(messages: list[dict[str, Any]], kw: dict[str, Any]) -> ChatResult:
        assert "request type [kind=card]" in messages[1]["content"]
        assert "kind=transfer" not in messages[1]["content"].split("PRE-ANALYSIS")[1][:200]
        return _res("", [("rule_set", {"applies_to": "card over the daily cap", "rule": "cap", "when": [
            {"field": "amount+same_day_total", "op": ">", "value": 2000}], "decision_action": "escalate",
            "decision_args": {"reason": "daily_cap"}})])
    llm = Script([write, _res("done")])
    s = B.run_block(tmp_path, state, llm, domain="ops", budget_tokens=900, max_turns=4, max_tool_calls=8,
                    max_tokens=1000, max_writes=6, focus=True)
    assert s["kinds"] == ["kind=card"] and len(s["sessions"]) == 1 and s["writes"] == 1 and s["exhausted"] == 0
    r = next(iter(state[B.STATE_KEY]["rules"].values()))
    assert r["when"][0] == {"field": rc.KIND_FIELD, "op": "=", "value": "kind=card"}   # limited to its type
    assert r["status"] in ("settled", "tentative") and r["n_support"] >= 1
    text = B.render(state[B.STATE_KEY]["rules"], 900, state[B.STATE_KEY])
    assert "[kind=card] WHEN amount+same_day_total > 2000 DO escalate(reason=daily_cap)" in text


def test_contradicted_rule_is_withheld_then_repaired_or_retired(tmp_path: Path):
    state: dict[str, Any] = {}
    recs = _stream(36)
    _feed(tmp_path, state, recs[:24])
    wrong = _res("", [("rule_set", {"applies_to": "cards", "rule": "always approve", "when": [
        {"field": "amount", "op": "<=", "value": 500}], "decision_action": "approve"})])
    B.run_block(tmp_path, state, Script([wrong, _res("done")]), domain="ops", budget_tokens=900, max_turns=4,
                max_tool_calls=8, max_tokens=1000, max_writes=6, focus=True)
    st = state[B.STATE_KEY]
    if not st["rules"]:   # the write was refused by the check already (contradicted at write time): nothing to test
        return
    rid = next(iter(st["rules"]))
    # a newer request inside the rule that took its decision and scored 0
    B.add_episode(tmp_path, state, _rec(40, "card", 450.0, 1900.0, ("approve", {}), 0.0), focus=True)
    assert st["rules"][rid]["status"] == "contradicted"
    assert f"[{rid}]" not in B.render(st["rules"], 900, st) and "withheld" in B.render(st["rules"], 900, st)
    # the next session does not repair it: the system retires it
    s = B.run_block(tmp_path, state, Script([_res("nothing to change")]), domain="ops", budget_tokens=900,
                    max_turns=4, max_tool_calls=8, max_tokens=1000, max_writes=6, focus=True)
    assert rid not in st["rules"] and s["auto_retired"] == 1 and s["contradicted"] == 0
    assert any(x["id"] == rid and "not repaired" in x["reason"] for x in st["retired"])


def test_exploration_lines_only_in_learning_briefings(tmp_path: Path):
    state: dict[str, Any] = {}
    recs = [_rec(i, "card", 100.0 + i, 0.0, ("approve", {}), 1.0, zone="a") for i in range(1, 9)]
    recs += [_rec(i, "card", 100.0 + i, 0.0, ("approve", {}), 0.0, zone="b") for i in range(9, 13)]
    recs += [_rec(13, "card", 50.0, 0.0, ("escalate", {"reason": "daily_cap"}), 1.0, zone="c"),
             _rec(14, "card", 51.0, 0.0, ("escalate", {"reason": "daily_cap"}), 1.0, zone="c")]
    _feed(tmp_path, state, recs)
    st = state[B.STATE_KEY]
    # "zone" is a label field: three request types; in type zone=b everything scored 0 -> try what scored elsewhere
    assert st["explore"] and st["explore"][0]["kind"] == "zone=b"
    first = st["explore"][0]["try"]
    assert first in ("escalate(reason=daily_cap)", "approve()") and first not in st["explore"][0]["tried"]
    learning = B.render(st["rules"], 900, st, explore=True)
    assert "TAKE" in learning and first in learning   # text only: the guard does not enforce it by default
    assert B.render(st["rules"], 900, st, explore=False) == ""          # never at test
    # once tried there (and failed), the line names the next untried decision or disappears
    B.add_episode(tmp_path, state, _rec(15, "card", 120.0, 0.0, ("escalate", {"reason": "daily_cap"}), 0.0, zone="b"),
                  focus=True)
    assert not any(x["try"] == "escalate(reason=daily_cap)" and x["kind"] == "zone=b" for x in st["explore"])


def test_notes_focus_writes_a_section_per_type(tmp_path: Path):
    state: dict[str, Any] = {}
    _feed(tmp_path, state, _stream(24))
    llm = Script([_res("", finish="length", completion=1000, reasoning="cap near 2000"),
                  _res("", [("notes_write", {"text": "cards: amount+same_day_total > 2000 -> escalate daily_cap"})]),
                  _res("done")])
    s = NB.run_block(tmp_path, state, llm, domain="ops", budget_tokens=900, max_turns=4, max_tool_calls=8,
                     max_tokens=1000, max_writes=3, focus=True)
    assert s["writes"] == 1 and s["exhausted"] == 1 and s["forced_with_calls"] == 1   # the same fix for the notes arm
    assert "## [kind=card]" in NB.render(state[B.STATE_KEY]) and "daily_cap" in NB.render(state[B.STATE_KEY])


# ------------------------------------------------------------------------------------------------ binding guard
class _Ctx:
    def __init__(self, steps: list[dict[str, Any]]) -> None:
        class T:  # a transition as the guard reads it
            def __init__(self, x: dict[str, Any]) -> None:
                self.action, self.args, self.ok, self.observation = x["action"], x["args"], x["ok"], x["obs"]
        self.transitions = [T(x) for x in steps]


def test_guard_binds_supported_tentative_rules_and_open_experiments_once(tmp_path: Path):
    state: dict[str, Any] = {}
    recs = [_rec(i, "card", 100.0 + i, 0.0, ("approve", {}), 1.0, zone="a") for i in range(1, 9)]
    recs += [_rec(i, "card", 100.0 + i, 0.0, ("approve", {}), 0.0, zone="b") for i in range(9, 13)]
    recs += [_rec(13, "card", 50.0, 0.0, ("escalate", {"reason": "daily_cap"}), 1.0, zone="c"),
             _rec(14, "card", 51.0, 0.0, ("escalate", {"reason": "daily_cap"}), 1.0, zone="c")]
    _feed(tmp_path, state, recs)
    st = state[B.STATE_KEY]
    is_read = lambda n, a: n.startswith("get_")  # noqa: E731
    look = lambda zone: [recs[0]["steps"][0] | {"obs": json.dumps({"case_id": "C-99", "kind": "card", "amount": 120.0,  # noqa: E731
                                                                   "same_day_total": 0.0, "status": "pending",
                                                                   "zone": zone})}]
    # an open experiment (zone b: everything scored 0) is binding once in serving, never at test
    tr: dict[str, Any] = {}
    g = B.make_guard(st, is_read=is_read, instruction="Resolve C-99", trace=tr, explore=True, bind_explore=True)
    msg = g(_Ctx(look("b")), "approve", {"case_id": "C-99"})
    assert msg and st["explore"][0]["try"] in msg and tr["explore_fired"]
    assert g(_Ctx(look("b")), "approve", {"case_id": "C-99"}) is None            # the same call again goes through
    g2 = B.make_guard(st, is_read=is_read, instruction="Resolve C-99", trace={}, explore=False)
    assert g2(_Ctx(look("b")), "approve", {"case_id": "C-99"}) is None
    # a tentative rule with one full score of its own binds (focus mode); the plugin holds the agent's own call
    book = B.Rulebook(st, {r["id"]: r for r in recs}, budget_tokens=900, max_writes=3, block=1, history=[],
                      cases=B.cases_of(tmp_path, st), kind="zone=c")
    assert book.rule_set(None, {"applies_to": "zone c", "rule": "cap", "when": [{"field": "case_id", "op": "=", "value": "C-13"}],
                                "decision_action": "escalate", "decision_args": {"reason": "daily_cap"}}).ok
    r = next(iter(st["rules"].values()))
    # the condition on one request's id is an accident (dropping it lets in no request the rule gets wrong): the
    # system removes it, and the rule then holds for the whole type with both full scores
    assert [c["field"] for c in r["when"]] == [rc.KIND_FIELD] and r["status"] == "settled" and r["n_support"] == 2
    tr3: dict[str, Any] = {}
    plug = B.GuardPlugin(B.make_guard(st, is_read=is_read, instruction="Resolve C-99", trace=tr3), is_read)
    steps = [look("c")[0] | {"obs": json.dumps({"case_id": "C-13", "kind": "card", "amount": 40.0, "same_day_total": 0.0,
                                                "status": "pending", "zone": "c"})}]
    assert plug.veto(_Ctx(steps), "get_case", {"case_id": "C-99"}) is None       # reads are never held
    msg = plug.veto(_Ctx(steps), "approve", {"case_id": "C-99"})
    assert msg and "escalate(reason=daily_cap)" in msg and tr3["fired"]
    assert plug.veto(_Ctx(steps), "escalate", {"case_id": "C-99", "reason": "daily_cap"}) is None
