"""Block-level learner (``swm2.learner.block``), unit level: rulebook tools, evidence classes, budget, material."""
from __future__ import annotations

import json

from swm2.knowledge.schema import approx_tokens
from swm2.learner import block as B


def _rec(i: int, score: float, decision: str, reason: str | None = None, payee: str = "PAY-1") -> dict:
    tr = [{"action": "get_case", "args": {"case_id": f"C-{i}"}, "ok": True,
           "observation": json.dumps({"case_id": f"C-{i}", "kind": "transfer", "payee_id": payee, "amount": 10.5 * i})},
          {"action": "read_docs", "args": {"doc": "policy"}, "ok": True, "observation": "Policy text. " * 20},
          {"action": decision, "args": {"case_id": f"C-{i}", **({"reason": reason} if reason else {})}, "ok": True,
           "observation": "done"},
          {"action": "finish", "args": {}, "ok": True, "observation": "{\"accepted\": true}"}]
    return B.episode_record(evidence_id=f"env:ep{i:04d}", t=i, instruction=f"Current timestamp: {i}\n\nDecide case C-{i}.",
                            transitions=tr, score=score, is_read=lambda n, a: n.startswith(("get_", "read_")))


def _book(recs: list[dict], budget: int = 900, max_writes: int = 12) -> tuple[B.Rulebook, dict]:
    st = B.new_state()
    hist: list = []
    return B.Rulebook(st, {r["id"]: r for r in recs}, budget_tokens=budget, max_writes=max_writes, block=1,
                      history=hist), st


W1 = [{"field": "kind", "op": "=", "value": "transfer"}, {"field": "payee_id", "op": "=", "value": "PAY-1"}]


def test_evidence_class_is_computed_from_all_graded_episodes_not_from_citations():
    recs = [_rec(1, 1.0, "deny_case", "restricted"), _rec(2, 0.0, "approve_case", payee="PAY-2"),
            _rec(3, 1.0, "approve_case", payee="PAY-3"), _rec(4, 1.0, "deny_case", "restricted")]
    book, st = _book(recs)
    a = {"applies_to": "transfer to payee PAY-1", "rule": "deny_case reason=restricted", "when": W1,
         "decision_action": "deny_case", "decision_args": {"reason": "restricted"}}
    r = book.rule_set(None, a)                                   # no evidence cited: the check finds it
    assert r.ok and st["rules"]["R1"]["status"] == "settled" and st["rules"]["R1"]["n_support"] == 2
    assert st["rules"]["R1"]["evidence"] == ["env:ep0001", "env:ep0004"]
    # one full score for the decision inside the situation is a best guess, not a settled rule
    w2 = [{"field": "payee_id", "op": "=", "value": "PAY-2"}]
    r = book.rule_set(None, {**a, "applies_to": "PAY-2", "when": w2})
    assert r.ok and st["rules"]["R2"]["status"] == "tentative" and "settled needs 2" in r.observation
    # citing full-score episodes does not settle a rule whose own situation holds none for its decision
    r = book.rule_set(None, {**a, "applies_to": "PAY-2 again", "when": w2, "evidence": ["env:ep0001", "env:ep0004"]})
    assert r.ok and st["rules"]["R3"]["status"] == "tentative"
    # no conditions / no decision call / an unknown decision tool: refused, nothing is written unchecked
    assert not book.rule_set(None, {"applies_to": "x", "rule": "y", "evidence": ["env:ep0001"]}).ok
    assert not book.rule_set(None, {**a, "decision_action": ""}).ok
    r = book.rule_set(None, {**a, "applies_to": "PAY-3", "when": [{"field": "payee_id", "op": "=", "value": "PAY-3"}],
                             "decision_action": "escalate_case", "decision_args": {}})
    assert not r.ok and "took another decision and scored 100" in r.observation     # PAY-3's approve scored 100
    assert not book.rule_set(None, {**a, "when": [{"field": "kind", "op": "~", "value": "x"}]}).ok
    assert sorted(st["rules"]) == ["R1", "R2", "R3"]
    assert "(tentative)" in B.rule_line(st["rules"]["R2"]) and "(tentative)" not in B.rule_line(st["rules"]["R1"])


def test_writes_are_checked_evidence_ids_lengths_budget_and_count():
    recs = [_rec(1, 1.0, "deny_case", "restricted")]
    book, st = _book(recs, budget=approx_tokens(B.HEADER) + 40, max_writes=3)
    ok = {"applies_to": "a", "rule": "b", "evidence": ["env:ep0001"], "when": W1, "decision_action": "deny_case"}
    assert not book.rule_set(None, {**ok, "evidence": ["env:ep0099"]}).ok          # unknown evidence
    assert not book.rule_set(None, {**ok, "rule": "x" * (B.RULE_CHARS + 1)}).ok    # too long
    assert not book.rule_set(None, {**ok, "rule_id": "R9"}).ok                    # replace of a rule that is not there
    assert st["rules"] == {} and st["version"] == 0 and book.writes == 0
    assert book.rule_set(None, ok).ok
    big = book.rule_set(None, {**ok, "rule": "y" * 300})
    assert not big.ok and "budget" in big.observation and list(st["rules"]) == ["R1"]   # over the token budget
    assert book.rule_set(None, {**ok, "rule_id": "R1", "rule": "c"}).ok and st["rules"]["R1"]["rule"] == "c"
    assert book.rule_retire(None, {"rule_id": "R1", "reason": "refuted"}).ok and st["rules"] == {}
    assert st["retired"][-1]["id"] == "R1" and st["version"] == 3
    assert not book.rule_set(None, ok).ok                                          # write budget (3) used up
    assert [h["op"] for h in book.history] == ["add", "replace", "retire"]


def test_render_is_empty_without_rules_and_never_over_budget():
    assert B.render({}) == "" and B.rulebook_tokens({}) == 0
    rules = {f"R{i}": {"id": f"R{i}", "applies_to": "s" * 100, "rule": "d" * 200, "not_when": "",
                       "status": "settled" if i % 2 else "tentative"} for i in range(1, 30)}
    text = B.render(rules, 900)
    assert approx_tokens(text) <= 900 and text.startswith(B.HEADER) and "more rules not shown" in text
    lines = [x for x in text.splitlines() if x.startswith("- [")]
    assert len(lines) >= 8
    assert all("(tentative)" not in x for x in lines[:5])                           # settled rules first
    assert "request itself explicitly specifies" in B.HEADER and "ONLY inside" in B.HEADER


def test_material_holds_only_request_actions_observations_and_scores(tmp_path):
    recs = [_rec(i, float(i % 2), "approve_case" if i % 2 else "deny_case", None if i % 2 else "restricted",
                 payee=f"PAY-{i % 3}") for i in range(1, 9)]
    state: dict = {}
    for r in recs[:4]:
        assert B.add_episode(tmp_path, state, r) <= 4
    out = B.run_block(tmp_path, state, None, domain="bank", budget_tokens=900, max_turns=3, max_tool_calls=5,
                      max_tokens=100, max_writes=3)
    assert out["block"] == 1 and out["stopped"] == "no learner" and state["l2_block"]["pending"] == []
    for r in recs[4:]:
        B.add_episode(tmp_path, state, r)
    st = state["l2_block"]
    loaded = [B.load_record(tmp_path, i) for i in st["episodes"]]
    text, ex = B.build_material(loaded[4:], loaded[:4], st, domain="bank", budget_tokens=900)
    assert ex["ep_example"] == "env:ep0008"
    assert text.count("SCORE ") == 4                                                 # the block in full: 4 episodes
    table = [x for x in text.splitlines() if x.startswith(("[env:ep", "*[env:ep")) and "SCORE" not in x]
    assert len(table) == 8 and sum(x.startswith("*") for x in table) == 4            # every graded request, one line
    assert "payee_id=PAY-2" in text and "deny_case(reason=restricted)" in text
    assert text.count(("Policy text. " * 20).strip()) == 1 and "(document D1)" in text   # a document is shown once
    assert set(loaded[0]) == {"id", "t", "instruction", "score", "steps"}            # nothing else is stored
    assert set(loaded[0]["steps"][0]) == {"action", "args", "ok", "obs", "read"}


def test_a_session_runs_over_exactly_the_pending_episodes_and_a_failed_one_is_retried(tmp_path):
    from swm2.core.fakes import ScriptedBlockLearner

    class Flaky(ScriptedBlockLearner):
        fail = 1

        def chat(self, messages, **kw):
            if self.fail:
                self.fail -= 1
                raise RuntimeError("api down")
            return super().chat(messages, **kw)
    recs = [_rec(i, 0.0 if i in (2, 5) else 1.0, "deny_case" if i == 1 else "approve_case") for i in range(1, 7)]
    state: dict = {}
    llm = Flaky()
    kw = dict(domain="bank", budget_tokens=900, max_turns=3, max_tool_calls=6, max_tokens=500, max_writes=4)
    for r in recs[:3]:
        B.add_episode(tmp_path, state, r)
    s1 = B.run_block(tmp_path, state, llm, **kw)
    assert s1["episodes"] == ["env:ep0001", "env:ep0002", "env:ep0003"] and s1["attempts"] == 2
    assert s1["stopped"] == "final" and s1["ops"] == {"rule_set": 1} and state["l2_block"]["rules"]["R1"]["evidence"] == ["env:ep0002"]
    for r in recs[3:]:
        B.add_episode(tmp_path, state, r)
    s2 = B.run_block(tmp_path, state, llm, flush=True, **kw)
    assert s2["block"] == 2 and s2["episodes"] == ["env:ep0004", "env:ep0005", "env:ep0006"] and s2["flush"]
    assert state["l2_block"]["n_blocks"] == 2 and sorted(state["l2_block"]["rules"]) == ["R1", "R2"]
    assert B.run_block(tmp_path, state, llm, **kw)["stopped"] == "empty"            # nothing pending: no session
    d = json.loads((tmp_path / "rules" / "blocks" / "b002.json").read_text())
    assert "*[env:ep0005]" in d["material"] and "[env:ep0002]" in d["material"] and "R1" in d["material"]
    hist = [json.loads(x) for x in (tmp_path / "rules" / "history.jsonl").read_text().splitlines()]
    assert [(h["block"], h["op"]) for h in hist] == [(1, "add"), (2, "add")]
