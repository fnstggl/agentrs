"""Round 4 of the block learner: per-part facts and rules for multi-part requests with a checked combination rule,
the guard and the briefing built on them, mechanical removal of accidental conditions, plain-language notes after
refused writes, request types by intent."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from swm2.learner import block as B
from swm2.learner import rulecheck as rc

J = {"PAY-1": "UK", "PAY-2": "SG", "PAY-3": "AE"}


def _step(action: str, args: dict[str, Any], obs: Any, read: bool = True) -> dict[str, Any]:
    return {"action": action, "args": args, "ok": True, "obs": obs if isinstance(obs, str) else json.dumps(obs),
            "read": read}


def _single(i: int, payee: str, amount: float, dec: tuple[str, dict[str, Any]], score: float) -> dict[str, Any]:
    cid = f"TRF-{i}"
    return {"id": f"env:ep{i:04d}", "t": i, "instruction": f"Transfer case {cid}: decide it.", "score": score, "steps": [
        _step("get_case", {"case_id": cid}, {"case_id": cid, "kind": "transfer", "payee_id": payee, "amount": amount,
                                             "status": "pending"}),
        _step("get_payee", {"payee_id": payee}, {"payee_id": payee, "jurisdiction": J[payee]}),
        _step(dec[0], {"case_id": cid, **dec[1]}, "done", read=False), _step("finish", {}, "ok", read=False)]}


def _legs(i: int, legs: list[tuple[str, float]], dec: tuple[str, dict[str, Any]], score: float,
          look: tuple[str, ...] | None = None) -> dict[str, Any]:
    cid = f"TRF-{i}"
    steps = [_step("get_case", {"case_id": cid}, {
        "case_id": cid, "kind": "transfer", "status": "pending",
        "legs": [{"leg": n, "payee_id": p, "amount": a} for n, (p, a) in enumerate(legs, 1)]})]
    steps += [_step("get_payee", {"payee_id": p}, {"payee_id": p, "jurisdiction": J[p]})
              for p in (look if look is not None else [p for p, _ in legs])]
    steps += [_step(dec[0], {"case_id": cid, **dec[1]}, "done", read=False), _step("finish", {}, "ok", read=False)]
    return {"id": f"env:ep{i:04d}", "t": i, "instruction": f"Transfer case {cid} with alternatives.", "score": score,
            "steps": steps}


def _table(tmp_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    recs = []
    for i in range(1, 9):   # AE is a closed corridor (unpublished): approve scores 0 there, escalate 100
        recs.append(_single(i, "PAY-1" if i % 2 else "PAY-2", 100.0 * i, ("approve_case", {}), 1.0))
    recs += [_single(9, "PAY-3", 300.0, ("approve_case", {}), 0.0),
             _single(10, "PAY-3", 310.0, ("escalate_case", {"reason": "corridor_blocked"}), 1.0),
             _single(11, "PAY-3", 320.0, ("escalate_case", {"reason": "corridor_blocked"}), 1.0)]
    recs += [_legs(12, [("PAY-3", 500.0), ("PAY-1", 400.0)], ("execute_leg", {"leg": 1}), 0.0),
             _legs(13, [("PAY-3", 500.0), ("PAY-2", 400.0)], ("execute_leg", {"leg": 2}), 1.0),
             _legs(14, [("PAY-1", 500.0), ("PAY-3", 400.0)], ("execute_leg", {"leg": 1}), 1.0),
             _legs(15, [("PAY-3", 500.0), ("PAY-3", 400.0)], ("escalate_case", {"reason": "corridor_blocked"}), 1.0)]
    for i in (16, 17, 18):   # a second kind of request, so that `kind` is a label with two values
        recs.append({"id": f"env:ep{i:04d}", "t": i, "instruction": f"Card case TXN-{i}.", "score": 1.0, "steps": [
            _step("get_case", {"case_id": f"TXN-{i}"}, {"case_id": f"TXN-{i}", "kind": "card", "amount": 5.0 * i,
                                                        "status": "pending"}),
            _step("approve_case", {"case_id": f"TXN-{i}"}, "done", read=False), _step("finish", {}, "ok", read=False)]})
    state: dict[str, Any] = {}
    for r in recs:
        B.add_episode(tmp_path, state, r, focus=True)
    st = state[B.STATE_KEY]
    return st, B.cases_of(tmp_path, st), {r["id"]: r for r in recs}


def _book(st, by_id, cases, kind):
    return B.Rulebook(st, by_id, budget_tokens=2000, max_writes=12, block=1, history=[], cases=cases, kind=kind)


def test_parts_get_their_own_facts_and_only_their_own_lookups(tmp_path: Path):
    st, cases, _ = _table(tmp_path)
    c = next(x for x in cases if x["id"] == "env:ep0013")
    assert c["facts"][rc.KIND_FIELD] == "kind=transfer, with legs"
    assert st["part_kinds"]["kind=transfer, with legs"] == {
        "member": "legs", "pk": "kind=transfer", "unit": "leg", "alias": {},
        "lookups": {"jurisdiction": ["get_payee", "payee_id"]}}   # what to call for a leg when a rule needs it
    p1, p2 = rc.part_cases(c, "legs")
    assert (p1["facts"]["payee_id"], p1["facts"]["amount"], p1["facts"]["jurisdiction"]) == ("PAY-3", 500.0, "AE")
    assert (p2["facts"]["payee_id"], p2["facts"]["amount"], p2["facts"]["jurisdiction"]) == ("PAY-2", 400.0, "SG")
    assert p1["facts"]["get_case.amount"] == 500.0 and p1["facts"]["status"] == "pending"   # shared facts stay
    # a part whose own lookup was not made has no such fact (a rule on it does not hold there)
    skipped = rc.case_of(_legs(20, [("PAY-3", 500.0), ("PAY-1", 400.0)], ("execute_leg", {"leg": 2}), 1.0,
                               look=("PAY-1",)))
    q1, q2 = rc.part_cases(skipped, "legs")
    assert "jurisdiction" not in q1["facts"] and q2["facts"]["jurisdiction"] == "UK"


def test_combination_rule_is_checked_on_recorded_multi_part_cases_and_drives_briefing_and_guard(tmp_path: Path):
    st, cases, by_id = _table(tmp_path)
    single = _book(st, by_id, cases, "kind=transfer")
    assert single.rule_set(None, {"applies_to": "AE payee", "rule": "closed corridor",
                                  "when": [{"field": "jurisdiction", "op": "=", "value": "AE"}],
                                  "decision_action": "escalate_case",
                                  "decision_args": {"reason": "corridor_blocked"}}).ok
    assert single.rule_set(None, {"applies_to": "other payees", "rule": "open corridors",
                                  "when": [{"field": "jurisdiction", "op": "in", "value": ["UK", "SG"]}],
                                  "decision_action": "approve_case"}).ok
    kind = "kind=transfer, with legs"
    book = _book(st, by_id, cases, kind)
    assert "combine_set" in [t.name for t in book.tools()] and "combine_set" not in [t.name for t in single.tools()]
    # the proposal read off the recorded decisions is the documented combination
    view = B.parts_setup(st, kind, cases)
    cand = B.combo_candidate(B.combo_rows(st, kind, cases, view), B.by_kind(cases)["kind=transfer"], view)
    assert cand == {"mode": "first_pass", "decision_action": "execute_leg", "index_arg": "leg",
                    "pass_decision": "approve_case", "fallback": "part1"}
    # a wrong combination is refused with the cases that speak against it
    bad = book.combine_set(None, {**cand, "pass_decision": "escalate_case"})
    assert not bad.ok and "contradicted by graded multi-part requests" in bad.observation
    good = book.combine_set(None, cand)
    assert good.ok and st["combos"][kind]["status"] == "settled" and st["combos"][kind]["n_support"] == 3
    # the combination is not spent on the turn-0 briefing: it comes with the parts briefing of a request
    assert "execute_leg(leg=<the FIRST leg" not in B.render(st["rules"], 2000, st)
    assert "execute_leg(leg=<the FIRST leg" in B.combo_line(kind, st["combos"][kind])
    # briefing of a new multi-part request: part -> rule -> decision -> combination -> the decision
    new = _legs(30, [("PAY-3", 900.0), ("PAY-3", 800.0), ("PAY-2", 700.0)], ("execute_leg", {"leg": 1}), 0.0)
    reads = [s for s in new["steps"] if s["read"]]
    brief, info = B.parts_briefing(st, B._now_case(st, reads, new["instruction"]))
    assert "leg 1: payee_id=PAY-3, amount=900.0, jurisdiction=AE -> [R" in brief
    assert "escalate_case(reason=corridor_blocked)" in brief and info["decided"] == "execute_leg(leg=3)"
    # before the payee lookups no rule decides a leg: the briefing asks for the lookups
    early, info0 = B.parts_briefing(st, B._now_case(st, reads[:1], new["instruction"]))
    assert "LOOK UP FIRST" in early and "get_payee(payee_id=PAY-3); get_payee(payee_id=PAY-2)" in early
    assert info0["decided"] is None and info0["to_look_up"] == 2
    # ... and a decision made before them is held once, naming the calls
    hold = B.guard_parts(st, reads[:1], "execute_leg", {"case_id": "TRF-30", "leg": 1}, new["instruction"])
    assert hold and hold[0] == "lookups" and "First call: get_payee(payee_id=PAY-3)" in hold[2]
    # the guard holds a decision the per-part rules exclude, and lets the right one through
    held = B.guard_parts(st, reads, "execute_leg", {"case_id": "TRF-30", "leg": 1}, new["instruction"])
    assert held and "execute_leg" in held[1] and '"leg": 3' in held[1] and "leg 1 is decided" in held[2]
    assert B.guard_parts(st, reads, "execute_leg", {"case_id": "TRF-30", "leg": 3}, new["instruction"]) is None
    # a newer multi-part case that contradicts rules + combination demotes the combination at once
    B.add_episode(tmp_path, {B.STATE_KEY: st}, _legs(31, [("PAY-3", 500.0), ("PAY-1", 400.0)],
                                                     ("execute_leg", {"leg": 1}), 1.0), focus=True)
    assert st["combos"][kind]["status"] == "contradicted"
    assert B.guard_parts(st, reads, "execute_leg", {"case_id": "TRF-30", "leg": 1}, new["instruction"]) is None


def test_each_mode_gives_every_part_its_own_decision():
    combo = {"mode": "each", "decision_action": "decide_batch", "list_arg": "decisions", "index_arg": "line",
             "action_key": "action", "item_actions": {"approve_case": "approve", "escalate_case": "escalate"}}
    parts = [{"n": 1, "label": "line 1", "member": {"line": 1}}, {"n": 2, "label": "line 2", "member": {"line": 2}}]
    outs = [("approve_case", {}), ("escalate_case", {"reason": "new_payee_review"})]
    call, det = rc.combo_predict(combo, parts, outs)
    assert det and call == ["decide_batch", {"decisions": [{"line": 1, "action": "approve"},
                                                           {"line": 2, "action": "escalate", "reason": "new_payee_review"}]}]
    assert rc.combo_judge(combo, parts, outs, [call])[:2] == (True, True)
    wrong = ["decide_batch", {"decisions": [{"line": 1, "action": "approve"}, {"line": 2, "action": "approve"}]}]
    ok, _, why = rc.combo_judge(combo, parts, outs, [wrong])
    assert not ok and "line 2" in why[0]
    assert rc.combo_judge(combo, parts, [("approve_case", {}), None], [wrong])[:2] == (True, False)   # undecided part


def test_accidental_conditions_are_dropped_and_needed_ones_stay(tmp_path: Path):
    st, cases, by_id = _table(tmp_path)
    book = _book(st, by_id, cases, "kind=transfer")
    res = book.rule_set(None, {"applies_to": "UK payee, pending, below 2000", "rule": "open corridor",
                               "when": [{"field": "jurisdiction", "op": "in", "value": ["UK", "SG"]},
                                        {"field": "payee_id", "op": "=", "value": "PAY-1"},
                                        {"field": "amount", "op": "<", "value": 2000}],
                               "decision_action": "approve_case"})
    assert res.ok and "DROPPED payee_id = PAY-1" in res.observation and book.pruned == 1
    r = next(iter(st["rules"].values()))
    # payee_id = PAY-1 is an accident: the SG payee's approvals at 100 come inside without it. The jurisdiction
    # list stays (without it the AE approval at 0 would be inside). The amount bound has nothing outside it: no
    # evidence either way -- it stays, the write is not refused for it, and the rule is tentative because of it.
    assert [c["field"] for c in r["when"]] == [rc.KIND_FIELD, "jurisdiction", "amount"]
    assert r["n_support"] == 8 and r["status"] == "tentative" and "bound" in " ".join(r["unverified"])


def test_plain_language_note_needs_two_refusals_or_a_reason_and_evidence(tmp_path: Path):
    st, cases, by_id = _table(tmp_path)
    book = _book(st, by_id, cases, "kind=transfer")
    note = {"text": "AE payees: escalate with corridor_blocked whatever the amount.", "evidence": ["env:ep0010"]}
    assert not book.note_set(None, note).ok                                     # nothing was refused yet
    bad = {"applies_to": "all", "rule": "approve", "when": [{"field": "status", "op": "=", "value": "pending"}],
           "decision_action": "approve_case"}
    assert not book.rule_set(None, bad).ok and not book.rule_set(None, bad).ok
    assert not book.note_set(None, {**note, "evidence": []}).ok                 # no supporting request cited
    assert book.note_set(None, note).ok
    text = B.render(st["rules"], 2000, st)
    assert "UNCHECKED" in text and "AE payees: escalate" in text and "(unchecked; from 1 graded request(s))" in text
    other = _book(st, by_id, cases, "kind=transfer")
    assert other.note_set(None, {**note, "text": "x" * 20, "not_checkable_because": "a relation of two lists"}).ok
    assert len(st["free"]["kind=transfer"]) == 2


def _retail(i: int, words: str, tool: str | None) -> dict[str, Any]:
    oid = f"#W{i:04d}"
    steps = [_step("get_order", {"order_id": oid}, {"order_id": oid, "status": "pending" if i % 2 else "delivered"})]
    if tool:
        steps.append(_step(tool, {"order_id": oid}, "done", read=False))
    steps.append(_step("finish", {}, "ok", read=False))
    return {"id": f"env:ep{i:04d}", "t": i, "instruction": f"Customer writes: {words} order {oid}.", "score": 1.0,
            "steps": steps}


def test_request_types_by_intent_only_where_the_requests_name_the_tools():
    asks = [("please cancel my", "cancel_order"), ("i want to return the item from", "return_items"),
            ("swap the item on", "exchange_items"), ("call off and cancel", "cancel_order"),
            ("start a return for", "return_items"), ("exchange the shoes in", "exchange_items")]
    recs = [_retail(i, *asks[i % 6]) for i in range(1, 19)] + [_retail(19, "please cancel my", None)]
    cases = [rc.case_of(r) for r in recs]
    model = rc.intent_model(cases)
    assert model is not None and model["closing"] == "finish"
    spec = {"tool": "get_order", "fields": ["status"], "rare": [], "intent": model}
    assert rc.kind_of(cases[-1], spec) == "intent=cancel_order"      # a refusal (only the closing call) is typed too
    assert rc.kind_of(rc.case_of(_retail(40, "could you swap the lamp on", None)), spec) == "intent=exchange_items"
    # answer tools (approve / escalate / deny on the same wording): no intent
    st_cases = [rc.case_of(_single(i, "PAY-1", 10.0 * i, (("approve_case", "escalate_case", "deny_case")[i % 3], {}), 1.0))
                for i in range(1, 25)]
    assert rc.intent_model(st_cases) is None


def test_a_rule_of_a_redefined_type_moves_to_the_type_that_holds_its_supports(tmp_path: Path):
    """Types switch from the first lookup's fields to intents while rules exist: the next session moves the rule
    (regression: the move used the block number's variable and the session crashed)."""
    from swm2.core.fakes import ScriptedBlockLearner
    asks = [("please cancel my", "cancel_order"), ("i want to return the item from", "return_items"),
            ("swap the item on", "exchange_items"), ("call off and cancel", "cancel_order"),
            ("start a return for", "return_items"), ("exchange the shoes in", "exchange_items")]
    recs = [_retail(i, *asks[i % 6]) for i in range(1, 25)]
    state: dict[str, Any] = {}
    for r in recs[:8]:
        B.add_episode(tmp_path, state, r, focus=True)
    st = state[B.STATE_KEY]
    assert not st["kind_spec"].get("intent")
    cases = B.cases_of(tmp_path, st)
    kind = cases[0]["facts"][rc.KIND_FIELD]
    book = _book(st, {r["id"]: r for r in recs}, cases, kind)
    assert book.rule_set(None, {"applies_to": "x", "rule": "y", "when": [{"field": "order_id", "op": "=", "value": "#W0001"}],
                                "decision_action": cases[0]["decisions"][0][0]}).ok
    for r in recs[8:]:
        B.add_episode(tmp_path, state, r, focus=True)
    assert st["kind_spec"].get("intent")
    s = B.run_block(tmp_path, state, ScriptedBlockLearner(), domain="retail", budget_tokens=900, max_turns=3,
                    max_tool_calls=6, max_tokens=500, max_writes=4, focus=True)
    assert s["block"] == 1 and (s["moved_stale"] or s["retired_stale"])
    assert all(B.rule_kind(r).startswith("intent=") for r in st["rules"].values() if B.rule_kind(r))


def test_a_part_gets_a_field_it_states_under_another_name():
    """The payee lookup's ``added_days_ago`` equals the case's ``payee_added_days_ago`` in every single request:
    a rule on the former holds on a leg that only has the latter."""
    def single(i, days):
        return rc.case_of({"id": f"e{i}", "t": i, "instruction": "x", "score": 1.0, "steps": [
            _step("get_case", {"case_id": f"C{i}"}, {"case_id": f"C{i}", "payee_id": f"PAY-{i}", "payee_added_days_ago": days}),
            _step("get_payee", {"payee_id": f"PAY-{i}"}, {"payee_id": f"PAY-{i}", "added_days_ago": days, "jurisdiction": "UK"}),
            _step("approve_case", {"case_id": f"C{i}"}, "ok", read=False)]})
    multi = rc.case_of({"id": "m", "t": 9, "instruction": "x", "score": 1.0, "steps": [
        _step("get_case", {"case_id": "C9"}, {"case_id": "C9", "legs": [
            {"leg": 1, "payee_id": "PAY-7", "payee_added_days_ago": 5}, {"leg": 2, "payee_id": "PAY-8", "payee_added_days_ago": 400}]}),
        _step("execute_leg", {"case_id": "C9", "leg": 2}, "ok", read=False)]})
    src = B.part_sources({"tool": "get_case"}, [multi], "legs", [single(1, 5), single(2, 40), single(3, 700)])
    assert src["alias"] == {"added_days_ago": "payee_added_days_ago"}
    assert src["lookups"] == {"added_days_ago": ["get_payee", "payee_id"], "jurisdiction": ["get_payee", "payee_id"]}
    st = {"rules": {"R1": {"id": "R1", "status": "settled", "decision_action": "approve_case", "decision_args": {},
                           "when": [{"field": rc.KIND_FIELD, "op": "=", "value": "k"},
                                    {"field": "added_days_ago", "op": ">", "value": 30}]}}}
    view = {"member": "legs", "pk": "k", "unit": "leg", **src}
    parts, rules = B.parts_of_case(st, multi, view)
    assert [r["id"] if r else None for r in rules] == [None, "R1"] and parts[0]["facts"]["added_days_ago"] == 5
    assert B.parts_missing(st, view, parts) == []          # nothing to look up: the alias supplies the field
