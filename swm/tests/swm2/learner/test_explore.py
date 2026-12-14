"""Systematic exploration (swm2.learner.explore / explore_run): the mechanical parts only, on a synthetic job."""
from __future__ import annotations

import random

from swm2.learner import block as b
from swm2.learner import explore as ex
from swm2.learner import explore_run as xr
from swm2.learner import rulecheck as rc

SCHEMAS = [
    {"function": {"name": "get_case", "parameters": {"properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}}},
    {"function": {"name": "approve_case", "parameters": {"properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}}},
    {"function": {"name": "deny_case", "parameters": {"properties": {"case_id": {"type": "string"}, "reason": {"type": "string"}},
                                                      "required": ["case_id", "reason"]}}},
    {"function": {"name": "escalate_case", "parameters": {"properties": {"case_id": {"type": "string"}, "reason": {"type": "string"}},
                                                          "required": ["case_id", "reason"]}}},
    {"function": {"name": "finish", "parameters": {"properties": {}, "required": []}}},
]
CODES = ["over_limit", "blocked", "manual_check", "cap"]
IS_READ = lambda n, a: n.startswith("get_")  # noqa: E731


def new_state() -> dict:
    st = b.new_state()
    st["focus"] = True
    xr.enable(st)
    xr.note_tools(st, SCHEMAS, IS_READ)
    st["doc_codes"] = {"reasons": list(CODES)}
    st["xp"]["codes"] = list(CODES)
    return st


def case(i: int, facts: dict, text: str = "Case to settle.") -> dict:
    return {"id": f"e{i}", "t": i, "score": 0.0, "facts": {**facts, rc.KIND_FIELD: "kind=card"}, "decisions": [],
            "entities": [], "first": {}, "lk": [["get_case", {"case_id": f"C{i}"}, dict(facts)]], "parts": {},
            "calls": [], "last": None, "words": rc.words_of(text), "text": text, "v": rc.CASE_V}


def serve(st: dict, cases: list, c: dict, truth, proposed: str = "approve_case()", serving: bool = True) -> dict:
    """One request through decide -> grade -> table. Returns {"dec", "mode", "score"}."""
    xr.annotate(st, [c])
    d = xr.decide(st, c, serving=serving, proposed=proposed)
    dec = d["cand"] if d and d["mode"] in ("rule", "trial") else proposed
    tool, args = ex.parse_key(dec)
    c["decisions"] = [[tool, args]]
    c["calls"] = [[tool, {"case_id": c["id"], **args}]]
    c["score"] = 1.0 if dec == truth(c["facts"]) else 0.0
    if serving and d and d["mode"] in ("rule", "trial"):   # (what the guard records when it acts)
        st["xp"]["pending"] = {**{k: d.get(k) for k in ("mode", "kind", "cand", "source", "rule", "region")}, "call": None}
    if serving:
        cases.append(c)
        xr.update(st, cases)
    return {"dec": dec, "mode": d["mode"] if d else None, "score": c["score"], "source": (d or {}).get("source")}


def test_space_from_schemas():
    st = new_state()
    sp = ex.space(st["xp"]["tv"], CODES)
    assert sp[0] == "approve_case()" and len(sp) == 1 + 2 * len(CODES)
    assert "finish()" not in sp and "deny_case(reason=blocked)" in sp


def test_elimination_bound_and_rule_from_win():
    """A hidden situation is solved within |decision space| failures, whatever the candidate order; the win
    becomes a rule that is acted on at once; requests outside the situation keep their decision."""
    def truth(f):
        return "escalate_case(reason=cap)" if f["category"] == "jewelry" and f["region"] == "overseas" else "approve_case()"
    for seed in range(5):
        rng = random.Random(seed)
        st, cases, fails, harmed = new_state(), [], 0, 0
        n_space = len(ex.space(st["xp"]["tv"], CODES))
        for i in range(1, 200):
            f = {"category": rng.choice(["jewelry", "travel", "food"]), "region": rng.choice(["domestic", "overseas"]),
                 "amount": round(rng.uniform(10, 900), 2)}
            r = serve(st, cases, case(i, f), truth)
            hidden = truth(f) != "approve_case()"
            fails += int(hidden and r["score"] < 1)
            harmed += int(not hidden and r["score"] < 1)
        assert fails <= n_space, (seed, fails)
        assert harmed <= 4, (seed, harmed)   # a region drawn too wide before two facts were seen to be needed
        rules = [r for r in st["rules"].values() if r.get("source") == "explore"]
        assert any(r["decision_action"] == "escalate_case" and r["decision_args"] == {"reason": "cap"} for r in rules)
        # frozen test: the rule decides, the system's decision is the right one
        for i in range(300, 330):
            f = {"category": "jewelry", "region": "overseas", "amount": round(rng.uniform(10, 900), 2)}
            r = serve(st, cases, case(i, f), truth, serving=False)
            assert r["mode"] == "rule" and r["score"] == 1.0
        assert any(t["score"] >= 1 and t["source"] in ex.SOURCES for t in st["xp"]["trials"])


def test_no_exploration_when_the_request_states_the_decision():
    def truth(f):
        return "escalate_case(reason=cap)" if f["category"] == "jewelry" else "approve_case()"
    st, cases = new_state(), []
    rng = random.Random(1)
    for i in range(1, 12):   # an unsolved region exists (jewelry: approve failed, nothing won yet)
        f = {"category": rng.choice(["travel", "food"]) if i % 3 else "jewelry", "amount": 5.0 * i}
        c = case(i, f)
        xr.annotate(st, [c])
        c["decisions"], c["calls"] = [["approve_case", {}]], [["approve_case", {"case_id": c["id"]}]]
        c["score"] = 1.0 if truth(f) == "approve_case()" else 0.0
        cases.append(c)
        xr.update(st, cases)
    plain = case(50, {"category": "jewelry", "amount": 7.0})
    xr.annotate(st, [plain])
    d = xr.decide(st, plain, serving=True, proposed="approve_case()")
    assert d and d["mode"] == "trial" and d["cand"] != "approve_case()"
    stating = case(51, {"category": "jewelry", "amount": 7.0}, "Please approve this case as agreed with the manager.")
    xr.annotate(st, [stating])
    assert stating["facts"][ex.REQ_DECISION] == "approve_case"
    d = xr.decide(st, stating, serving=True, proposed="approve_case()")
    assert d is not None and d["mode"] == "stated"
    assert ex.request_features("Decide per current practice.", st["xp"]["tv"], CODES)[ex.REQ_DECISION] == ex.NONE


def test_region_reopens_when_a_solved_region_starts_scoring_zero():
    """A policy change: the rule's decision starts to fail with nothing in the facts to tell the cases apart. After
    two failures the older rows are set aside, the region is open again and the new decision is found."""
    st, cases = new_state(), []
    old = lambda f: "approve_case()"  # noqa: E731
    new = lambda f: "deny_case(reason=blocked)"  # noqa: E731
    rng = random.Random(3)
    for i in range(1, 15):
        serve(st, cases, case(i, {"category": "food", "amount": round(rng.uniform(10, 900), 2)}), old)
    assert [r["decision_action"] for r in st["rules"].values() if r.get("source") == "explore"] == ["approve_case"]
    log = [serve(st, cases, case(i, {"category": "food", "amount": round(rng.uniform(10, 900), 2)}), new)
           for i in range(15, 45)]
    assert sum(1 for r in log if r["score"] < 1) <= 3 + len(ex.space(st["xp"]["tv"], CODES))
    assert all(r["score"] == 1.0 for r in log[-5:])
    live = [r for r in st["rules"].values() if r.get("source") == "explore"]
    assert [rc.call_text(r["decision_action"], r["decision_args"]) for r in live] == ["deny_case(reason=blocked)"]
    assert live[0]["valid_from"] > 14
    b.recheck(st, cases)
    assert live[0]["status"] in ("tentative", "settled")


def test_request_text_features():
    tv = ex.tools_view(SCHEMAS, IS_READ)
    f = ex.request_features("Current timestamp: 3  Deny it, reason over_limit: anything above $500 is not allowed.", tv, CODES)
    assert f[ex.REQ_DECISION] == "deny_case" and f["req_states_reason"] == "over_limit" and f["req_states_threshold"] is True
    g = ex.request_features("Review pending transaction T-1 on account A-2.", tv, CODES)
    assert g[ex.REQ_DECISION] == ex.NONE and g["req_states_reason"] == ex.NONE and g["req_states_threshold"] is False
    assert ex.request_features("x" * 500, tv, CODES)["req_length"] == 3
    assert ex.request_features("Please cancel it.", tv, CODES, intent_typed=True)[ex.REQ_DECISION] == ex.NONE


def test_budget_is_per_request_type():
    st = new_state()
    for k in range(6):
        for j in range(12):
            rid = f"R{k * 20 + j + 1}"
            st["rules"][rid] = {"id": rid, "when": [{"field": rc.KIND_FIELD, "op": "=", "value": f"kind=k{k}"},
                                                    {"field": "amount", "op": ">", "value": 100.0 * j}],
                                "decision_action": "deny_case", "decision_args": {"reason": "over_limit"},
                                "rule": "a note of some length about this rule " * 2, "status": "settled",
                                "n_support": 3, "not_when": "", "applies_to": ""}
    whole = sum(b.approx_tokens(b.rule_line(r)) for r in st["rules"].values())
    assert whole > 1400                       # the whole rulebook would not fit the budget ...
    assert b.rulebook_tokens(st["rules"], st) <= 1400   # ... the briefing of any one request type does
    text = b.render_kind(st, "kind=k2", 1400, serving=False)
    assert "R41" in text and "R1]" not in text and b.approx_tokens(text) <= 1400
    st["rules"]["R999"] = {"id": "R999", "when": [{"field": rc.KIND_FIELD, "op": "=", "value": "kind=k2"}],
                           "decision_action": "approve_case", "decision_args": {}, "rule": "an untested guess",
                           "status": "tentative", "n_support": 0, "not_when": "", "applies_to": ""}
    assert "R999" in b.render_kind(st, "kind=k2", 1400, serving=True)
    assert "R999" not in b.render_kind(st, "kind=k2", 1400, serving=False)   # no untested guess at test
