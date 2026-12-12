"""The deterministic rule check (``swm2.learner.rulecheck``) and what the block learner does with it: refusals at
write time, demotion on drift after the FIRST contradicting episode, repair with ``since_t``, checkpoint / resume,
and the settled-rule precondition of act skills (``guard_decision``). Scripted streams only -- no model."""
from __future__ import annotations

import copy
import json

from swm2.learner import block as B
from swm2.learner import rulecheck as rc

READ = lambda n, a: n.startswith(("get_", "read_"))  # noqa: E731


def _rec(i: int, payee: str, amount: float, decision: str, reason: str | None, score: float, *,
         kind: str = "transfer", skill: bool = False) -> dict:
    """One graded episode as the system records it; ``skill``: the lookups and the write were run by skills (their
    transitions carry another source and a probe re-read, which the record does not distinguish)."""
    case = {"case_id": f"C-{i}", "kind": kind, "payee_id": payee, "amount": amount, "status": "pending"}
    tr = [{"action": "get_case", "args": {"case_id": f"C-{i}"}, "ok": True, "observation": json.dumps(case)},
          {"action": "get_payee", "args": {"payee_id": payee}, "ok": True,
           "observation": json.dumps({"payee_id": payee, "jurisdiction": "UK"})}]
    if skill:
        tr.append(dict(tr[0]))                                                      # the plugin's precondition read
    tr += [{"action": decision, "args": {"case_id": f"C-{i}", **({"reason": reason} if reason else {})}, "ok": True,
            "observation": "done"},
           {"action": "get_case", "args": {"case_id": f"C-{i}"}, "ok": True,
            "observation": json.dumps({**case, "status": "closed"})},
           {"action": "finish", "args": {}, "ok": True, "observation": "{}"}]
    return B.episode_record(evidence_id=f"env:ep{i:04d}", t=i, instruction=f"Current timestamp: {i}\n\nDecide C-{i}.",
                            transitions=tr, score=score, is_read=READ)


def cond(f, op, v):
    return {"field": f, "op": op, "value": v}


TRF = cond("kind", "=", "transfer")
DENY = {"decision_action": "deny_case", "decision_args": {"reason": "restricted"}}


def test_case_holds_the_facts_before_the_decision_and_the_decision_without_the_cases_own_id():
    c = rc.case_of(_rec(3, "PAY-1", 250.0, "deny_case", "restricted", 1.0))
    bare = {k: v for k, v in c["facts"].items() if "." not in k}
    assert bare == {"case_id": "C-3", "kind": "transfer", "payee_id": "PAY-1", "amount": 250.0,
                    "status": "pending", "jurisdiction": "UK"}                       # not the read-back's "closed"
    # every field also under <lookup>.<field> (audit-3 F6h); entity fields = values that were lookup arguments
    assert c["facts"]["get_case.kind"] == "transfer" and c["facts"]["get_payee.jurisdiction"] == "UK"
    assert c["entities"] == ["case_id", "payee_id"]
    assert c["decisions"] == [["deny_case", {"reason": "restricted"}]] and c["score"] == 1.0 and c["t"] == 3
    # an episode in which skills did the lookups and the write gives the same checkable case
    assert rc.case_of(_rec(3, "PAY-1", 250.0, "deny_case", "restricted", 1.0, skill=True)) == c


def test_conditions_match_only_on_looked_up_fields():
    f = {"kind": "transfer", "amount": 250.0, "payee_id": "PAY-1"}
    w, errs = rc.normalize_when([cond("kind", "==", "Transfer"), cond("amount", "≤", "$250.00"),
                                 cond("payee_id", "=", ["PAY-1", "PAY-2"])])
    assert not errs and [c["op"] for c in w] == ["=", "<=", "in"] and rc.matches(w, f)
    assert not rc.matches(rc.normalize_when([cond("category", "!=", "x")])[0], f)   # never looked up: no match
    assert not rc.matches([], f)
    assert rc.normalize_when([])[1] and rc.normalize_when([cond("amount", ">", "big")])[1]
    assert rc.normalize_when("not json")[1] and rc.normalize_when([cond("a", "in", [])])[1]


def test_status_from_supports_and_contradictions():
    cases = [rc.case_of(r) for r in (
        _rec(1, "PAY-1", 100, "deny_case", "restricted", 1.0), _rec(2, "PAY-1", 200, "approve_case", None, 0.0),
        _rec(3, "PAY-2", 300, "approve_case", None, 1.0), _rec(4, "PAY-1", 400, "deny_case", "restricted", 1.0),
        _rec(5, "PAY-1", 500, "deny_case", "other", 0.0))]
    rule = {"when": [TRF, cond("payee_id", "=", "PAY-1")], **DENY}
    res = rc.check(rule, cases)
    assert res["status"] == "settled" and res["support"] == ["env:ep0001", "env:ep0004"]
    assert res["matched"] == ["env:ep0001", "env:ep0002", "env:ep0004", "env:ep0005"]  # other decisions at 0: neutral
    assert rc.check(rule, cases[:3])["status"] == "tentative"                       # one support is not enough
    wide = {"when": [TRF], **DENY}                                                   # covers PAY-2's approve at 100
    res = rc.check(wide, cases)
    assert res["status"] == "contradicted" and res["contra_other"] == ["env:ep0003"] and not res["contra_same"]
    bad = cases + [rc.case_of(_rec(6, "PAY-1", 600, "deny_case", "restricted", 0.0))]
    res = rc.check(rule, bad)
    assert res["status"] == "contradicted" and res["contra_same"] == ["env:ep0006"]
    assert rc.check({**rule, "valid_from": 7}, bad)["matched"] == []
    assert rc.check({"when": [], **DENY}, cases)["status"] == "tentative"            # nothing to check: never settled


def _book(recs, **kw):
    st = B.new_state()
    return B.Rulebook(st, {r["id"]: r for r in recs}, budget_tokens=900, max_writes=12, block=1, history=[], **kw), st


def test_a_contradicted_or_overreaching_write_is_refused_with_the_reason():
    recs = [_rec(1, "PAY-1", 100, "deny_case", "restricted", 1.0), _rec(2, "PAY-1", 900, "deny_case", "restricted", 1.0),
            _rec(3, "PAY-2", 300, "approve_case", None, 1.0), _rec(4, "PAY-3", 350, "escalate_case", "corridor", 0.0),
            _rec(5, "PAY-4", 700, "approve_case", None, 0.0), _rec(6, "PAY-2", 800, "approve_case", None, 1.0)]
    book, st = _book(recs)
    base = {"applies_to": "s", "rule": "d", **DENY}
    r = book.rule_set(None, {**base, "when": [TRF]})                                 # PAY-2 approved at 100 inside
    assert not r.ok and "took another decision and scored 100" in r.observation and "env:ep0003" in r.observation
    r = book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "in", ["PAY-1", "PAY-3"])]})
    assert not r.ok and "['PAY-3'] have no request that took this decision and scored 100" in r.observation
    r = book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "in", ["PAY-1", "PAY-9"])]})
    assert not r.ok and "['PAY-9']" in r.observation                                 # a value no graded request has
    r = book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-4"), cond("amount", ">", 500)]})
    assert not r.ok and "the bound amount > 500 is not shown" in r.observation       # no PAY-4 request below 500
    r = book.rule_set(None, {**base, "when": [cond("payee", "=", "PAY-1")]})
    assert not r.ok and "match no graded request" in r.observation and "unknown field" in r.observation
    assert st["rules"] == {} and book.writes == 0
    assert book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-1")]}).ok       # settled roster
    assert book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-3")]}).ok       # its own guess
    assert book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-4")]}).ok       # bound dropped
    assert [st["rules"][k]["status"] for k in ("R1", "R2", "R3")] == ["settled", "tentative", "tentative"]
    # a bound WITH a contrast on its other side is accepted: approve at 100 below it
    recs.append(_rec(7, "PAY-4", 200, "approve_case", None, 1.0))
    book, st = _book(recs)
    assert book.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-4"), cond("amount", ">", 500)]}).ok


def _policy(t: int, payee: str) -> tuple[str, str | None]:
    """The hidden policy of the scripted stream: a restricted roster that CHANGES at t = 25 (PAY-1 leaves it,
    PAY-3 joins); everything else is approved."""
    roster = {"PAY-1", "PAY-2"} if t < 25 else {"PAY-2", "PAY-3"}
    return ("deny_case", "restricted") if payee in roster else ("approve_case", None)


def _agent(st: dict, payee: str, amount: float) -> tuple[str, str | None]:
    """The scripted executor: the decision of a live rule whose conditions hold (settled first), else approve."""
    facts = {"kind": "transfer", "payee_id": payee, "amount": amount}
    for r in B.ordered(st["rules"]):
        if r["status"] != "contradicted" and rc.matches(r["when"], facts):
            return r["decision_action"], (r["decision_args"] or {}).get("reason")
    return "approve_case", None


def _learner(root, state) -> list[str]:
    """The scripted block learner (stands in for the model; uses the real tools): retires / replaces contradicted
    rules with since_t, and writes 'deny restricted' for every payee whose approve scored 0 since its last 100."""
    st = state["l2_block"]
    cases = B.cases_of(root, st)
    recs = {i: B.load_record(root, i) for i in st["episodes"]}
    book = B.Rulebook(st, recs, budget_tokens=900, max_writes=12, block=st["n_blocks"] + 1, history=[], cases=cases)
    log = []
    for r in list(st["rules"].values()):
        if r["status"] == "contradicted":
            log.append(book.rule_retire(None, {"rule_id": r["id"], "reason": "newer requests contradict it"}).observation)
    covered = {c["value"] for r in st["rules"].values() for c in r["when"] if c["field"] == "payee_id"}
    for payee in sorted({c["facts"]["payee_id"] for c in cases}):
        mine = [c for c in cases if c["facts"]["payee_id"] == payee]
        last_ok = max((c["t"] for c in mine if c["score"] >= 1.0 and c["decisions"][0][0] == "approve_case"), default=0)
        failed = [c for c in mine if c["t"] > last_ok and c["score"] < 1.0 and c["decisions"][0][0] == "approve_case"]
        if failed and payee not in covered:
            log.append(book.rule_set(None, {"applies_to": f"transfer to {payee}", "rule": "deny_case restricted",
                                            "when": [TRF, cond("payee_id", "=", payee)], **DENY,
                                            "since_t": last_ok + 1}).observation)
    st["pending"], st["n_blocks"] = [], st["n_blocks"] + 1
    return log


def _stream(root, state, upto: int, start: int = 1) -> list[dict]:
    out = []
    payees = ["PAY-1", "PAY-2", "PAY-3", "PAY-4"]
    for t in range(start, upto + 1):
        st = B.state_of(state, create=True)
        payee, amount = payees[t % 4], 100.0 + 10 * t
        dec = _agent(st, payee, amount)
        score = 1.0 if dec == _policy(t, payee) else 0.0
        n = B.add_episode(root, state, _rec(t, payee, amount, dec[0], dec[1], score))
        out.append({"t": t, "payee": payee, "decision": dec[0], "score": score,
                    "status": {k: r["status"] for k, r in st["rules"].items()}, "auto": list(st["last_recheck"])})
        if n >= 6:
            out[-1]["learner"] = _learner(root, state)
    return out


def test_a_settled_rule_is_demoted_by_the_first_episode_after_the_policy_changed(tmp_path):
    state: dict = {}
    rows = _stream(tmp_path, state, 48)
    st = state["l2_block"]
    by_t = {r["t"]: r for r in rows}
    # before the change: the roster rules were learned from 0s, tried as tentative, and settled by two 100s
    r1 = next(r for r in st["retired"] if r["when"][1]["value"] == "PAY-1")
    hist = [json.loads(x) for x in (tmp_path / "rules" / "history.jsonl").read_text().splitlines()]
    auto = [h for h in hist if h["op"] == "auto" and h["id"] == r1["id"]]
    assert [(h["from"], h["to"]) for h in auto] == [("tentative", "settled"), ("settled", "contradicted")]
    assert auto[0]["episode"] < auto[1]["episode"] == "env:ep0028"                  # PAY-1's FIRST request after t=25
    # that very episode followed the settled rule and scored 0; the next PAY-1 request is no longer denied
    assert by_t[28]["payee"] == "PAY-1" and by_t[28]["decision"] == "deny_case" and by_t[28]["score"] == 0.0
    assert by_t[28]["auto"] == [{"id": r1["id"], "from": "settled", "to": "contradicted"}]
    assert by_t[32]["payee"] == "PAY-1" and by_t[32]["decision"] == "approve_case" and by_t[32]["score"] == 1.0
    assert all(by_t[t]["score"] == 1.0 for t in range(32, 49) if by_t[t]["payee"] == "PAY-1")
    # the payee that JOINED the roster: old approvals at 100 would contradict the new rule; with since_t they do
    # not count, and two 100s after the change settle it
    r3 = next(r for r in st["rules"].values() if r["when"][1]["value"] == "PAY-3")
    assert r3["valid_from"] == 23 and r3["status"] == "settled" and r3["n_support"] >= 2
    assert rc.check({**r3, "valid_from": 0}, B.cases_of(tmp_path, st))["status"] == "contradicted"
    assert by_t[46]["payee"] == "PAY-3" and by_t[46]["decision"] == "deny_case" and by_t[46]["score"] == 1.0
    # the untouched roster member stays settled throughout
    r2 = next(r for r in st["rules"].values() if r["when"][1]["value"] == "PAY-2")
    assert r2["status"] == "settled" and not r2["valid_from"]


def test_a_contradicted_rule_is_shown_with_the_case_to_executor_and_learner(tmp_path):
    state: dict = {}
    _stream(tmp_path, state, 28)                                                    # stop right at the contradiction
    st = state["l2_block"]
    r1 = next(r for r in st["rules"].values() if r["when"][1]["value"] == "PAY-1")
    assert r1["status"] == "contradicted" and [x["id"] for x in r1["contradicted_by"]] == ["env:ep0028"]
    text = B.render(st["rules"], 900)
    line = next(x for x in text.splitlines() if x.startswith(f"- [{r1['id']}]"))
    assert "(CONTRADICTED by newer graded requests: t=28: kind=transfer, payee_id=PAY-1 -> " \
           "deny_case(reason=restricted) scored 0)" in line
    assert text.splitlines()[-1] == line                                            # after settled and tentative
    recs = [B.load_record(tmp_path, i) for i in st["episodes"]]
    mat, _ = B.build_material(recs[-4:], recs[:-4], st, domain="bank", budget_tokens=900)
    assert f"[{r1['id']}] CONTRADICTED (check: when kind = transfer & payee_id = PAY-1" in mat
    assert "CONTRADICTED by [env:ep0028] t=28" in mat
    # a rule written before the check existed (no conditions) keeps its class and is flagged for a rewrite
    st["rules"]["R99"] = {"id": "R99", "applies_to": "old", "rule": "old", "not_when": "", "status": "settled",
                          "evidence": [], "n_full": 1, "n_zero": 0}
    assert B.recheck(st, B.cases_of(tmp_path, st)) == [] and st["rules"]["R99"]["status"] == "settled"
    assert "[R99] settled (check: none" in B.build_material(recs[-4:], recs[:-4], st, domain="bank",
                                                            budget_tokens=900)[0]


def test_resume_from_a_checkpoint_gives_the_same_rulebook(tmp_path):
    whole: dict = {}
    _stream(tmp_path / "a", whole, 40)
    part: dict = {}
    _stream(tmp_path / "b", part, 27)
    ckpt = json.loads(json.dumps(part))                                             # the checkpoint: plain JSON
    _stream(tmp_path / "b", ckpt, 40, start=28)
    assert ckpt["l2_block"] == whole["l2_block"]
    # the episode after the checkpoint is served again after a kill: nothing is counted twice
    again = json.loads(json.dumps(part))
    _stream(tmp_path / "b", again, 28, start=28)
    twice = copy.deepcopy(again)
    B.add_episode(tmp_path / "b", twice, B.load_record(tmp_path / "b", "env:ep0028"))
    drop = lambda d: {k: v for k, v in d.items() if k != "last_recheck"}             # noqa: E731
    assert drop(twice["l2_block"]) == drop(again["l2_block"]) and twice["l2_block"]["last_recheck"] == []
    # a state from before cases were stored: rebuilt from the record files, same statuses
    old = json.loads(json.dumps(whole))
    old["l2_block"].pop("cases")
    assert B.cases_of(tmp_path / "a", old["l2_block"]) == B.cases_of(tmp_path / "a", whole["l2_block"])
    assert B.recheck(old["l2_block"], B.cases_of(tmp_path / "a", old["l2_block"])) == []


def _steps(payee: str, amount: float = 300.0, looked_up: bool = True) -> list[dict]:
    s = [{"action": "get_case", "args": {"case_id": "C-9"}, "ok": True, "read": True,
          "obs": json.dumps({"case_id": "C-9", "kind": "transfer", "payee_id": payee, "amount": amount})}]
    return s if looked_up else []


def test_settled_rule_guard_fires_only_inside_a_settled_rules_situation(tmp_path):
    state: dict = {}
    _stream(tmp_path, state, 24)
    st = state["l2_block"]
    assert {r["when"][1]["value"]: r["status"] for r in st["rules"].values()} == {"PAY-1": "settled", "PAY-2": "settled"}
    g = lambda payee, action, args, **kw: B.guard_decision(st, _steps(payee, **kw), action, args, "Decide C-9.")  # noqa: E731
    hit = g("PAY-1", "approve_case", {"case_id": "C-9"})
    assert hit is not None and hit["decision_action"] == "deny_case"                # speaks against the call
    assert g("PAY-1", "deny_case", {"case_id": "C-9", "reason": "restricted"}) is None       # the call follows it
    assert g("PAY-1", "deny_case", {"case_id": "C-9", "reason": "other"}) is not None        # another reason
    assert g("PAY-4", "approve_case", {"case_id": "C-9"}) is None                   # outside every rule
    assert g("PAY-4", "deny_case", {"case_id": "C-9", "reason": "restricted"}) is None       # never pushes a rule out
    assert g("PAY-1", "approve_case", {"case_id": "C-9"}, looked_up=False) is None  # facts not looked up: no match
    # a tentative rule never fires. A call that agrees with a live tentative rule is not refused when that rule
    # is at least as specific as the settled one AND has a full score of its own (audit-3 F6g) ...
    st["rules"]["R8"] = {"id": "R8", "applies_to": "big PAY-1", "rule": "escalate", "not_when": "",
                         "when": [TRF, cond("payee_id", "=", "PAY-1"), cond("amount", ">", 1000)],
                         "decision_action": "escalate_case", "decision_args": {"reason": "big"}, "status": "tentative",
                         "n_support": 1}
    assert g("PAY-1", "escalate_case", {"case_id": "C-9", "reason": "big"}, amount=2000.0) is None
    # ... a guess without a single 100 does not silence the settled rule
    st["rules"]["R8"]["n_support"] = 0
    assert g("PAY-1", "escalate_case", {"case_id": "C-9", "reason": "big"}, amount=2000.0) is not None
    st["rules"]["R8"]["n_support"] = 1
    assert g("PAY-1", "escalate_case", {"case_id": "C-9", "reason": "big"}, amount=500.0) is not None
    for r in st["rules"].values():
        r["status"] = "tentative"
    assert g("PAY-1", "approve_case", {"case_id": "C-9"}) is None
    # contradicted: silent as well
    for r in st["rules"].values():
        r["status"] = "contradicted"
    assert g("PAY-1", "approve_case", {"case_id": "C-9"}) is None


def test_guard_refuses_once_and_lets_the_repeated_call_through(tmp_path):
    state: dict = {}
    _stream(tmp_path, state, 24)

    class T:
        def __init__(self, s):
            self.action, self.args, self.ok, self.observation = s["action"], s["args"], s["ok"], s["obs"]

    class Ctx:
        transitions = [T(s) for s in _steps("PAY-1")]
    trace: dict = {}
    guard = B.make_guard(state["l2_block"], is_read=READ, instruction="Decide C-9.", trace=trace)
    msg = guard(Ctx(), "approve_case", {"case_id": "C-9"})
    assert msg and "Not executed" in msg and "deny_case(reason=restricted)" in msg
    assert guard(Ctx(), "approve_case", {"case_id": "C-9"}) is None                 # the same call again: executed
    assert guard(Ctx(), "deny_case", {"case_id": "C-9", "reason": "restricted"}) is None
    assert len(trace["fired"]) == 1 and len(trace["overridden"]) == 1
