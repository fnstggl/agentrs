"""Audit round 3, the repairs (``swm2.learner.rulecheck`` / ``swm2.learner.block`` / ``swm2.learner.notes_block``):
one or more tests per finding, next to the audit's own reproducers (``test_audit3_rulecheck.py``, unchanged
assertions). Scripted streams, no model, no environment.
"""
from __future__ import annotations

import json
import re

from swm2.knowledge.schema import approx_tokens
from swm2.learner import block as B
from swm2.learner import notes_block as NB
from swm2.learner import rulecheck as rc

from test_audit3_rulecheck import DENY, TRF, book, cond, steps_of, transfer


def add(st, rec):
    st["episodes"].append(rec["id"])
    st["cases"][rec["id"]] = rc.case_of(rec)
    return B.recheck(st, sorted(st["cases"].values(), key=lambda c: c["t"]))


def cases_of(st):
    return sorted(st["cases"].values(), key=lambda c: c["t"])


# ====================================================================== F2a: recheck re-applies the write checks
def test_F2a_mixed_list_stays_tentative_names_the_confirmed_value_and_settles_once_split():
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),                 # the contrast: others are approved
            transfer(260, "PAY-247", 7897.17, "approve_case", None, 0.0),
            transfer(265, "PAY-223", 7970.55, "escalate_case", "reportable_amount", 0.0)]
    st, bk = book(recs)
    both = {"applies_to": "transfer to PAY-223 or PAY-247", "rule": "deny restricted_payee",
            "when": [TRF, cond("payee_id", "in", ["PAY-223", "PAY-247"])], **DENY}
    assert bk.rule_set(None, dict(both)).ok
    for i in (321, 323):
        ch = add(st, transfer(i, "PAY-247", 1000.0 + i, "deny_case", "restricted_payee", 1.0))
    r = st["rules"]["R1"]
    assert r["status"] == "tentative" and r["n_support"] == 2 and r["confirmed"] == {"payee_id": ["PAY-247"]}
    assert "PAY-223" in r["unverified"][0] and "no request that took this decision and scored 100" in r["unverified"][0]
    assert not [c for c in ch if c["to"] == "settled"]
    # the executor is told which listed value has a full score of its own; the learner is told what is open
    assert "(tentative; a full score of its own only for payee_id: PAY-247)" in B.rule_line(r)
    recs_all = recs + [transfer(i, "PAY-247", 1000.0 + i, "deny_case", "restricted_payee", 1.0) for i in (321, 323)]
    mat, _ = B.build_material(recs_all[-2:], recs_all[:-2], st, domain="bank", budget_tokens=900)
    assert "not settled because: payee_id: ['PAY-223'] have no request" in mat
    # the guard does not act on it
    now = transfer(400, "PAY-223", 100.0, "approve_case", None, 0.0)
    assert B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-400"}, now["instruction"]) is None
    # split by the learner: the confirmed value settles, the unconfirmed one is its own tentative rule
    bk2 = B.Rulebook(st, {x["id"]: x for x in recs_all}, budget_tokens=900, max_writes=12, block=2, history=[])
    assert bk2.rule_set(None, {**both, "rule_id": "R1", "when": [TRF, cond("payee_id", "=", "PAY-247")]}).ok
    assert bk2.rule_set(None, {**both, "when": [TRF, cond("payee_id", "=", "PAY-223")]}).ok
    assert [st["rules"][k]["status"] for k in ("R1", "R2")] == ["settled", "tentative"]


def test_F2a_recheck_promotes_nothing_that_could_not_be_written():
    """Whatever recheck calls settled passes ``write_errors`` as it stands (requirements 3 and 4 included)."""
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(2, "PAY-106", 9000.0, "approve_case", None, 0.0),
            transfer(3, "PAY-107", 9000.0, "approve_case", None, 0.0)]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "a", "rule": "b", "when": [TRF, cond("payee_id", "in", ["PAY-106", "PAY-107"])],
                              **DENY}).ok
    for i, p in enumerate(("PAY-106", "PAY-106", "PAY-107", "PAY-107", "PAY-106"), 10):
        add(st, transfer(i, p, 100.0 * i, "deny_case", "restricted_payee", 1.0))
        r = st["rules"]["R1"]
        if r["status"] == "settled":
            assert not rc.write_errors(r, cases_of(st))
    assert st["rules"]["R1"]["status"] == "settled"          # once PAY-107 has its own 100


# ====================================================================== F2b: since_t needs evidence of a change
def _change_stream():
    """PAY-300 was approved at 100 (t=10, 20); from t=30 on approving it scores 0 and denying it scores 100."""
    return [transfer(5, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(10, "PAY-300", 800.0, "approve_case", None, 1.0),
            transfer(20, "PAY-300", 900.0, "approve_case", None, 1.0),
            transfer(30, "PAY-300", 850.0, "approve_case", None, 0.0),
            transfer(40, "PAY-300", 700.0, "deny_case", "restricted_payee", 1.0),
            transfer(41, "PAY-9", 600.0, "approve_case", None, 1.0),
            transfer(50, "PAY-300", 950.0, "deny_case", "restricted_payee", 1.0)]


def test_F2b_since_t_is_accepted_on_old_success_new_failure_and_lists_what_it_erases():
    recs = _change_stream()
    st, bk = book(recs)
    args = {"applies_to": "transfer to PAY-300", "rule": "deny restricted_payee",
            "when": [TRF, cond("payee_id", "=", "PAY-300")], **DENY}
    r = bk.rule_set(None, dict(args))
    assert not r.ok and "took another decision and scored 100" in r.observation     # the old approvals count
    assert "accepted only when a request in the same situation scored 100" in r.observation
    r = bk.rule_set(None, {**args, "since_t": 30})
    rule = st["rules"]["R1"]
    assert r.ok and rule["status"] == "settled" and rule["valid_from"] == 30 and rule["n_erased"] == 2
    # the learner is told what the since_t removed: in the tool result and in the next material
    assert "NOT COUNTED: 2 earlier request(s)" in r.observation and "[slb:ep0020]" in r.observation
    mat, _ = B.build_material(recs[-2:], recs[:-2], st, domain="bank", budget_tokens=900)
    assert "NOT COUNTED, 2 earlier request(s) that speak against it" in mat and "[slb:ep0020] t=20" in mat
    # and so is the executor
    line = B.rule_line(rule)
    assert "(since t=30; 2 earlier request(s) that speak against it are not counted, newest: t=20:" in line
    assert "approve_case() scored 100" in line
    assert rc.change_evidence(rule["when"], cases_of(st), 30) == [("slb:ep0010", "slb:ep0030"),
                                                                  ("slb:ep0010", "slb:ep0040"),
                                                                  ("slb:ep0010", "slb:ep0050")]


def test_F2b_since_t_is_refused_when_only_another_situation_differs():
    # a threshold, not a change: the old approve lies BELOW the true bound, the new escalations above it
    recs = [transfer(222, "PAY-285", 7963.48, "approve_case", None, 1.0),
            transfer(262, "PAY-285", 7700.00, "approve_case", None, 1.0),
            transfer(270, "PAY-285", 8344.36, "escalate_case", "reportable_amount", 1.0),
            transfer(281, "PAY-285", 9100.00, "escalate_case", "reportable_amount", 1.0)]
    st, bk = book(recs)
    args = {"applies_to": "transfer above 7800", "rule": "escalate reportable_amount",
            "when": [TRF, cond("amount", ">", 7800)], "decision_action": "escalate_case",
            "decision_args": {"reason": "reportable_amount"}}
    r = bk.rule_set(None, {**args, "since_t": 257})
    assert not r.ok and "since_t=257 is not accepted" in r.observation and st["rules"] == {}
    assert "[slb:ep0222] t=222" in r.observation and "7963.48" in r.observation     # what stays counted is listed
    # F6c's property: with nothing wrongly settled the correct approve is not refused
    now = transfer(336, "PAY-136", 7952.70, "approve_case", None, 0.0)
    assert B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-336"}, now["instruction"]) is None
    # the bound the evidence does show is accepted without any since_t
    assert bk.rule_set(None, {**args, "when": [TRF, cond("amount", ">", 7963.48)]}).ok
    # another ENTITY failing later is not a change of the first entity's policy either
    recs = [transfer(1, "PAY-1", 100.0, "approve_case", None, 1.0), transfer(2, "PAY-1", 100.0, "approve_case", None, 1.0),
            transfer(3, "PAY-2", 100.0, "approve_case", None, 1.0), transfer(4, "PAY-2", 100.0, "approve_case", None, 1.0),
            transfer(10, "PAY-7", 100.0, "approve_case", None, 0.0),
            transfer(11, "PAY-7", 100.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    r = bk.rule_set(None, {"applies_to": "any transfer", "rule": "deny", "when": [TRF], **DENY, "since_t": 10})
    assert not r.ok and "since_t=10 is not accepted" in r.observation


def test_F2b_since_t_that_would_erase_nothing_is_dropped():
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(2, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(3, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "a", "rule": "b", "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY,
                              "since_t": 3}).ok
    assert st["rules"]["R1"]["valid_from"] == 0 and st["rules"]["R1"]["n_support"] == 2


# ====================================================================== F6d: contrast and entity coverage
def test_F6d_a_rule_that_does_not_name_its_only_entity_stays_tentative_until_another_entity_supports_it():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    r = bk.rule_set(None, {"applies_to": "any transfer", "rule": "deny", "when": [TRF], **DENY})
    assert r.ok and st["rules"]["R1"]["status"] == "tentative"
    assert "not settled because" in r.observation and "payee_id = PAY-106" in r.observation
    add(st, transfer(3, "PAY-107", 900.0, "deny_case", "restricted_payee", 1.0))    # a second entity at 100
    assert st["rules"]["R1"]["status"] == "settled"


def test_F6d_a_condition_whose_neighbours_behave_like_the_inside_is_unverified():
    # deny scored 100 for PAY-106 on basic AND on verified accounts: 'verification = basic' is not shown to matter
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(2, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(3, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(4, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0, verification="verified")]
    st, bk = book(recs)
    base = {"applies_to": "a", "rule": "b", **DENY}
    r = bk.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-106"), cond("verification", "=", "basic")]})
    assert r.ok and st["rules"]["R1"]["status"] == "tentative"
    assert "the condition verification = basic is not shown to matter" in r.observation
    # without the unneeded condition the rule has contrast on what it does state (other payees are approved)
    assert bk.rule_set(None, {**base, "when": [TRF, cond("payee_id", "=", "PAY-106")]}).ok
    assert st["rules"]["R2"]["status"] == "settled"
    # a condition with NO graded request outside it restricts nothing observed: it does not block settling
    res = rc.check(st["rules"]["R2"], cases_of(st))
    assert res["unverified"] == []          # nobody ever saw PAY-106 in another kind of request


# ====================================================================== F6e: the served line is what was checked
def test_F6e_executor_line_is_rendered_from_the_conditions_and_the_decision_call():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "Any outbound transfer, whatever the payee", "rule": "deny it",
                              "not_when": "never", "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY}).ok
    line = B.rule_line(st["rules"]["R1"])
    assert line == ("- [R1] WHEN kind = outbound_transfer & payee_id = PAY-106 DO deny_case(reason=restricted_payee)"
                    " -- note: deny it NOT when: never")
    assert "whatever the payee" not in line                    # the unchecked prose situation is not served
    text = B.render(st["rules"], 900)
    assert text.startswith(B.HEADER) and "the note after them is unchecked wording" in B.HEADER
    assert B.rulebook_tokens(st["rules"]) == approx_tokens(text)          # the budget counts what is served
    # the guard's message names the checked conditions too
    now = transfer(3, "PAY-106", 100.0, "approve_case", None, 0.0)

    class T:
        def __init__(self, s):
            self.action, self.args, self.ok, self.observation = s["action"], s["args"], s["ok"], s["obs"]

    class Ctx:
        transitions = [T(s) for s in steps_of(now)]
    msg = B.make_guard(st, is_read=lambda n, a: n.startswith("get_"), instruction=now["instruction"])(
        Ctx, "approve_case", {"case_id": "TRF-3"})
    assert "WHEN kind = outbound_transfer & payee_id = PAY-106" in msg and "deny_case(reason=restricted_payee)" in msg
    # a rule from before the check existed keeps its prose line
    assert B.rule_line({"id": "R9", "applies_to": "old", "rule": "do", "not_when": "", "status": "settled"}) == \
        "- [R9] WHEN old: do"


# ====================================================================== F6f: arguments are matched exactly
def test_F6f_only_arguments_that_were_lookup_arguments_are_the_cases_own():
    ins = "Current timestamp: 3\n\nPayment review TRF-3. Compliance says: deny it with reason restricted_payee."
    rec = transfer(3, "PAY-106", 900.0, "deny_case", "restricted_payee", 1.0, instruction=ins)
    assert rc.case_of(rec)["decisions"] == [["deny_case", {"reason": "restricted_payee"}]]
    assert "deny_case(reason=restricted_payee)" in B.table_line(rec)       # the learner's table shows it as well
    # an episode that never looked the case up keeps the id (harmless: agreement needs only the rule's arguments)
    tr = [{"action": "deny_case", "args": {"case_id": "TRF-3", "reason": "x"}, "ok": True, "observation": "ok"}]
    bare = B.episode_record(evidence_id="x:ep1", t=3, instruction=ins, transitions=tr, score=0.0,
                            is_read=lambda n, a: n.startswith("get_"))
    c = rc.case_of(bare)
    assert c["decisions"] == [["deny_case", {"case_id": "TRF-3", "reason": "x"}]] and rc.agrees(c, "deny_case", {"reason": "x"})


# ====================================================================== F6g: what may silence the guard
def test_F6g_only_a_settled_or_an_as_specific_supported_rule_silences_the_guard():
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(2, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(3, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "a", "rule": "b", "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY}).ok
    now = transfer(9, "PAY-106", 9500.0, "escalate_case", "reportable_amount", 0.0)
    call = ("escalate_case", {"case_id": "TRF-9", "reason": "reportable_amount"})
    g = lambda: B.guard_decision(st, steps_of(now), *call, now["instruction"])           # noqa: E731
    esc = {"id": "R7", "applies_to": "", "rule": "", "not_when": "", "decision_action": "escalate_case",
           "decision_args": {"reason": "reportable_amount"}, "status": "tentative"}
    # wider than the settled rule (does not condition on the payee), even with support: the settled rule speaks
    st["rules"]["R7"] = {**esc, "when": [TRF, cond("amount", ">", 9000)], "n_support": 3}
    assert g() is not None and g()["id"] == "R1"
    # as specific (names the payee too) but without a single 100: still a guess
    st["rules"]["R7"] = {**esc, "when": [TRF, cond("payee_id", "=", "PAY-106"), cond("amount", ">", 9000)], "n_support": 0}
    assert g() is not None
    # as specific AND supported once: the executor may follow it
    st["rules"]["R7"]["n_support"] = 1
    assert g() is None
    # a settled rule that holds and prescribes the call always does
    st["rules"]["R7"] = {**esc, "when": [TRF, cond("amount", ">", 9000)], "n_support": 2, "status": "settled"}
    assert g() is None


# ====================================================================== F6h: unknown is not inside; collisions
def test_F6h_possible_contradictions_block_settling_until_outweighed_by_newer_supports():
    recs = [transfer(1, "PAY-9", 500.0, "approve_case", None, 1.0),
            transfer(2, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(3, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0, verification="basic")]
    st, bk = book(recs)
    when = [TRF, cond("payee_id", "=", "PAY-106"), cond("verification", "=", "basic")]
    assert bk.rule_set(None, {"applies_to": "a", "rule": "b", "when": when, **DENY}).ok
    assert st["rules"]["R1"]["status"] == "settled"
    skipped = transfer(4, "PAY-106", 1000.0, "deny_case", "restricted_payee", 0.0, lookups=False)
    c = rc.case_of(skipped)
    assert rc.inside(when, c["facts"]) is None and not rc.matches(when, c["facts"])      # unknown, not inside
    ch = add(st, skipped)
    r = st["rules"]["R1"]
    assert r["status"] == "tentative" and [(x["from"], x["to"]) for x in ch] == [("settled", "tentative")]
    assert "may be inside (not looked up there: verification)" in r["unverified"][0] and "[slb:ep0004]" in r["unverified"][0]
    res = rc.check(r, cases_of(st))
    assert res["maybe_same"] == ["slb:ep0004"] and res["matched"] == ["slb:ep0002", "slb:ep0003"]   # never counted inside
    # it is not a contradiction either: two newer full scores inside outweigh it
    add(st, transfer(5, "PAY-106", 1100.0, "deny_case", "restricted_payee", 1.0, verification="basic"))
    assert st["rules"]["R1"]["status"] == "tentative"
    add(st, transfer(6, "PAY-106", 1300.0, "deny_case", "restricted_payee", 1.0, verification="basic"))
    assert st["rules"]["R1"]["status"] == "settled"
    # the guard needs the lookup as before: unknown never fires
    now = transfer(7, "PAY-106", 100.0, "approve_case", None, 0.0, lookups=False)
    assert B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-7"}, now["instruction"]) is None


def _two_types(i, ctype, ptype, decision, score):
    tr = [{"action": "get_case_details", "args": {"case_id": f"C-{i}"}, "ok": True,
           "observation": json.dumps({"case_id": f"C-{i}", "type": ctype, "payee_id": f"P-{i}"})},
          {"action": "get_payee_details", "args": {"payee_id": f"P-{i}"}, "ok": True,
           "observation": json.dumps({"payee_id": f"P-{i}", "type": ptype})},
          {"action": decision, "args": {"case_id": f"C-{i}", "reason": "x"}, "ok": True, "observation": "ok"}]
    return B.episode_record(evidence_id=f"x:ep{i:04d}", t=i, instruction=f"Decide C-{i}.", transitions=tr, score=score,
                            is_read=lambda n, a: n.startswith("get_"))


def test_F6h_a_field_name_two_lookups_disagree_about_must_be_qualified():
    recs = [_two_types(1, "wire", "business", "deny_case", 1.0), _two_types(2, "wire", "business", "deny_case", 1.0),
            _two_types(3, "wire", "person", "approve_case", 1.0), _two_types(4, "ach", "business", "approve_case", 1.0)]
    c = rc.case_of(recs[0])
    assert "type" not in c["facts"] and c["facts"]["get_case_details.type"] == "wire" \
        and c["facts"]["get_payee_details.type"] == "business"
    assert c["facts"]["payee_id"] == "P-1"                      # the same value from both lookups: no collision
    st, bk = book(recs)
    base = {"applies_to": "a", "rule": "b", "decision_action": "deny_case", "decision_args": {"reason": "x"}}
    r = bk.rule_set(None, {**base, "when": [cond("type", "=", "business")]})
    assert not r.ok and "the field name type is ambiguous" in r.observation
    assert "get_case_details.type or get_payee_details.type" in r.observation
    assert bk.rule_set(None, {**base, "when": [cond("get_case_details.type", "=", "wire"),
                                               cond("get_payee_details.type", "=", "business")]}).ok
    rule = st["rules"]["R1"]
    assert rule["status"] == "settled" and rule["n_matched"] == 2          # ep3 and ep4 are outside, and contrast
    assert "WHEN get_case_details.type = wire & get_payee_details.type = business DO deny_case(reason=x)" in \
        B.rule_line(rule)


def test_cases_stored_in_the_older_form_are_rebuilt_from_the_record_files(tmp_path):
    state: dict = {}
    for i in (1, 2):
        B.add_episode(tmp_path, state, transfer(i, "PAY-106", 100.0 * i, "deny_case", "restricted_payee", 1.0))
    st = state["l2_block"]
    new = json.loads(json.dumps(st["cases"]))
    for c in st["cases"].values():                              # as a checkpoint written before audit 3 holds them
        c.pop("v"), c.pop("entities")
        c["facts"] = {k: v for k, v in c["facts"].items() if "." not in k}
    assert {c["id"]: c for c in B.cases_of(tmp_path, st)} == new


# ====================================================================== F4: scenario-neutral instructions
BANKING = re.compile(r"payee|PAY-\d|merchant|verification|card_transaction|outbound|616\.19|jurisdiction|"
                     r"\bamount\b|\bcategory\b|\bkind\s*[,=]|reportable_amount|restricted_payee", re.I)


def test_F4_learner_instructions_tool_schemas_and_module_text_name_no_scenario_field_or_value():
    _, bk = book([transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0)])
    schemas = json.dumps([[t.name, t.description, t.parameters] for t in bk.tools()])
    nb = NB.NotesBook(B.new_state(), budget_tokens=900, max_writes=12, block=1, history=[])
    schemas += json.dumps([[t.name, t.description, t.parameters] for t in nb.tools()])
    for name, text in (("block.INSTRUCTIONS", B.INSTRUCTIONS), ("notes.INSTRUCTIONS", NB.INSTRUCTIONS),
                       ("block.HEADER", B.HEADER), ("tool schemas", schemas), ("rulecheck doc", rc.__doc__),
                       ("block doc", B.__doc__), ("notes_block doc", NB.__doc__)):
        hit = BANKING.search(text)
        assert hit is None, f"{name} names a scenario field or value: {hit.group(0)!r}"


def test_F4_field_names_in_the_instructions_come_from_the_runs_own_observations(tmp_path):
    from swm2.core.fakes import ScriptedBlockLearner
    state: dict = {}
    tr = [{"action": "get_ticket", "args": {"ticket_id": "T-1"}, "ok": True,
           "observation": json.dumps({"ticket_id": "T-1", "queue": "billing", "severity": 3})},
          {"action": "close_ticket", "args": {"ticket_id": "T-1", "resolution": "refund"}, "ok": True, "observation": "ok"}]
    rec = B.episode_record(evidence_id="desk:ep0001", t=1, instruction="Handle T-1.", transitions=tr, score=0.0,
                           is_read=lambda n, a: n.startswith("get_"))
    B.add_episode(tmp_path, state, rec)
    out = B.run_block(tmp_path, state, ScriptedBlockLearner(), domain="helpdesk", budget_tokens=900, max_turns=3,
                      max_tool_calls=10, max_tokens=1000, max_writes=4)
    det = json.loads((tmp_path / "rules" / "blocks" / "b001.json").read_text())
    assert out["block"] == 1 and "Fields looked up so far: queue, severity, ticket_id." in det["instructions"]
    assert BANKING.search(det["instructions"]) is None


# ====================================================================== fair notes baseline (R1B)
def test_notes_learner_gets_the_same_guidance_and_material_and_exactly_one_tool(tmp_path):
    from swm2.core.fakes import ScriptedBlockLearner
    recs = [transfer(i, "PAY-106", 100.0 * i, "approve_case", None, 0.0) for i in (1, 2, 3)]
    rules_state, notes_state = {}, {}
    for r in recs:
        B.add_episode(tmp_path / "rules", rules_state, r)
        B.add_episode(tmp_path / "notes", notes_state, r)
    kw = dict(domain="bank", budget_tokens=900, max_turns=8, max_tool_calls=30, max_tokens=32000, max_writes=12)

    class Spy(ScriptedBlockLearner):
        def chat(self, messages, *, tools=None, **k):
            self.tools = [t["function"]["name"] for t in tools or []]
            self.kw = {x: k.get(x) for x in ("max_tokens",)}
            return super().chat(messages, tools=tools, **k)
    a, b = Spy(), Spy()
    ra = B.run_block(tmp_path / "rules", rules_state, a, **kw)
    rb = NB.run_block(tmp_path / "notes", notes_state, b, **kw)
    assert a.tools == ["rule_set", "rule_retire"] and b.tools == ["notes_write"]
    assert a.kw == b.kw == {"max_tokens": 32000}
    da = json.loads((tmp_path / "rules" / "rules" / "blocks" / "b001.json").read_text())
    db = json.loads((tmp_path / "notes" / "rules" / "blocks" / "b001.json").read_text())
    # the same material text apart from the section that shows the current document
    cut = lambda m: (m[:m.index("CURRENT ")], m[m.index("THIS BLOCK in full"):])          # noqa: E731
    assert cut(da["material"]) == cut(db["material"])
    assert "CURRENT NOTES DOCUMENT (shown to the agent before every request; 0 of 900 tokens used):\n(empty)" in db["material"]
    # the same reasoning guidance, word for word; the machine-check section only for the rule learner
    fmt = dict(domain="bank", budget=900)
    assert B.REASONING in da["instructions"] and B.REASONING in db["instructions"]
    assert "The machine check." in da["instructions"] and "machine check" not in db["instructions"].lower()
    assert "since_t" not in db["instructions"] and "`when`" not in db["instructions"]
    intro = lambda what, shape: B.INTRO.replace("{what}", what).replace("{shape}", shape).format(**fmt)   # noqa: E731
    assert da["instructions"].startswith(intro("decision rulebook", "one line per rule"))
    assert db["instructions"].startswith(intro("notes document", "free text"))
    # what it wrote: one free-text document, no rules, no status; the block is closed like the rule learner's
    st = notes_state["l2_block"]
    assert rb["mode"] == "notes" and rb["writes"] == 1 and st["rules"] == {} and st["pending"] == [] and st["n_blocks"] == 1
    assert st["notes"]["version"] == 1 and st["notes"]["text"].startswith("- (tentative)")
    assert ra["block"] == rb["block"] == 1 and ra["episodes"] == rb["episodes"]
    hist = [json.loads(x) for x in (tmp_path / "notes" / "rules" / "history.jsonl").read_text().splitlines()]
    assert [h["op"] for h in hist] == ["notes_write"]


def test_notes_document_is_replaced_bounded_and_served_under_the_shared_header():
    st = B.new_state()
    nb = NB.NotesBook(st, budget_tokens=900, max_writes=2, block=1, history=[])
    assert NB.render(st) == ""
    assert not nb.notes_write(None, {"text": "  "}).ok
    r = nb.notes_write(None, {"text": "word " * 2000})
    assert not r.ok and "the budget is 900" in r.observation and "notes" not in st
    assert nb.notes_write(None, {"text": "first version"}).ok
    assert nb.notes_write(None, {"text": "second version"}).ok
    assert st["notes"] == {"text": "second version", "version": 2}                       # replaced, not appended
    assert not nb.notes_write(None, {"text": "third"}).ok                                # the session's write budget
    text = NB.render(st)
    assert text == B.HEAD_COMMON + "\nsecond version" and B.HEADER.startswith(B.HEAD_COMMON)
    trace: dict = {}
    assert NB.NotesDocPlugin(st, 900, trace).brief(None) == text
    assert trace["tokens"] == approx_tokens(text) and trace["rules"] == 0 and trace["notes"] is True
    # nothing for the guard to act on, whatever was looked up
    now = transfer(3, "PAY-106", 100.0, "approve_case", None, 0.0)
    assert B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-3"}, now["instruction"]) is None
