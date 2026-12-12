"""Audit round 3 (independent, adversarial): reproducers against ``swm2.learner.rulecheck`` and the settled-rule guard
(``swm2.learner.block``), the code measured in ``results/swm3/slb/p3x_slb_full_m1/m2/m3``.

Every test states the property one would expect of a "machine-checked rulebook" and was marked
``xfail(strict=True)``: XFAIL = the defect is reproduced; an XPASS (reported as a failure) means it has been repaired
and the mark must go. (2026-12-12, after the repair: 10 of the 12 marks are gone, no assertion was changed; the two
that remain say why in their reason -- their premise, a wrongly accepted since_t, can no longer be constructed.) Tests without the mark pin behaviour the audit found sound. Scripted streams, no model, no
environment. Findings are numbered as in the audit-3 report (F6a-F6h = its rule check / guard findings).
"""
from __future__ import annotations

import json

import pytest

from swm2.learner import block as B
from swm2.learner import rulecheck as rc

READ = lambda n, a: n.startswith(("get_", "read_"))  # noqa: E731


def cond(f, op, v):
    return {"field": f, "op": op, "value": v}


def transfer(i, payee, amount, decision, reason, score, *, verification="verified", instruction=None, lookups=True):
    """A graded outbound-transfer episode in the shape of banking_l1 (case, account, payee lookups, one decision)."""
    case = {"case_id": f"TRF-{i}", "kind": "outbound_transfer", "account_id": f"ACC-{i}", "payee_id": payee,
            "amount": amount, "status": "pending"}
    tr = [{"action": "get_case_details", "args": {"case_id": f"TRF-{i}"}, "ok": True, "observation": json.dumps(case)}]
    if lookups:
        tr += [{"action": "get_account_details", "args": {"account_id": f"ACC-{i}"}, "ok": True,
                "observation": json.dumps({"account_id": f"ACC-{i}", "verification": verification})},
               {"action": "get_payee_details", "args": {"payee_id": payee}, "ok": True,
                "observation": json.dumps({"payee_id": payee, "type": "business", "jurisdiction": "UK"})}]
    tr += [{"action": decision, "args": {"case_id": f"TRF-{i}", **({"reason": reason} if reason else {})}, "ok": True,
            "observation": "done"},
           {"action": "finish", "args": {}, "ok": True, "observation": "{}"}]
    return B.episode_record(evidence_id=f"slb:ep{i:04d}", t=i,
                            instruction=instruction or f"Current timestamp: {i}\n\nPayment review TRF-{i}. Decide it.",
                            transitions=tr, score=score, is_read=READ)


def book(recs, st=None):
    st = st if st is not None else B.new_state()
    records = {r["id"]: r for r in recs}
    st["episodes"] = list(records)
    st["cases"] = {i: rc.case_of(r) for i, r in records.items()}
    return st, B.Rulebook(st, records, budget_tokens=900, max_writes=12, block=1, history=[])


def steps_of(rec):
    return [s for s in rec["steps"] if s["read"]]


TRF = cond("kind", "=", "outbound_transfer")
DENY = {"decision_action": "deny_case", "decision_args": {"reason": "restricted_payee"}}


# ====================================================================== F6a: auto-settle skips the mixed-list check
def test_F6a_unconfirmed_list_value_must_not_ride_into_settled_through_recheck():
    # the measured sequence of p3x_slb_full_m1 / R2B stream, rule R9 (history.jsonl block 24 -> auto at ep0323)
    recs = [transfer(260, "PAY-247", 7897.17, "approve_case", None, 0.0),
            transfer(265, "PAY-223", 7970.55, "escalate_case", "reportable_amount", 0.0)]
    st, bk = book(recs)
    r = bk.rule_set(None, {"applies_to": "Outbound transfer to PAY-223 or PAY-247", "rule": "deny restricted_payee",
                           "when": [TRF, cond("payee_id", "in", ["PAY-223", "PAY-247"])], **DENY})
    assert r.ok and st["rules"]["R1"]["status"] == "tentative"    # two unconfirmed values in one list: accepted
    for rec in (transfer(321, "PAY-247", 6828.48, "deny_case", "restricted_payee", 1.0),
                transfer(323, "PAY-247", 3240.52, "deny_case", "restricted_payee", 1.0)):
        st["episodes"].append(rec["id"])
        st["cases"][rec["id"]] = rc.case_of(rec)
        B.recheck(st, sorted(st["cases"].values(), key=lambda c: c["t"]))
    rule = st["rules"]["R1"]
    # the same rule written NOW would be refused (PAY-223 has no 100 of its own) ...
    assert rc.write_errors({**rule}, sorted(st["cases"].values(), key=lambda c: c["t"]))
    # ... so it must not be served as settled for PAY-223
    assert rule["status"] != "settled"


# ====================================================================== F6b: since_t erases contradicting evidence
def test_F6b_since_t_must_not_erase_a_contradiction_when_nothing_changed():
    # measured: p3x_slb_full_m2 / R2B [R7] 'transfers to clean payees above $7800 -> escalate reportable_amount',
    # since_t=257; the true threshold is 8000 in every window; t=222 (approve $7963.48 scored 100) was erased
    recs = [transfer(222, "PAY-285", 7963.48, "approve_case", None, 1.0),          # contradicts 'escalate > 7800'
            transfer(230, "PAY-285", 6100.00, "approve_case", None, 1.0),
            transfer(262, "PAY-285", 7700.00, "approve_case", None, 1.0),          # the contrast below the bound
            transfer(270, "PAY-285", 8344.36, "escalate_case", "reportable_amount", 1.0),
            transfer(281, "PAY-285", 9100.00, "escalate_case", "reportable_amount", 1.0)]
    st, bk = book(recs)
    args = {"applies_to": "Outbound transfer, clean payee, amount above $7800", "rule": "escalate reportable_amount",
            "when": [TRF, cond("amount", ">", 7800)], "decision_action": "escalate_case",
            "decision_args": {"reason": "reportable_amount"}}
    assert not bk.rule_set(None, dict(args)).ok                                    # refused: t=222 contradicts it
    r = bk.rule_set(None, {**args, "since_t": 257})                                # the same rule, 'policy changed'
    # there is no request at all in which the rule's decision first scored 100 and later 0 (or the reverse): the
    # claim of a change is unsupported, and the write should be refused (or at least not be 'settled')
    assert not r.ok or st["rules"]["R1"]["status"] != "settled"


@pytest.mark.xfail(strict=True, reason="F6b, repaired -- kept xfail because the reproducer's premise is gone: "
                                       "this since_t (no old-success/new-failure of one situation) is now REFUSED, so "
                                       "no rule R1 exists to render (KeyError). The property for an ACCEPTED since_t "
                                       "(erased cases in the executor line) is tested in test_audit3_fixes.py")
def test_F6b_erased_contradictions_are_invisible_to_the_executor():
    recs = [transfer(222, "PAY-285", 7963.48, "approve_case", None, 1.0),
            transfer(262, "PAY-285", 7700.00, "approve_case", None, 1.0),
            transfer(270, "PAY-285", 8344.36, "escalate_case", "reportable_amount", 1.0),
            transfer(281, "PAY-285", 9100.00, "escalate_case", "reportable_amount", 1.0)]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "Outbound transfer above $7800", "rule": "escalate reportable_amount",
                       "when": [TRF, cond("amount", ">", 7800)], "decision_action": "escalate_case",
                       "decision_args": {"reason": "reportable_amount"}, "since_t": 257})
    line = B.rule_line(st["rules"]["R1"])
    assert "(tentative)" in line or "CONTRADICTED" in line or "7963.48" in line


# ====================================================================== F6c: guard refuses a correct decision
@pytest.mark.xfail(strict=True, reason="F6c, repaired -- kept xfail because the reproducer first asserts the "
                                       "DEFECT (the wrong rule is 'settled'), which contradicts test_F6b_since_t_must_"
                                       "not_erase...: the write is now refused, no rule exists (KeyError), and the "
                                       "guard lets the correct approve through (test_audit3_fixes.py)")
def test_F6c_guard_must_not_refuse_the_correct_decision_under_a_wrongly_settled_rule():
    recs = [transfer(222, "PAY-285", 7963.48, "approve_case", None, 1.0),
            transfer(262, "PAY-285", 7700.00, "approve_case", None, 1.0),
            transfer(270, "PAY-285", 8344.36, "escalate_case", "reportable_amount", 1.0),
            transfer(281, "PAY-285", 9100.00, "escalate_case", "reportable_amount", 1.0)]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "Outbound transfer above $7800", "rule": "escalate reportable_amount",
                       "when": [TRF, cond("amount", ">", 7800)], "decision_action": "escalate_case",
                       "decision_args": {"reason": "reportable_amount"}, "since_t": 257})
    assert st["rules"]["R1"]["status"] == "settled"
    now = transfer(336, "PAY-136", 7952.70, "approve_case", None, 0.0)             # the test task as it would run
    hit = B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-336"}, now["instruction"])
    assert hit is None                                                             # approve is the true decision


# ====================================================================== F6d: over-general rule settles
def test_F6d_rule_without_the_discriminating_field_must_not_settle_on_one_entity():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    r = bk.rule_set(None, {"applies_to": "Any outbound transfer", "rule": "deny restricted_payee", "when": [TRF],
                           **DENY})
    assert r.ok
    now = transfer(3, "PAY-999", 500.0, "approve_case", None, 0.0)                 # a payee never seen before
    hit = B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-3"}, now["instruction"])
    assert st["rules"]["R1"]["status"] != "settled" and hit is None


def test_F6e_served_prose_is_not_what_was_checked():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    r = bk.rule_set(None, {"applies_to": "Any outbound transfer, whatever the payee", "rule": "deny restricted_payee",
                           "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY})
    assert r.ok and st["rules"]["R1"]["status"] == "settled"
    line = B.rule_line(st["rules"]["R1"])                 # what RulebookPlugin puts in the prompt
    assert "PAY-106" in line                              # the checked scope must be in the served line


# ====================================================================== F6f: argument named in the request
def test_F6f_guard_refuses_the_prescribed_decision_when_the_request_names_the_reason():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
                              "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY}).ok
    ins = "Current timestamp: 3\n\nPayment review TRF-3. Compliance says: deny it with reason restricted_payee."
    now = transfer(3, "PAY-106", 900.0, "deny_case", "restricted_payee", 0.0, instruction=ins)
    hit = B.guard_decision(st, steps_of(now), "deny_case", {"case_id": "TRF-3", "reason": "restricted_payee"}, ins)
    assert hit is None                                     # the call IS the settled rule's decision


def test_F6f_supporting_episode_demotes_the_rule_when_the_request_names_the_reason():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
                       "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY})
    ins = "Current timestamp: 3\n\nPayment review TRF-3. Compliance says: deny it with reason restricted_payee."
    rec = transfer(3, "PAY-106", 900.0, "deny_case", "restricted_payee", 1.0, instruction=ins)
    st["episodes"].append(rec["id"])
    st["cases"][rec["id"]] = rc.case_of(rec)
    B.recheck(st, sorted(st["cases"].values(), key=lambda c: c["t"]))
    assert st["rules"]["R1"]["status"] == "settled"


def test_F6f_short_argument_values_are_dropped_by_substring():
    tr = [{"action": "get_case_details", "args": {"case_id": "C-7"}, "ok": True,
           "observation": json.dumps({"case_id": "C-7", "kind": "refund"})},
          {"action": "set_priority", "args": {"case_id": "C-7", "level": 1}, "ok": True, "observation": "ok"}]
    rec = B.episode_record(evidence_id="x:ep0001", t=12, instruction="Current timestamp: 12\n\nHandle C-7.",
                           transitions=tr, score=1.0, is_read=READ)
    assert rc.case_of(rec)["decisions"] == [["set_priority", {"level": 1}]]


# ====================================================================== F6g: unconfirmed tentative rule mutes guard
def test_F6g_zero_support_tentative_rule_must_not_silence_a_settled_rule():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(3, "PAY-300", 9000.0, "deny_case", "restricted_payee", 0.0, verification="verified")]
    st, bk = book(recs)
    assert bk.rule_set(None, {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
                              "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY}).ok
    # a guess after one failure elsewhere, never confirmed: 'verified accounts -> approve'
    assert bk.rule_set(None, {"applies_to": "verified account", "rule": "approve", "when": [
        cond("verification", "=", "verified")], "decision_action": "approve_case", "decision_args": {}}).ok
    assert st["rules"]["R2"]["status"] == "tentative" and st["rules"]["R2"]["n_support"] == 0
    now = transfer(4, "PAY-106", 700.0, "approve_case", None, 0.0, verification="verified")
    hit = B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-4"}, now["instruction"])
    assert hit is not None and hit["id"] == "R1"


# ====================================================================== F6h: blind spots of the fact table
def test_F6h_failures_without_the_conditioned_lookup_never_contradict():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0, verification="basic"),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0, verification="basic")]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "transfer to PAY-106, basic account", "rule": "deny restricted_payee",
                       "when": [TRF, cond("payee_id", "=", "PAY-106"), cond("verification", "=", "basic")], **DENY})
    for i in (3, 4, 5):   # the policy moved; the agent (as R2B often does) skips the account lookup
        rec = transfer(i, "PAY-106", 1000.0 + i, "deny_case", "restricted_payee", 0.0, verification="basic",
                       lookups=False)
        st["episodes"].append(rec["id"])
        st["cases"][rec["id"]] = rc.case_of(rec)
        B.recheck(st, sorted(st["cases"].values(), key=lambda c: c["t"]))
    assert st["rules"]["R1"]["status"] != "settled"


def test_F6h_same_field_name_from_two_lookups_collides():
    tr = [{"action": "get_case_details", "args": {"case_id": "C-1"}, "ok": True,
           "observation": json.dumps({"case_id": "C-1", "type": "wire", "payee_id": "PAY-1"})},
          {"action": "get_payee_details", "args": {"payee_id": "PAY-1"}, "ok": True,
           "observation": json.dumps({"payee_id": "PAY-1", "type": "business"})},
          {"action": "deny_case", "args": {"case_id": "C-1", "reason": "x"}, "ok": True, "observation": "ok"}]
    rec = B.episode_record(evidence_id="x:ep0001", t=1, instruction="Decide C-1.", transitions=tr, score=1.0,
                           is_read=READ)
    assert rc.matches([cond("type", "=", "business")], rc.case_of(rec)["facts"])


# ====================================================================== found sound (pinned)
def test_sound_contradiction_demotes_at_once_and_is_marked_for_the_executor():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
                       "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY})
    rec = transfer(3, "PAY-106", 500.0, "deny_case", "restricted_payee", 0.0)
    st["episodes"].append(rec["id"])
    st["cases"][rec["id"]] = rc.case_of(rec)
    ch = B.recheck(st, sorted(st["cases"].values(), key=lambda c: c["t"]))
    assert ch and st["rules"]["R1"]["status"] == "contradicted"
    assert "CONTRADICTED" in B.rule_line(st["rules"]["R1"])
    now = transfer(4, "PAY-106", 100.0, "approve_case", None, 0.0)
    assert B.guard_decision(st, steps_of(now), "approve_case", {"case_id": "TRF-4"}, now["instruction"]) is None


def test_sound_guard_cannot_force_a_decision_the_same_call_goes_through_the_second_time():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "deny_case", "restricted_payee", 1.0)]
    st, bk = book(recs)
    bk.rule_set(None, {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
                       "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY})
    now = transfer(3, "PAY-106", 100.0, "approve_case", None, 0.0)

    class T:  # a transition as the loop keeps it
        def __init__(self, s):
            self.action, self.args, self.ok, self.observation = s["action"], s["args"], s["ok"], s["obs"]

    class Ctx:
        transitions = [T(s) for s in steps_of(now)]

    trace: dict = {}
    g = B.make_guard(st, is_read=READ, instruction=now["instruction"], trace=trace)
    first = g(Ctx, "approve_case", {"case_id": "TRF-3"})
    assert first and "Not executed" in first
    assert g(Ctx, "approve_case", {"case_id": "TRF-3"}) is None and trace["overridden"]


def test_sound_future_since_t_and_nan_bounds_are_refused():
    recs = [transfer(1, "PAY-106", 1200.0, "deny_case", "restricted_payee", 1.0),
            transfer(2, "PAY-106", 2300.0, "approve_case", None, 1.0)]
    _, bk = book(recs)
    base = {"applies_to": "transfer to PAY-106", "rule": "deny restricted_payee",
            "when": [TRF, cond("payee_id", "=", "PAY-106")], **DENY}
    assert not bk.rule_set(None, {**base, "since_t": 10_000}).ok          # nothing graded after it
    assert not bk.rule_set(None, {**base, "when": [TRF, cond("amount", "<", "nan")]}).ok
    assert not bk.rule_set(None, {**base, "when": [TRF, cond("amount", "<", "inf")]}).ok
