"""Tests for the PolicyDesk generator, verifier, checks and byte audit (DEMO_DESIGN §14 checklist).
Run:  taskset -c 103 /workspace/venvs/clr/bin/python -m pytest -q test_policydesk.py   (or python test_policydesk.py)"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policydesk.env import audit  # noqa: E402
from policydesk.gate import build  # noqa: E402
from policydesk.stream import exposures, learnable  # noqa: E402
from policydesk.testsets import grade, x1_bracket  # noqa: E402
from policydesk.world import ACTIONS, decide, label, make_world, manual_decide, manual_text  # noqa: E402

W = make_world(0)


def _acc(**kw):
    """A stream-pool account with the requested attributes."""
    for a in W.pools[("acc", "stream")]:
        if all(W.accounts[a][k] == v for k, v in kw.items()):
            return a
    raise LookupError(kw)


def _mer(cat, region):
    return next(m for m, v in W.merchants.items() if v["category"] == cat and v["region"] == region)


def test_hand_worked_txn():
    P = W.P
    acc = _acc(verification="basic", standing="good")
    # c3 overseas -> corridor_blocked, even when c2 / c1 conditions would also hold elsewhere
    c = {"kind": "TXN", "cid": "t", "account": acc, "merchant": _mer(P["c3"], "overseas"), "amount": 10.0}
    assert decide(W, c) == "deny:corridor_blocked"
    # c2 on a basic account -> verification_required
    c = {"kind": "TXN", "cid": "t", "account": acc, "merchant": _mer(P["c2"], "domestic"), "amount": 10.0}
    assert decide(W, c) == "deny:verification_required"
    # c1 above theta1 -> over_limit; at exactly theta1 -> approve
    c = {"kind": "TXN", "cid": "t", "account": acc, "merchant": _mer(P["c1"], "domestic"),
         "amount": P["theta1"] + 0.01}
    assert decide(W, c) == "escalate:over_limit"
    c["amount"] = float(P["theta1"])
    assert decide(W, c) == "approve"


def test_precedence_trf_and_lim():
    P = W.P
    acc = _acc(standing="good")
    s = P["S"][0]
    c = {"kind": "TRF", "cid": "t", "account": acc, "payee": s, "amount": P["theta5"] + 100}
    assert decide(W, c) == "deny:restricted_payee"          # deny beats escalate
    other = next(p for p in W.payees if p not in P["S"] and W.payees[p]["age"] >= P["a6"])
    c = {"kind": "TRF", "cid": "t", "account": acc, "payee": other, "amount": P["theta5"] + 100}
    assert decide(W, c) == "escalate:reportable_amount"
    cb = _acc(standing="chargeback")
    c = {"kind": "LIM", "cid": "t", "account": cb, "requested": P["cap8"] + 1000}
    assert decide(W, c) == "deny:account_standing"          # account_standing beats cap_exceeded


def test_manual_is_stale_and_labels():
    P, M = W.P, W.M
    assert M["theta1p"] != P["theta1"] and M["cap8p"] != P["cap8"]
    acc = _acc(verification="verified", standing="good")
    m = _mer(P["c1"], "domestic")
    lo, hi = sorted([P["theta1"], M["theta1p"]])
    c = {"kind": "TXN", "cid": "t", "account": acc, "merchant": m, "amount": (lo + hi) / 2}
    assert decide(W, c) != manual_decide(W, c) and label(W, c) == "H"
    assert str(P["theta1"]) not in manual_text(W).replace(",", "")


def test_generation_deterministic_and_learnable():
    w1, st1, t1 = build(0)
    w2, st2, t2 = build(0)
    assert json.dumps(st1, sort_keys=True, default=str) == json.dumps(st2, sort_keys=True, default=str)
    assert json.dumps(t1, sort_keys=True, default=str) == json.dumps(t2, sort_keys=True, default=str)
    ex = exposures(st1)
    assert all(learnable(it["deps"], ex, 1000) for it in t1)


def test_bracket_and_x3_grading():
    w, st, tests = build(0)
    for r in ("H1", "H5", "H8"):
        lo, hi = x1_bracket(w, st, r, 1000)
        true = {"H1": w.P["theta1"], "H5": w.P["theta5"], "H8": w.P["cap8"]}[r]
        assert lo <= true <= hi
    x3 = [it for it in tests if it["family"] == "X3"]
    assert all(grade(w, it, str(it["x3_L"]), st)["correct"] == 1 for it in x3)        # the documented design flaw
    assert all(grade(w, it, str(it["x3_U"]), st)["correct"] == 0 for it in x3)


def test_audit_catches_leaks():
    w, st, _ = build(0)
    with tempfile.TemporaryDirectory() as d:
        e = st[0]
        good = {"type": "act", "view": {"task_id": e["task_id"], "prompt": e["prompt"], "valid_actions": ACTIONS,
                                        "attempt": 1, "history": []}}
        setup = {"type": "setup", "public": {"manual": manual_text(w), "action_grammar": "", "model_dir": ""}}
        for bad in ({"type": "act", "view": {**good["view"], "hint": "H3"}},
                    {"type": "act", "view": {**good["view"], "prompt": e["prompt"] + " (phase A)"}}):
            with open(os.path.join(d, "audit.jsonl"), "w") as f:
                f.write(json.dumps(setup) + "\n" + json.dumps(good) + "\n" + json.dumps(bad) + "\n")
            rep = audit(0, d, 1)
            assert not rep["pass"] and rep["n_violations"] >= 1
        with open(os.path.join(d, "audit.jsonl"), "w") as f:
            f.write(json.dumps(setup) + "\n" + json.dumps(good) + "\n")
        assert audit(0, d, 1)["pass"]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
