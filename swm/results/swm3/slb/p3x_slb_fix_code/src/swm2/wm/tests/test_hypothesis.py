"""Hypothesis representation: literals, thresholds, program sandbox, identity, serialisation."""
from __future__ import annotations

import pytest

from swm2.wm.hypothesis import Hypothesis, Lit, ProgramError, program, rule, simplest_in, validate_program
from swm2.wm.records import MISSING, Query


def q(amount=100.0, status="delivered", total=500.0, action="refund", t=10.0):
    return Query(pre={"order.status": status, "order.total": total}, action=action,
                 args={"order_id": "O-1", "amount": amount}, t=t)


def test_literals_on_flat_view():
    x = q().view
    assert Lit("eq", "order.status", "delivered").holds(x)
    assert Lit("le", "args.amount", 100).holds(x) and not Lit("gt", "args.amount", 100).holds(x)
    assert Lit("lep", "args.amount", "order.total").holds(x)  # relation between two features
    assert Lit("hasnt", "order.reason").holds(x) and Lit("has", "order.total").holds(x)
    assert Lit("eq", "args.order_id#prefix", "O").holds(x)  # typed-id tag feature
    assert not Lit("eq", "missing.path", 1).holds(x)  # absent feature: literal is false, not an error
    assert not Lit("eq", "flag", 1).holds({"flag": True})  # True is not 1


def test_simplest_threshold_prefers_round_and_documented_numbers():
    assert simplest_in(180, 260) == 200
    assert simplest_in(230, 240) == 230
    assert simplest_in(180, 260, constants=[250.0]) == 250.0  # a documented constant in the gap wins
    assert simplest_in(5, 5) is None


def test_rule_semantics_and_copy():
    h = rule("reward", [("eq", "action", "refund"), ("gt", "args.amount", 200)], 0.0)
    assert not h.applies(q(amount=150)) and h.applies(q(amount=250))
    assert h.predict(q(amount=250)) == 0.0 and h.action == "refund"
    c = rule("effect:order.refund", [("eq", "action", "refund")], copy="args.amount")
    assert c.predict(q(amount=42.0)) == 42.0
    assert rule("x", [], copy="nope").predict(q()) is MISSING


def test_ids_are_content_hashes_and_roundtrip():
    a = rule("reward", [("gt", "args.amount", 200), ("eq", "action", "refund")], 0.0)
    b = rule("reward", [("eq", "action", "refund"), ("gt", "args.amount", 200)], 0.0)
    assert a.id == b.id  # literal order does not matter
    d = a.to_dict()
    assert Hypothesis.from_dict(d).id == a.id
    d["pred"] = {"const": 1.0}
    with pytest.raises(ValueError):
        Hypothesis.from_dict(d)  # tampered content no longer matches its id


def test_temporal_literals_are_dated_validity():
    h = rule("reward", [("eq", "action", "refund"), ("gt", "t", 100)], 0.0)
    assert h.open_future and h.valid_interval() == (100, None)
    assert not h.applies(q(t=50)) and h.applies(q(t=150))
    assert "temporal" in h.keys() and "action:refund" in h.keys()


GOOD = """
def applies(state, action, args):
    return action == "refund" and state.get("order.status") == "delivered"
def predict(state, action, args):
    return "err:exceeds total" if args["amount"] > state.get("order.total", 0) else "ok"
"""


def test_program_hypothesis_is_validated_but_never_run_in_process():
    h = program("status", GOOD, actions=["refund"])
    assert h.kind == "program" and h.id.startswith("P-") and h.action == "refund"
    with pytest.raises(ProgramError):  # programs run only in swm2.sandbox (see test_programs.py)
        h.applies(q())
    with pytest.raises(ProgramError):
        h.predict(q())
    assert Hypothesis.from_dict(h.to_dict()).id == h.id


@pytest.mark.parametrize("src", [
    "import os\ndef applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return s.__class__\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return open('/etc/passwd')\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    while True:\n        pass\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return g.update({})\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return True\n",  # no predict
    "lambda: 1",
    # writes to the (read-only) state or to arguments, rebinding builtins, escape hatches, size and nesting caps
    "def applies(s,a,g):\n    s['x'] = 1\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    g['amount'] += 1\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "len = 3\ndef applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return _x\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return (lambda: 1)()\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return [x for x in ().__class__.__mro__]\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return getattr(s, 'get')\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return 2 ** 99999\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g, *rest):\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return " + "[" * 60 + "1" + "]" * 60 + "\n",
    "def applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n" + "#" * 7000,
    "def applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\0\n",
    "print('hi')\ndef applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n",
])
def test_program_sandbox_rejects(src):
    with pytest.raises(ProgramError):
        validate_program(src)
