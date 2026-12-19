"""The GML layer: scoring, verification (contract + leave-one-out rejects memorisation), grounding on a NEW task with
re-inferred parameters, composition by the proposer, and that the protected baseline is untouched.

    PYTHONPATH=src /home/user/carc/venv/bin/python -m pytest -q tests/swm2/gml
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")

# a real mechanism: "every cell of colour A becomes colour B", A and B inferred from the pairs
RECOLOR = '''
def infer(pairs):
    change = {}
    for x, y in pairs:
        if len(x) != len(y) or len(x[0]) != len(y[0]):
            return None
        for rx, ry in zip(x, y):
            for a, b in zip(rx, ry):
                if a != b:
                    if change.get(a, b) != b:
                        return None
                    change[a] = b
    if len(change) != 1:
        return None
    (a, b), = change.items()
    return {"src": a, "dst": b}

def apply(grid, params):
    return [[params["dst"] if c == params["src"] else c for c in row] for row in grid]
'''
# a memoriser: looks the answer up; passes the contract, fails leave-one-out
MEMO = '''
def infer(pairs):
    return {"table": [[x, y] for x, y in pairs]}

def apply(grid, params):
    for x, y in params["table"]:
        if x == grid:
            return y
    return grid
'''
OLD = [[[[1, 2], [2, 1]], [[1, 5], [5, 1]]], [[[2, 2], [0, 1]], [[5, 5], [0, 1]]], [[[0, 2], [2, 2]], [[0, 5], [5, 5]]],
       [[[2, 0], [0, 0]], [[5, 0], [0, 0]]]]
NEW = [[[[3, 4], [4, 4]], [[3, 7], [7, 7]]], [[[4, 0], [3, 4]], [[7, 0], [3, 7]]]]      # colour 4 -> 7: new parameters


def test_pair_score():
    from swm2.gml.mechanisms import pair_score
    x, y = [[1, 1], [1, 1]], [[2, 1], [1, 1]]
    assert pair_score(x, y, y) == 1.0
    assert pair_score(x, y, x) == 0.0                       # the identity explains nothing
    assert pair_score(x, y, [[2, 2], [1, 1]]) == 0.0        # one right change, one spoiled cell
    assert pair_score(x, y, None) == 0.0 and pair_score(x, [[1]], [[1]]) == 1.0


def test_verify_admits_a_mechanism_and_rejects_a_memoriser():
    from swm2.gml.extract import verify
    v = verify(RECOLOR, OLD)
    assert v["contract"] and v["loo"] == [4, 4] and v["ok"]
    m = verify(MEMO, OLD)
    assert m["contract"] and m["loo"][0] == 0 and not m["ok"]


def test_grounding_reinfers_parameters_on_a_new_task():
    from swm2.carc.sandbox import run_programs
    from swm2.gml.mechanisms import harness, score_pairs
    res = run_programs([harness(RECOLOR, NEW)], [p[0] for p in NEW])[0]
    fit = score_pairs(NEW, res)
    assert fit["full"] and fit["score"] == 1.0
    # on a task of another kind it does not apply
    other = [[[[1, 2]], [[2, 1]]], [[[3, 4]], [[4, 3]]]]
    res = run_programs([harness(RECOLOR, other)], [p[0] for p in other])[0]
    assert not score_pairs(other, res)["full"]


def store_with_recolor():
    from swm2.gml.mechanisms import MechanismStore
    st = MechanismStore()
    st.add({"name": "single colour substitution", "roles": "a source colour", "relations": "replaced",
            "params": "src, dst", "applicability": "same shape", "code": RECOLOR,
            "evidence": {"contract": True, "loo": [4, 4], "cross_full": []}})
    return st.state


class Recorder:
    provider, model, effort = "fake", "fake", None

    def __init__(self, program):
        self.program, self.requests = program, []

    def chat(self, messages, **kw):
        self.requests.append(messages)
        return NS(text=f"RULE: scripted\n```python\n{self.program}\n```", raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, reasoning_tokens=0, cost_usd=0.0))


def open_new(L, pairs=NEW):
    obs = NS(step=0, task_id="t_new", input=[[4, 4, 3]], demo_requests_used=0, demo_cap=8)
    w = L._open(obs)
    w.pos = [list(p) for p in pairs]
    return w


def test_full_mechanism_becomes_a_member():
    from swm2.gml.learner import GMLCarcLearner
    L = GMLCarcLearner(Recorder("def transform(grid):\n    return grid"), mech_state=store_with_recolor(),
                       parallel=1, learn=False, learn_knowledge=False)
    w = open_new(L)
    assert L._try_transfer(w)
    m = next(m for m in w.members() if str(m["origin"]).startswith("mechanism:"))
    assert m["ok"] and m["out"] == [[7, 7, 3]]


def test_proposer_sees_ranked_mechanisms_and_can_compose_them():
    from swm2.gml.learner import GMLCarcLearner
    # the new task: recolour 4 -> 7 AND mirror each row: the mechanism explains part, composition explains all
    pairs = [[x, [r[::-1] for r in y]] for x, y in NEW]
    prog = "def transform(grid):\n    p = mech1_infer([[g, g] for g in [grid]]) or {'src': 4, 'dst': 7}\n" \
           "    return [r[::-1] for r in mech1_apply(grid, {'src': 4, 'dst': 7})]"
    L = GMLCarcLearner(Recorder(prog), mech_state=store_with_recolor(), parallel=1, learn=False,
                       learn_knowledge=False, gml_min=0.0)
    w = open_new(L, pairs)
    assert not L._try_transfer(w)                            # not a full explanation: no member
    msg, _ = L._first_message(w, 0, None)
    assert msg.startswith("MECHANISMS learned") and "mech1_apply(grid, params)" in msg
    assert "def _gml_mech1" in w.lib
    L._wave(w, 1)
    m = w.slots[0]
    assert m["ok"] and m["out"] == [[3, 7, 7]]               # the composed program runs with the library defined


def test_threshold_hides_unhelpful_mechanisms():
    from swm2.gml.learner import GMLCarcLearner
    other = [[[[1, 2]], [[2, 1]]], [[[3, 4]], [[4, 3]]]]
    L = GMLCarcLearner(Recorder("def transform(grid):\n    return grid"), mech_state=store_with_recolor(),
                       parallel=1, learn=False, learn_knowledge=False)
    w = open_new(L, other)
    msg, _ = L._first_message(w, 0, None)
    assert "MECHANISMS" not in msg and "_gml_" not in (w.lib or "")


def test_empty_mechanism_store_is_the_baseline_request_for_request():
    from swm2.carc.ensemble import EnsembleCarcLearner
    from swm2.gml.learner import GMLCarcLearner
    a, b = Recorder("def transform(grid):\n    return grid"), Recorder("def transform(grid):\n    return grid")
    A = EnsembleCarcLearner(a, parallel=1, learn=False, learn_knowledge=False)
    B = GMLCarcLearner(b, mech_state=None, parallel=1, learn=False, learn_knowledge=False)
    for L in (A, B):
        w = open_new(L)
        L._try_transfer(w)
        L._wave(w, 5)
    assert json.dumps(a.requests) == json.dumps(b.requests) and a.requests
