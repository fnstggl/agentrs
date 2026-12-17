"""Learned-library composition search and its live learner arm (scripted proposer, real sandbox)."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")

LIB = {"ops": [
    {"name": "flip_h", "code": "def op(grid):\n    return [r[::-1] for r in grid]", "domain": {}},
    {"name": "recolour", "code": "def op(grid, a, b):\n    return [[b if v == a else v for v in r] for r in grid]",
     "domain": {"a": "colour", "b": "colour"}},
    {"name": "upscale", "code": "def op(grid, k):\n    return [[v for v in r for _ in range(k)] for r in grid for _ in range(k)]",
     "domain": {"k": [2, 3]}},
]}


def f(g):
    return [[v for v in r for _ in range(2)] for r in [[5 if x == 3 else x for x in row[::-1]] for row in g] for _ in range(2)]


XS = [[[3, 0], [0, 1]], [[1, 3, 3], [0, 0, 1]], [[3, 1], [1, 1]]]


def test_search_finds_a_new_composition():
    from swm2.gml.compose import search
    g, e = search(LIB, [[x, f(x)] for x in XS[:2]], XS[2])
    assert e is None and g == f(XS[2])


def test_signature_dedupes_equivalent_ops():
    from swm2.gml.compose import signature
    a = {"code": "def op(grid):\n    return [r[::-1] for r in grid]", "domain": {}}
    b = {"code": "def op(grid):\n    return [list(reversed(r)) for r in grid]", "domain": {}}
    c = {"code": "def op(grid):\n    return grid[::-1]", "domain": {}}
    assert signature(a) == signature(b) != signature(c)


class Never:
    provider, model, effort = "fake", "fake", None

    def __init__(self):
        self.n = 0

    def chat(self, messages, **kw):
        self.n += 1
        return NS(text="RULE: x\n```python\ndef transform(grid):\n    return grid\n```",
                  raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, reasoning_tokens=0, cost_usd=0.0))


def test_live_arm_solves_with_no_model_call_and_empty_library_is_baseline():
    from continual_arc.env import DemosFeedback, RequestDemos, Submit, SubmitFeedback
    from continual_arc.tasks import Pair
    from swm2.gml.compose import ComposeCarcLearner
    for lib, expect_calls in ((LIB, 0), ({"ops": []}, None)):
        llm = Never()
        L = ComposeCarcLearner(llm, library=lib, parallel=1, learn=False, learn_knowledge=False, max_calls=5)
        n_d, solved = 0, False
        for _ in range(40):
            obs = NS(step=0, task_id="t", input=XS[2], demo_requests_used=n_d, demo_cap=8)
            act = L.act(obs)
            if isinstance(act, RequestDemos):
                x = XS[n_d]
                n_d += 1
                L.observe(obs, act, DemosFeedback(pairs=[Pair(x, f(x))], refused=False, demo_requests_used=n_d))
            elif isinstance(act, Submit):
                solved = act.grid == f(XS[2])
                L.observe(obs, act, SubmitFeedback(correct=solved, valid=True, attempts_used=0, failed=False))
                break
            else:
                break
        if expect_calls == 0:
            assert solved and llm.n == 0 and L.c["compose_found"] == 1
        else:
            assert llm.n > 0 and L.c["compose_found"] == 0
