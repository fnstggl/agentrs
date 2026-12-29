"""The confirmation on fresh operations: balanced design, names known in a job only, verdicts that need both intervals, rows saved read off a curve"""
import collections
import importlib.util
import json
import os

import numpy as np
import pytest

from swm2.v3cpu import lives as LI
from swm2.v3cpu import stream as ST

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def script(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, "experiments", "swm3", "v3cpu", f"{name}.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_every_operation_in_four_streams_and_never_twice_with_the_same_partner():
    streams = [s for w in ST.FRESH_PAIRS for s in w]
    assert set(collections.Counter(o for s in streams for o in s).values()) == {4} and len({frozenset(s) for s in streams}) == 12
    assert all(not set(a) & set(b) for a, b in ST.FRESH_PAIRS) and not set(ST.FRESH) & set(LI.UNKNOWN)


def test_the_operations_are_those_written_down_before():
    d = json.load(open(os.path.join(HERE, "results", "swm3", "v3cpu", "FRESH_OPERATIONS.json")))
    assert set(ST.FRESH) <= set(json.dumps(d).replace('"', " ").replace(",", " ").replace(":", " ").split())
    x = np.random.default_rng(0).normal(size=(2, 500))
    for f in ST.FRESH.values():
        v = f(*x)
        assert np.isfinite(v).all() and v.std() > .1


def made(gain, long=0.0, swap=0.0, W=24, N=16, seed=0):
    r = np.random.default_rng(seed)
    base = np.stack([np.full((2 * W, N, 8), v) for v in (1.4, 1.2, 1.0)], -1) + .02 * r.normal(size=(2 * W, N, 8, 1))
    n = lambda: .02 * r.normal(size=base.shape)
    grow = np.where(np.arange(N) >= N // 2, 1.0, .3)[None, :, None, None]
    return {"given": base + .05, "within": base + n(), "stream": base - gain * grow + n(), "long": base - (gain + long) * grow + n(), "recent": base - gain / 2 * grow + n(), "swap": base - swap + n(), "told": base - .2}


def test_verdicts_and_rows_saved():
    RD = script("read")
    plan, training = {"worlds": 24, "origins": 16, "cuts": [8, 16, 32]}, [1 + w // 6 for w in range(24) for _ in range(2)]
    go = lambda L: RD.confirmed(L, slice(3, None), 8, 2, plan, training, 2)
    a, b = go(made(.05, long=.03)), go(made(0.0))
    v = lambda o: {k: q["verdict"] for k, q in o["predictions"].items()}
    assert set(v(a).values()) == {"SUPPORTED"} and v(b)["reuse without labels, fresh operations"] == "UNSUPPORTED"
    assert v(go(made(.05, swap=.05)))["reuse without labels, fresh operations"] != "SUPPORTED"          # as good with somebody else's words: no knowledge
    s = a["rows with which an arm reaches what inventing anew has with 32 (second half of the origins)"]
    assert 16 < s["long"] < s["stream"] < 32 and s["told"] == pytest.approx(16, abs=.6)


def test_rows_for():
    RD = script("read")
    assert RD.rows_for([1.4, 1.2, 1.0], 1.2, [8, 16, 32]) == pytest.approx(16) and RD.rows_for([1.4, 1.2, 1.0], 1.1, [8, 16, 32]) == pytest.approx(2 ** 4.5) and RD.rows_for([1.4, 1.2, 1.0], .9, [8, 16, 32]) is None


def test_the_plan_is_complete_and_only_a_job_learns_the_names():
    pytest.importorskip("torch")
    C = script("campaigns")
    try:
        p = C.Stream.plan("stream-confirm")
    except FileNotFoundError:
        pytest.skip("no trained networks here")
    assert len(p["jobs"]) == 24 and collections.Counter(p["learner"]) == {1: 6, 2: 6, 3: 6, 4: 6} and set(p["texts"]) == {"PREREG_STREAM_CONFIRM.md", "FRESH_OPERATIONS.json"}
    for t in range(4):
        assert collections.Counter(o for w in range(6 * t, 6 * t + 6) for s in p["streams"][w] for o in s) == {o: 4 for o in ST.FRESH}
    assert not set(ST.FRESH) & set(LI.UNKNOWN)
