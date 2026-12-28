import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import confirm3 as W  # noqa: E402
import confirm3_read as Q  # noqa: E402


def look(a, b):
    """Every claim's opponent has losses ``a``, the writer ``b`` (each a list that is repeated over the problems), 64 units."""
    f = lambda v: np.tile(np.resize(np.array(v, float), 480), (64, 1)) + np.random.default_rng(0).normal(0, 1e-6, (64, 1))
    return {c: {k: f(b if k == "writes, sees" else a) for k in W.ARMS} for c in W.CONDITIONS}


def test_a_margin_that_rests_on_bad_endings_is_flagged_even_if_something_is_left():
    """The example of the review: .008 raw, .003 capped, both above 0."""
    x = Q.parts(look([1.010, .806], [1.0, .800]))["home: writing against 12 numbers"]
    assert x["raw"]["verdict"] == "SUPPORTED" and abs(x["raw"]["mean"] - .008) < 1e-4 and abs(x["capped at the start"]["mean"] - .003) < 1e-4 and x["capped at the start"]["low"] > 0
    assert x["flag"].startswith("SUPPORTED raw, UNSUPPORTED when capped") and abs(x["excess above the start"]["mean"] - .005) < 1e-4


def test_an_ordinary_gain_is_not_flagged():
    for x in Q.parts(look([.808], [.800])).values():
        assert x["raw"]["verdict"] == x["capped at the start"]["verdict"] == "SUPPORTED" and not x["flag"] and x["excess above the start"]["mean"] == 0
