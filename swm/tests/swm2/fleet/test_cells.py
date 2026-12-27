import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import cells as C  # noqa: E402


def made(gap, spread, seed=0):
    """12 numbers minus written after varied practice: mean ``gap``, spread between seeds ``spread``; varied practice is worth 0.025 to the written form and 0.01 to the 12 numbers."""
    r = np.random.default_rng(seed)
    base, own = r.uniform(0.7, 0.9, (1, 384)), lambda s: r.normal(0, s, (32, 1)) + r.normal(0, 0.002, (32, 384))
    own_ = own(spread)
    own_ = own_ - own_.mean()
    varied = {"12 numbers": base + own(0.0), "written": base + own(0.0) - gap - own_}
    return {"changed": {"varied, 12 numbers": varied["12 numbers"], "varied, written": varied["written"], "uniform, 12 numbers": varied["12 numbers"] + 0.01, "uniform, written": varied["written"] + 0.025 + own(0.004)}}


def test_not_seeing_a_deficit_is_not_the_same_as_having_none():
    """The example of R000017/F52: a clear gain, and a lead of -0.020 whose interval reaches above zero."""
    x = C.read(made(-0.020, 0.068))["changed"]
    m, lo, hi = x["after varied practice"]["12 numbers minus written"]
    assert lo < -0.03 and hi > 0 and x["gain of written from varied practice"][1] > 0.02 and x["after varied practice"]["gap"] == "OPEN"


def test_a_precise_zero_passes_and_a_real_deficit_is_named():
    assert C.read(made(0.0, 0.002))["changed"]["after varied practice"]["gap"] == "SHOWN CLOSED"
    x = C.read(made(-0.02, 0.01))["changed"]
    assert x["after varied practice"]["gap"] == "NOT CLOSED" and abs(x["interaction"][0] - 0.015) < 0.003 and x["loss"]["varied, written"] > x["loss"]["varied, 12 numbers"]
