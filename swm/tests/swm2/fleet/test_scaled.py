import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import scaled as S  # noqa: E402


def test_readings_on_known_truth():
    r = np.random.default_rng(0)
    problem = r.normal(.85, .1, 6 * 64)
    x = lambda shift, n=64: problem + shift + r.normal(0, .01, (n, 1)) + r.normal(0, .02, (n, 384))
    out = S.read({"changed": {"writes": x(0), "function off": x(.02), "12 numbers": x(-.02), "fixed rule": problem[None] + r.normal(0, .005, (1, 384))}})["changed"]
    assert out["the function carries something"]["reading"] == "YES" and out["better than the older form"]["reading"] == "NO, worse" and out["better than a tuned fixed rule"]["reading"] in ("OPEN", "less than the margin")


def test_the_lowest_factor_wins_and_ties_stay_near_one():
    assert S.pick({"0.1": .8, "1.0": .9}) == "0.1" and S.pick({"0.1": .8, "0.55": .8, "3.0": .8}) == "0.55"
