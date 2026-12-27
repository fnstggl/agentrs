"""Can the reading of scale.py tell its four explanations apart?"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import scale as S  # noqa: E402


def made(top, skill, best, n=16, noise=0.0012, seed=5):
    """Gain over log factor is a parabola; ``top``: height for both, ``skill``: what the evolved one has more, ``best``: its best factor (the frozen one's is 3)."""
    r, x = np.random.default_rng(seed), np.log(S.FACTORS)
    curve = lambda h, b: h - 0.004 * (x - np.log(b)) ** 2 + r.normal(0, noise, (n, 1)) + r.normal(0, noise / 2, (n, len(x)))
    return {"frozen": curve(top, 3.0), "evolved": curve(top + skill, best)}


def test_each_explanation_is_found_where_it_is_true():
    assert S.read(made(0.01, 0.0, 0.3))["holds"] == ["A one number"]
    assert "B nothing left" in S.read(made(-0.001, 0.0, 0.3))["holds"]
    assert S.read(made(0.01, -0.006, 0.3))["holds"] == ["C lost skill"]
    assert S.read(made(0.01, 0.006, 0.3))["holds"] == ["D better form"]


def test_false_alarms_are_as_rare_as_the_intervals_say():
    """Equal editors of equal scale: one of the two directed statements (C, D) in about 5% of the cases."""
    said = [S.read(made(0.01, 0.0, 3.0, seed=i))["holds"] for i in range(300)]
    wrong = sum("C lost skill" in x or "D better form" in x for x in said) / 300
    assert 0.01 < wrong < 0.09 and not any("A one number" in x or "B nothing left" in x for x in said)


def test_the_factor_is_picked_on_the_other_half():
    g = np.zeros((4, 5))
    g[0::2, 4], g[1::2, 0] = 1.0, 1.0
    got, picked = S.folds({"x": g})
    assert picked["x"] == [0.1, 10.0] and got["x"].tolist() == [0, 0, 0, 0]


def test_a_factor_that_the_coordinate_cannot_express_is_reported():
    import torch
    from swm2.investigation import rule as R
    z = R.inverse(lr=1e-3, wd=1e-4)[None]
    e = S.Scaled(lambda f, h=None: (z, h), 0.1)
    a, b = (R.decode(x, [0.0, 1.0], [True, False], 32)["lr"] for x in (z, e(None)[0]))
    assert torch.allclose(b - a, torch.full_like(a, float(np.log(0.1))), atol=1e-5) and e.clipped == 0
    low = R.inverse(lr=1e-4, wd=1e-4)[None]
    e = S.Scaled(lambda f, h=None: (low, h), 0.1)
    e(None)
    assert e.clipped == 1
