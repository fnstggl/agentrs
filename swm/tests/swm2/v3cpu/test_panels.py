"""The independent grader of the crossed panels: the border is found from rows alone, a planted good candidate is chosen, forecasts inside cannot move a choice made outside"""
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
P = importlib.import_module("panels")


def test_border_choice_and_blindness_inside():
    r = np.random.default_rng(0)
    for side in (1, -1):
        x = r.normal(0, 1, (4000, 9))
        far = side * x[:, 4] > 0
        here = np.concatenate([x[~far][:8], x[far][:64], x[~far][100:228], x[far][100:228]]) * 3 - 5
        m, n, near = P.beyond(here, 9)
        true = side * (here[72:, 4] + 5) > 0
        assert n >= 1 and (m == true).all() and near.sum() < 60
    y = r.integers(0, 4, (2, 256))
    c = r.dirichlet(np.ones(4), (2, 6, 256))
    c[:, 3, 128:] = .01 + .96 * np.eye(4)[y[:, 128:]]                                            # good beyond the border only
    belief, out = .1 + .6 * np.eye(4)[y], np.tile(np.arange(256) >= 128, (2, 1))
    pick = P.scores(belief, c, out).argmax(1)
    assert (pick == 3).all()
    c[:, :, :128] = c[:, ::-1, :128]
    assert (P.scores(belief, c, out).argmax(1) == pick).all()
