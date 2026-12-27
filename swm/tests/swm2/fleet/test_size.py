import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import size as Z  # noqa: E402
import why as W  # noqa: E402


def test_the_example_of_the_review_is_open_within_the_margin():
    g = {"96": [.004, -.001, .009], "192": [0, -.002, .002], "384": [0, -.002, .002]}
    s = Z.sentences(g, g)
    assert s["as written first, ceiling 0.010"] == "ADEQUATE" and s["within 0.005"] == "OPEN" and s["better"] == []


def test_sentences():
    ok, more, wide = [0, -.002, .002], [.008, .003, .013], [.004, -.004, .012]
    s = lambda a: Z.sentences({"96": ok, "384": a}, {"96": ok, "384": a})
    assert s(ok)["within 0.005"] == "ADEQUATE" and s(more)["as written first, ceiling 0.010"] == "TOO SMALL" and s(more)["within 0.005"] == "OPEN" and s(more)["better"] == ["384"]
    assert s([.01, .006, .014])["within 0.005"] == "NOT ADEQUATE" and s(wide)["as written first, ceiling 0.010"] == "OPEN"


def test_step_size_is_picked_by_the_mean_and_ties_go_to_the_smaller():
    rows = [[True, l, s] for l in (3e-3, 1e-2) for s in (1, 0)]
    assert Z.pick(rows, [[1.], [1.], [1.], [1.]])[0] == 3e-3
    lr, at = Z.pick(rows, [[1.], [1.], [.5], [.9]])
    assert lr == 1e-2 and at[lr] == [3, 2]
    assert Z.pick(rows, [[.8], [.8], [.5], [2.]])[0] == 3e-3                                 # a failed seed counts


def test_identical_arms_tie_failed_seeds_count_and_the_largest_may_still_improve():
    r = np.random.default_rng(0)
    base = .82 + r.normal(0, .01, (16, 1)) + r.normal(0, .01, (1, 16)) + r.normal(0, .003, (16, 16))
    grow = {k: r.normal(.01, .001, 16) for k in ("48", "384")}
    x = Z.read({k: base for k in Z.ARMS}, grow)
    assert all(v == [0, 0, 0] for v in x["gain over width 48"].values()) and x["width 48"]["within 0.005"] == "ADEQUATE" and x["256 steps"]["better"] == []
    bad = base.copy()
    bad[3] = 1.0
    y = Z.read({**{k: base for k in Z.ARMS}, "384": bad}, {"48": grow["48"], "384": grow["384"] + .01})
    assert y["gain over width 48"]["384"][0] < -.01 and y["holds beyond 256 steps"].startswith("NOT SAID")
    assert np.allclose(Z.cross(base - bad), W.cross(base - bad), atol=1e-4)
    assert Z.cross(base - bad, .9833)[1] < Z.cross(base - bad)[1]
