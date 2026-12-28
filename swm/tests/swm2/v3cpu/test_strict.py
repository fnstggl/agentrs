"""The stricter interval and the stronger conventional rival that the results verifier of V54 asked for"""
import importlib.util
import os
import sys

import numpy as np

from swm2.v3cpu import panel as PA

D = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu")
sys.path.insert(0, D)
_s = importlib.util.spec_from_file_location("v3cpu_read", os.path.join(D, "read.py"))
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)


def test_strict_interval_covers_with_few_sources_where_the_bootstrap_does_not():
    r, fam, hit = np.random.default_rng(0), [s for s in "abcdef" for _ in range(8)], np.zeros(2)
    for _ in range(300):
        d = np.repeat(r.normal(size=6), 8)[None] + .3 * r.normal(size=(4, 1)) + .5 * r.normal(size=(4, 48))
        for j, q in enumerate((R.interval(d, fam, 300), R.strict(d, fam))):
            hit[j] += q[1] <= 0 <= q[2]
    assert hit[1] / 300 > .92 and hit[0] / 300 < .9


def test_both_give_the_mean_over_sources():
    r = np.random.default_rng(1)
    d, fam = r.normal(size=(3, 12)), list("aabbbbbbbccc")
    m = np.mean([d[:, [i for i, f in enumerate(fam) if f == g]].mean() for g in "abc"])
    assert abs(R.interval(d, fam)[0] - m) < 1e-3 and abs(R.strict(d, fam)[0] - m) < 1e-3
    assert R.strict(d[:1], fam)[1] < m < R.strict(d[:1], fam)[2]                              # one training only


def test_the_rival_with_scales_finds_the_input_that_matters():
    r = np.random.default_rng(2)
    X, Xq = r.normal(size=(64, 8)), r.normal(size=(200, 8))
    X[:, 7] = Xq[:, 7] = 0                                                                    # an input this problem does not have
    p = PA.scaled(X, (X[:, 2] > 0).astype(int), 3, Xq)
    assert p.shape == (200, 3) and np.allclose(p.sum(1), 1) and (p[:, :2].argmax(1) == (Xq[:, 2] > 0)).mean() > .85
    one = PA.scaled(X[:5], np.zeros(5, int), 2, Xq)                                           # a single class so far
    assert np.allclose(one.sum(1), 1) and (one[:, 0] > .9).all()
