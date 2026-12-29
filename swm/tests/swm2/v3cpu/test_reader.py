"""Small networks learn what a line cannot, know when labels say nothing, and the factor of rows is read off a curve rightly"""
import numpy as np

from swm2.v3cpu import reader as RD


def test_networks():
    r = np.random.default_rng(0)
    X, A = r.normal(size=(512, 5)).astype(np.float32), r.normal(size=(512, 5)).astype(np.float32)
    f = lambda Z: (Z[:, 0] * Z[:, 1] > 0).astype(int)
    p = RD.networks(X, f(X), 2, A, steps=300)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == f(A)).mean() > .85
    assert np.array_equal(p, RD.networks(X, f(X), 2, A, steps=300))
    y = r.integers(2, size=512)
    q = RD.networks(X, y, 2, A, steps=300)
    assert -np.log(q[np.arange(512), r.integers(2, size=512)]).mean() < .8                    # stops before it learns noise by heart


def test_few_rows_and_missing_class():
    r = np.random.default_rng(1)
    X = r.normal(size=(8, 4)).astype(np.float32)
    p = RD.networks(X, np.array([0, 0, 1, 1, 0, 1, 0, 1]), 4, X, steps=30)
    assert p.shape == (8, 4) and np.isfinite(p).all() and np.allclose(RD.boosted(X, np.zeros(8, int), 3, X), 1 / 3)


def test_factor():
    rows, curve = (32, 128, 512), (1., .8, .6)
    assert abs(RD.factor(rows, curve, .8) - 128) < 1e-6 and RD.factor(rows, curve, 1.2) == 32 and RD.factor(rows, curve, .5) == float("inf")
    assert abs(RD.factor(rows, curve, .7) - 256) < 1e-6
    assert abs(RD.factor(rows, (1., .8, .9), .8) - 128) < 1e-6                                # a curve that rises again
