"""Units come only from rows seen, a table is read like swap.read, labels move a wrong unit back"""
import numpy as np
import torch

from swm2.v3cpu import roles as RO, swap, unitbelief as UB


def test_seen_and_table():
    r = np.random.default_rng(0)
    X = r.normal(3, 5, (200, 4))
    Y = X.copy()
    Y[50:] += 100
    assert np.array_equal(UB.seen(X, 50)[:50], UB.seen(Y, 50)[:50]) and abs(UB.seen(X, 50)[:50].mean()) < 1e-6
    t = r.normal(size=(len(RO.GRID),) * 2)
    p = r.uniform(-3, 3, (100, 2))
    assert np.allclose(UB.Table(t, RO.GRID)(torch.as_tensor(p, dtype=torch.float32)).numpy(), swap.read(t, p[:, 0], p[:, 1]), atol=2e-3)


def test_labels_move():
    r = np.random.default_rng(1)
    X = r.normal(size=(300, 5)).astype(np.float32)
    a, b = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    y = (np.abs(X[:, 1] + X[:, 2]) + np.sign(X[:, 3]) * .3 > 1).astype(int)
    t = [UB.Table(np.abs(a + b), RO.GRID), UB.Table(np.tanh(3 * a), RO.GRID)]
    Z = X.copy()
    Z[:, 1] += .5
    m = UB.moved(t, [(1, 2), (3, 4)], Z, y, 2, 300)
    assert set(m) == {1, 2, 3, 4} and .2 < m[1][0] + m[2][0] < .7
    assert np.allclose(UB.apply(Z, {1: (.5, 0.)})[:, 1], X[:, 1], atol=1e-6)
