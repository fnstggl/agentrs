import numpy as np
import torch

from swm2.v3cpu import mend as ME


def world(n=96, m=400, error=.8, seed=0):
    """Rows of three columns; the truth is a theory (column one) plus an error that is a function of column two; the third column says nothing"""
    r = np.random.default_rng(seed)
    X = r.uniform(-1.732, 1.732, (n + m, 3))
    t = X[:, 0] + error * np.sin(2 * X[:, 1])
    y = np.digitize(t, np.quantile(t[:n], [.25, .5, .75]))
    return X[:n], X[n:], y[:n], y[n:], (X[:, 0] - X[:n, 0].mean()) / X[:n, 0].std()


def loss(p, y):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-4)).mean())


def test_an_error_on_the_theorys_columns_is_learned_and_none_is_made_up():
    torch.set_num_threads(1)
    U, A, y, z, v = world()
    n = len(U)
    said = lambda c: ME.forecasts(v[None, :n], v[None, n:], [c], [0.], U, A, y, 4)
    P, w = said((0, 1))
    Q, _ = said((0, 2))
    assert loss(P["mended"], z) < loss(P["theory"], z) - .3 and w[1] > .99 and abs(loss(P["either"], z) - loss(P["mended"], z)) < .01
    assert loss(Q["mended"], z) > loss(P["mended"], z) + .3                                  # the error looked for on a column that has nothing to do with it
    assert loss(P["free"], z) > loss(P["mended"], z)                                          # with the theory fewer labels do
    U, A, y, z, v = world(error=0.)
    R, w = ME.forecasts(v[None, :n], v[None, n:], [(0, 1)], [0.], U, A, y, 4)
    assert loss(R["either"], z) < loss(R["theory"], z) + .03
    assert all(np.allclose(p.sum(1), 1, atol=1e-5) for p in (*P.values(), *R.values()))


def test_a_labelled_row_never_hears_its_own_label_and_order_or_names_do_not_matter():
    U, A, y, z, v = world(n=40, m=10)
    own, out, _ = ME.mend(v[:40], v[40:], U, A, (0, 1), y, 4)
    d2 = ((U[:, None, :2] - U[None, :, :2]) ** 2).sum(-1)
    K, t = 4 * np.outer(v[:40], v[:40]) + 4 + .36 * np.exp(-d2 / 8) + .04 * np.eye(40), ME.middles(v[:40], y, 4)
    i, rest = 7, np.arange(40) != 7
    a = np.linalg.solve(K, t)
    assert np.isclose(t[i] - a[i] / np.linalg.inv(K)[i, i], K[i, rest] @ np.linalg.solve(K[np.ix_(rest, rest)], t[rest]))      # the formula used is "without its own label"
    names = np.array([2, 0, 3, 1])
    own2, out2, _ = ME.mend(v[:40], v[40:], U, A, (1, 0), names[y], 4)
    assert np.allclose(own, own2) and np.allclose(out, out2)
