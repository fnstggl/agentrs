"""A planted place is found among all others, told places are the only ones looked at, the trained judge prefers the quantities that carry the labels, shares follow the evidence"""
import numpy as np
import pytest

from swm2.v3cpu import practice as PR, recognise as RC

W = {"sum": lambda a, b: a + b, "length": lambda a, b: np.sqrt(a * a + b * b)}


def problem(n, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6)).astype(np.float32)
    s = np.sqrt(X[:, 1] ** 2 + X[:, 4] ** 2) - 1.2 + .8 * (X[:, 0] + X[:, 3])
    return X, (s > 0).astype(int)


def test_candidates():
    X, y = problem(512)
    C, l, Z = RC.candidates(W, X, y, 2)
    assert {(m, frozenset(p)) for m, p in C[0]} == {("length", frozenset((1, 4))), ("sum", frozenset((0, 3)))}
    assert (np.diff(l) >= 0).all() and Z.shape == (24, 512, 2) and len({tuple(sorted(map(str, c))) for c in C}) == 24
    T, _, _ = RC.candidates(W, X, y, 2, places=[(4, 1), (2, 5)])
    assert all({frozenset(p) for _, p in c} == {frozenset((1, 4)), frozenset((2, 5))} for c in T)


def test_weights():
    o, w = RC.weights(np.array([.5, .4, .9, .41]), 10)
    assert o[0] == 1 and abs(w.sum() - 1) < 1e-9 and w[0] > w[1] > w[2] and abs(w[1] / w[0] - np.exp(-.1)) < 1e-6


def test_judge():
    try:
        m = PR.load("rel.learned.1")
    except FileNotFoundError:
        pytest.skip("the trained learner is not in the repository")
    X, y = problem(64, 1)
    good = np.stack([W["length"](X[:, 1], X[:, 4]), W["sum"](X[:, 0], X[:, 3])], 1)
    Z = np.stack([good, X[:, [2, 5]], X[:, [2, 1]]])
    Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    l = RC.judged(m, Z, y, 2)
    assert l.argmin() == 0 and l[0] < .5 < l[1]
