"""The closed form is the honest leave-one-out loss, a planted place is found, unseen rows have no say"""
import numpy as np
import torch

from swm2.v3cpu import fast as FA

W = {"sum": lambda a, b: a + b, "length": lambda a, b: np.sqrt(a * a + b * b), "product": lambda a, b: a * b}


def problem(n, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 7)).astype(np.float32)
    return X, (np.sqrt(X[:, 1] ** 2 + X[:, 4] ** 2) - 1.2 + .8 * X[:, 0] * X[:, 3] > 0).astype(int)


def test_left_out():
    r = np.random.default_rng(1)
    f, y, L = r.normal(size=(30, 6)), r.integers(3, size=30), np.zeros(3)
    Y = np.eye(3)[y] - 1 / 3
    for i in range(30):
        j = np.arange(30) != i
        p = f[i] @ np.linalg.solve(f[j].T @ f[j] + FA.NOISE * np.eye(6), f[j].T @ Y[j])
        L += [np.log(np.exp(p * t)[y[i]] / np.exp(p * t).sum()) for t in FA.SHARP]
    l = float(FA.ridge(torch.as_tensor(f[None], dtype=torch.float32), torch.as_tensor(y), 3)[0])
    assert abs(l - (np.log(3) - np.logaddexp.reduce(L)) / 30) < 1e-4


def test_place():
    X, y = problem(512)
    C, l = FA.candidates(W, X, y, 2)
    assert {(m, frozenset(p)) for m, p in C[0]} == {("length", frozenset((1, 4))), ("product", frozenset((0, 3)))}
    assert (np.diff(l) >= 0).all() and all(set(a[1]) != set(b[1]) for a, b in C)
    X2 = X.copy()
    X2[256:] = 9
    assert FA.candidates(W, X2, y, 2)[0] == C
