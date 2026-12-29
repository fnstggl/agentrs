"""Words that ripen in use: the right word and inputs are found when a word is right, words move together without touching the old ones, and labels of another problem teach nothing"""
import numpy as np
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import ripen as RI
from swm2.v3cpu import sharpen as SH
from swm2.v3cpu import space as SP


def toy(seed, d=5):
    r = np.random.default_rng(seed)
    X = r.normal(size=(SH.ROWS + 32, d)).astype(np.float32)
    a, b = r.permutation(d)[:2], r.permutation(d)[:2]
    while set(a) == set(b):
        b = r.permutation(d)[:2]
    v = np.hypot(X[:, a[0]], X[:, a[1]]) - 1.2 + .7 * np.hypot(X[:, b[0]], X[:, b[1]]) - .8
    return X, (v > np.median(v)).astype(int), 2, (tuple(map(int, a)), tuple(map(int, b)))


def test_the_right_inputs_are_found():
    W = {"wrong": lambda a, b: np.sin(2 * a + b), "right": np.hypot}
    for s in range(3):
        X, y, k, made = toy(s)
        q, l = RI.explain(W, X, y, k)
        assert {frozenset(p) for _, p in q} == {frozenset(p) for p in made} and {n for n, _ in q} == {"right"} and l < .45


def test_losses_agree_with_the_loss_that_words_learn_from():
    X, y, k, made = toy(4)
    V = torch.as_tensor(np.stack([np.hypot(X[:100, p[0]], X[:100, p[1]]) for p in made], 1))
    y = torch.as_tensor(y[:100])
    Z = (V - V.mean(0)) / (V.std(0) + 1e-4)
    assert abs(float(RI.losses(Z[None], y, k)[0]) - float(SH.left_out(V, y, k))) < 1e-3


def test_ripening():
    torch.manual_seed(0)
    s = SP.Space(d=4, width=24, waves=4).eval()
    W = {"a": SH.Free(s, torch.zeros(4)), "b": SH.Free(s, torch.randn(4))}
    before = {n: [p.detach().clone() for p in w.parameters()] for n, w in W.items()}
    T = [toy(i) for i in range(3)]
    N, log = RI.ripen(W, [(X, y, k, [("a", p) for p in made]) for X, y, k, made in T], steps=150, every=50)
    assert min(log) < log[0] - .1
    assert all(torch.equal(p, q) for n, w in W.items() for p, q in zip(w.parameters(), before[n]))
    assert all(torch.equal(p, q) for p, q in zip(N["b"].parameters(), before["b"]))           # a word without kin stays as it is
    _, log = RI.ripen(W, [(T[i][0], T[(i + 1) % 3][1], 2, [("a", p) for p in T[i][3]]) for i in range(3)], steps=100, every=50)
    assert min(log) > log[0] - .03


def test_problem_says_nothing_but_inputs_and_labels():
    (X, y, k), made = RI.problem(("test ripen", 0), "wave", E.TRAIN_FAM, 200, 50)
    assert X.shape[0] == 250 and 6 <= X.shape[1] <= 12 and len(made) == 2 and set(np.unique(y)) <= set(range(k))
