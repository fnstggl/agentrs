"""Words made of words: a table read by torch equals the table; a deep word without correction equals the word on the laid columns; known words open places that are no pair of inputs"""
import numpy as np
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import deep as DE, recognise as RC, swap


def f(a, b):
    return np.round(np.sin(1.7 * a) * b * .94)


def g(u, c):
    return np.maximum(u, c) - .4 * u * c


def test_moved_table_and_deep_word():
    r = np.random.default_rng(0)
    t = DE.table(f)
    x = r.normal(size=(500, 3)).astype(np.float32)
    m, w = DE.Moved(t), DE.Word(1)
    u = RC.units(lambda a, b: swap.read(t, a, b))
    with torch.no_grad():
        v = m(torch.as_tensor(x[:, :2])).numpy()
        assert np.allclose(v, (swap.read(t, x[:, 0], x[:, 1]) - u[0]) / u[1], atol=2e-3)
        known = {"f": lambda a, b: swap.read(t, a, b)}
        z = DE.laid((("f", 0, 1), 2), known, x)
        assert np.allclose(DE.Deep(m, w)(torch.as_tensor(x)).numpy(), w(torch.as_tensor(z)).numpy(), atol=5e-3)


def test_a_known_word_opens_the_place():
    hit = {"known": 0, "pairs": 0}
    for j in range(3):
        X, y, k, P, Z, I = DE.problem(("test", j), f, g, E.TRAIN_FAM, n=512, q=0)
        assert X.shape[0] == 512 and Z.shape == (512, 2) and abs(Z.std(0) - 1).max() < .3
        want = {frozenset((frozenset(p[:2]), p[2])) for p in P}
        for name, known in (("known", {"f": f}), ("pairs", None)):
            top, l = DE.spots(X, y, k, known)
            assert (np.diff(l) >= 0).all()
            hit[name] += max(sum(frozenset(frozenset(v[1:]) if isinstance(v, tuple) else v for v in s) in want for s in q) for q in top[:4])
    assert hit["known"] >= 3 and hit["pairs"] == 0
