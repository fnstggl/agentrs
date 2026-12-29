"""Words found together: the joint loss of many problems is the single one of ``sharpen``, the quick readout ranks like the slow one, a voice of the true place stays, singing lowers the loss, a word is a function in units of its own"""
import numpy as np
import torch

from swm2.v3cpu import chorus as CH, sharpen as SH, troupe as TR

torch.set_num_threads(1)


def some(n=5, rows=160):
    P, F = [], []
    for j in range(n):
        r = np.random.default_rng(j)
        X, a = r.normal(size=(rows, 6)), r.uniform(-1, 1, 2)
        f = lambda u, v, a=a: np.sin(1.5 * u + a[0]) * v + a[1] * u
        s = 1.4 * f(X[:, 0], X[:, 1]) + np.tanh(f(X[:, 2], X[:, 3])) + .1 * r.normal(size=rows)
        P.append((X, np.searchsorted(np.quantile(s, [1 / 3, 2 / 3]), s), 3, [((0, 1), (2, 3)), ((0, 4), (2, 5))])), F.append(f)
    return P, F


def test_losses():
    P, F = some()
    Z = torch.tensor(np.stack([np.stack([f(X[:, 0], X[:, 1]), f(X[:, 2], X[:, 3])], 1) for (X, *_), f in zip(P, F)]), dtype=torch.float32)
    y, k = torch.tensor(np.stack([q[1] for q in P])), torch.tensor([3, 3, 3, 3, 3])
    l = CH.left(Z, y, k)
    assert torch.allclose(l, torch.stack([SH.left_out(Z[j], y[j], 3) for j in range(5)]), atol=1e-4)
    wrong = torch.randn(5, 160, 2, generator=torch.Generator().manual_seed(0))
    q, w = TR.quick(Z, y, k), TR.quick(wrong, y, k)
    assert (l < .75).all() and (q < .8).all() and (w > .95).all()                            # log 3 = 1.10


def test_together():
    P, F = some()
    C = CH.Chorus(P, r=4, seed=0, rows=96)
    C.look(seeds=24)
    first = float(sum(C.total(C.L, C.z, torch.arange(96))).min())
    C.sing(steps=25)
    s, where, words = C.best()
    assert float(sum(C.total(C.L, C.z, torch.arange(96))).min()) < first and s.shape == (5,)
    assert all({frozenset(p) for p in w} <= {frozenset(p) for q in P[j][3] for p in q} for j, w in enumerate(where))
    a, b = np.random.default_rng(0).normal(size=(2, 7, 3))
    v = words[0](a, b)
    assert v.shape == (7, 3) and np.isfinite(v).all() and np.allclose(v[2], words[0](a[2], b[2]), atol=1e-5)
    D = CH.Chorus(P, r=4, seed=0, rows=96)
    D.look(seeds=24), D.sing(steps=25)
    assert torch.equal(C.L, D.L)                                                             # keyed chance


def test_troupe():
    P, _ = some()
    T = TR.Troupe(P, seed=0, rows=96, voices=3, z=3, width=12)
    run = T.learn(3, batch=3, codes=8)
    assert len(run) == 3 and all(np.isfinite(run))
    where, w = T.best(0, codes=16)
    a, b = np.random.default_rng(0).normal(size=(2, 5))
    assert len(where) == 2 and w(a, b).shape == (5,)
