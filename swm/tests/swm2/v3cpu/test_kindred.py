"""Words from a kind: the bed keeps what its words share, seeds are scored as single words are, a word is born at its place, a life runs and stores"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import kindred as KE                                                                         # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import kindred as KN, sharpen as SH, unitbelief as UB                        # noqa: E402

A = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(-2, 2, 21), indexing="ij")
corr = lambda u, v: abs(np.corrcoef(np.ravel(u), np.ravel(v))[0, 1])


def family(r):
    a, b = r.uniform(1.5, 3), r.uniform(0, 6)
    return lambda x, y=None: np.sin(a * (x if y is not None else x[..., 0]) + b) * (y if y is not None else x[..., 1])


def test_bed_and_seeds():
    r = np.random.default_rng(0)
    f = [family(r) for _ in range(40)]
    turned = [g if i % 2 else (lambda x, y, g=g: g(y, x)) for i, g in enumerate(f)]
    bed, plain = KN.Bed(turned), KN.Bed(())
    new = family(r)
    want = lambda b: min(float(b.lay(g) @ b.lay(g)) for g in (new, lambda x, y: new(y, x)))
    assert want(bed) < .5 * want(plain)                                                      # a relative costs less in the bed than in none, in either order of its inputs
    assert corr(bed.born(bed.lay(new))(*A), new(*A)) > .98
    x, k = torch.tensor(r.normal(size=(60, 4)), dtype=torch.float32), 3
    y = torch.tensor(r.integers(0, k, 60))
    P, Q = bed.G.see(x[:, [0, 1]]) @ bed.L, bed.G.see(x[:, [2, 3]]) @ bed.L
    S = torch.randn(5, len(bed.L))
    one = [float(l + c / 60) for l, c in (KN._cost(P, Q, s, y, k, 1.) for s in S)]
    assert np.allclose(KN.looked(P, Q, S, y, k, 1.).numpy(), one, atol=2e-3)


def test_birth_and_life(tmp_path):
    op = family
    X, y, k, f, made = KE.problem("kindred test", 0, op, "live", 0, E.TRAIN_FAM)
    again = KE.problem("kindred test", 0, op, "live", 0, E.TRAIN_FAM)
    assert np.array_equal(X, again[0]) and np.array_equal(y, again[1])
    Z = UB.seen(X, SH.ROWS)[:SH.ROWS]
    w, p, s, _ = KN.birth(Z, y[:SH.ROWS], k, KN.Bed([KE.operation(op, "t", j) for j in range(24)]), told=made, first=30, then=60)
    assert max(corr(w(*A), f(*A)), corr(w(*A).T, f(*A))) > .8
    L = KN.Kin(again=False)
    for j in range(3):
        q = KE.problem("kindred test", 0, op, "live", j, E.TRAIN_FAM)
        L.live(UB.seen(q[0], 200)[:200], q[1][:200], q[2])
    assert len(L.words) == 3 and len(L.log) == 3 and len(L.bed().old) == 3 and len(L.bed(leave=1).old) == 2
