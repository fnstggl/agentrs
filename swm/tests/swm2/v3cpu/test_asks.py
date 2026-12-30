import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import asking as Q                                                                           # noqa: E402
from swm2.v3cpu import asks as AS, book as BK, chains as CH, formulas as FM, mend as ME       # noqa: E402


def test_asks_where_the_committee_disagrees_and_not_twice_the_same():
    a, b = np.tile([.9, .1], (6, 1)), np.tile([.9, .1], (6, 1))
    b[3], b[4], b[5] = [.1, .9], [.1, .9], [.5, .5]                                          # rows 3 and 4 tell the two apart, row 5 a little
    v = AS.told(np.array([.5, .5]), np.stack([a, b]))
    assert np.allclose(v[:3], 0) and v[3] > v[5] > 0 and np.isclose(v[3], v[4])
    c = AS.choose([.5, .5], np.stack([a, b]), 4, seed=1)
    assert set(c[:2]) == {3, 4} and len(set(c)) == 4
    P = np.stack([[[.95, .05], [.95, .05], [.95, .05], [.5, .5]], [[.05, .95], [.05, .95], [.95, .05], [.5, .5]], [[.05, .95], [.05, .95], [.05, .95], [.5, .5]]])      # rows 0 and 1 ask the same, row 2 something else
    assert np.mean([sorted(AS.choose([1 / 3] * 3, P, 2, seed=s)) != [0, 1] for s in range(40)]) > .6
    U = np.array([[0.], [1.], [2.], [10.], [9.9]])
    assert AS.spread(U, [0], 2) == [3, 2]


def test_no_label_of_an_open_row_is_read(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(Q, "STEPS", (16, 24, 32))
    monkeypatch.setattr(BK, "ordinary", lambda U, y, k, n, A: np.random.default_rng(int(y.sum())).dirichlet(np.ones(k), (6, len(A))))
    X, y, k = FM.problem("I.12.1", ("t", "asks"), cuts="varied")[:3]
    U = BK.unit(X)[:96]
    y = y[:96]
    for way in ("own", "conventional", "spread"):
        r = Q.bought(way, CH.person(), U, y, k, 3)
        z = y.copy()
        open_ = np.setdiff1d(np.arange(96), r[:24])
        z[open_] = (z[open_] + 1) % k
        assert len(set(r)) == 32 and r[:16] == list(range(16)) and Q.bought(way, CH.person(), U, z, k, 3)[:32] == r


def test_committee_is_half_theories_half_mended():
    X, y, k = FM.problem("I.12.1", ("t", "asks"), cuts="varied")[:3]
    U = BK.unit(X)
    M = CH.Chains(CH.person(), U[:32], y[:32], k, seed=1)
    T = Q.CO.theories(M, M.search(), U[:32], U[512:600], 12)
    w, P = ME.committee(*T, U[:32], U[512:600], y[:32], k)
    assert np.isclose(w.sum(), 1) and np.allclose(np.tensordot(w, P, 1), ME.forecasts(*T, U[:32], U[512:600], y[:32], k)[0]["half"])
