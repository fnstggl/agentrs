import numpy as np
import torch

from swm2.v3cpu import correction as CO, planes as PL


def world(n, m, f, seed=0, k=4, d=6):
    r = np.random.default_rng(seed)
    X = r.uniform(1, 5, (n + 256 + m, d))
    v = f(X)
    y = np.searchsorted(np.quantile(v, np.arange(1, k) / k), v)
    u = np.stack([X, np.log(X)], 1).transpose(2, 1, 0)                                       # two scales: as it is, and its logarithm
    T = (u - u.mean(-1, keepdims=True)) / u.std(-1, keepdims=True)
    return T, y, k


signed = lambda X: X[:, 0] * X[:, 1] * (X[:, 2] - X[:, 3])


def test_the_two_parts_are_found_without_being_told_how_they_are_joined():
    torch.set_num_threads(1)
    T, y, k = world(128, 0, signed)
    M = PL.Planes(T[..., :384], y[:128], k)
    H = M.search()
    best = {tuple(sorted((c, w * p[0][2]) for c, _, w in p)) for p in H[0][1]}
    assert best == {((0, 1.), (1, 1.)), ((2, 1.), (3, -1.))}, H[0]


def test_one_name_for_the_same_plane_and_the_evidence_does_not_hang_on_it():
    T, y, k = world(40, 0, signed, seed=1)
    M = PL.Planes(T[..., :296], y[:40], k)
    a, b = ((2, 1, -1.), (3, 1, 1.)), ((1, 0, 1.), (0, 0, 1.))
    assert M.said(a, b) == M.said(b, tuple((c, s, -w) for c, s, w in reversed(a)))
    P = torch.stack([torch.stack([M.part(p)[:40] for p in q], 1) for q in ((a, b), (b, tuple((c, s, -w) for c, s, w in a)))])
    v = M.marks(P)
    assert abs(float(v[0] - v[1])) < 1e-8
    y2 = (np.asarray(y[:40]) + 1) % k                                                        # other names of the classes
    assert abs(float(PL.Planes(T[..., :296], y2, k).marks(P)[0] - v[0])) < 1e-8


def test_a_free_function_on_the_right_plane_beats_one_on_all_columns():
    T, y, k = world(96, 400, signed, seed=2)
    n, X = 96, T[:, 0]
    M = PL.Planes(T[..., :n + 256], y[:n], k)
    h = M.said(((0, 1, 1.), (1, 1, 1.)), ((2, 0, 1.), (3, 0, -1.)))
    V, W, C, p = PL.places(M, [(0., h)], T[..., :n + 256], T[..., n + 256:])
    U, A, yq = X[:, :n].T, X[:, n + 256:].T, y[n + 256:]
    lo = lambda P: -np.log(np.maximum(P[np.arange(400), yq], 1e-4)).mean()
    on = CO.Corrected(V, W, C, p, U, A, y[:n], k, "sum", chains=12, resample=True)
    off = CO.Corrected(V, W, [tuple(range(6))] * len(V), p, U, A, y[:n], k, "sum", chains=12, resample=True)
    a, b = lo(on.forecasts(warm=20, steps=20)[0]), lo(off.forecasts(warm=20, steps=20)[0])
    assert a < b - .15 and on.evidence > off.evidence + 3
