import numpy as np
import torch

from swm2.v3cpu import direct as DI, joins as JO, planes as PL, readers as RE


def world(n, m, f, seed=0, k=4, d=7):
    r = np.random.default_rng(seed)
    X = r.uniform(1, 5, (n + 256 + m, d))
    v = f(X)
    y = r.permutation(k)[np.searchsorted(np.quantile(v, np.arange(1, k) / k), v)]
    u = np.stack([X, np.log(X)], 1).transpose(2, 1, 0)
    return torch.tensor((u - u.mean(-1, keepdims=True)) / u.std(-1, keepdims=True)), y, k


signed = lambda p, q: torch.exp(.45 * p) * q


def learned():
    """An operation from one law a b (c - d), 256 labels, on the plane the search finds"""
    T, y, k = world(256, 0, lambda X: X[:, 0] * X[:, 1] * (X[:, 2] - X[:, 3]))
    h = PL.Planes(T, y[:256], k).search()[0][1]
    heard = RE.Heard(y[:256], k)
    S = JO.Search(T, y[:256], k, [JO.Join(torch.ones(1, JO.KNOTS), torch.ones(1, JO.KNOTS))], heard)
    return JO.fit([(S.raw(h[0], T), S.raw(h[1], T))], [heard], steps=200, starts=2)[0]


def test_one_law_teaches_an_operation_and_another_law_uses_it():
    torch.set_num_threads(1)
    J = learned()
    assert JO.alike(J, signed) > .97 and JO.alike(lambda p, q: p + q, signed) < .85
    T, y, k = world(96, 600, lambda X: X[:, 4] * X[:, 1] * X[:, 6] * np.log(X[:, 5] / X[:, 0]), seed=3)
    A, yq, heard = T[..., 352:], y[352:], RE.Heard(y[:96], k)
    lo = lambda P: -np.log(np.maximum(P[np.arange(600), yq], 1e-4)).mean()
    S = JO.Search(T[..., :352], y[:96], k, [J], heard)
    H = S.search()
    P, e = S.forecasts(H, A)
    plain = JO.Search(T[..., :352], y[:96], k, [JO.Join(torch.stack([JO.AT, torch.ones(JO.KNOTS)]), torch.stack([torch.ones(JO.KNOTS), JO.AT]))], heard)      # the operation "sum", same search
    G = plain.search()
    Q, f = plain.forecasts(G, A)
    assert lo(P) < lo(Q) - .3 and e > f + 8, (lo(P), lo(Q), e, f)
    assert {c for p in H[0][1] for c, _, _ in p} == {4, 1, 6, 5, 0}
    v = S.value(H[0][1], S.way[H[0][1]])                                                     # the evidence reported is the exact one of the plane that is reported
    want = float(heard.evidence(v[None])[0]) + S.price(H[0][1]) + S.usual[0]
    assert abs(want - H[0][0]) < 1e-3


def test_nothing_of_the_asked_rows_or_of_later_labels_is_used():
    T, y, k = world(48, 100, lambda X: X[:, 0] * (X[:, 2] - X[:, 3]), seed=5)
    J = JO.Join(torch.exp(.45 * JO.AT)[None], JO.AT[None])
    out = []
    for last in (T[..., 304:], T[..., 304:354]):
        S = JO.Search(T[..., :304], y[:48], k, [J], RE.Heard(y[:48], k))
        out.append(S.forecasts(S.search(), last)[0][:50])
    assert np.array_equal(*out)


def test_curves_and_likeness():
    J = JO.Join(torch.exp(.45 * JO.AT)[None], JO.AT[None])
    p, q = torch.tensor([0., 2.]), torch.tensor([1.5, -7.])
    assert torch.allclose(J(p.double(), q.double()), torch.exp(.45 * p.double()) * q.double(), atol=1e-6)      # on a knot, and beyond the ends in a line
    assert JO.alike(J, lambda p, q: -signed(-q, p)) > .995
