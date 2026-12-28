"""Lives in domains, memory of forms, directions of its own: what must hold whatever has been trained."""
import numpy as np
import pytest
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import factors as FA
from swm2.v3cpu import lives as LI
from swm2.v3cpu import memory as ME
from swm2.v3cpu import relations as RE


@pytest.fixture(scope="module")
def m():
    torch.manual_seed(0)
    m = RE.Relations(K=2, M=2, H=8, first=2, again=1)
    with torch.no_grad():
        for p in (m.out.weight, m.global_[-1].weight, m.trust[-1].weight):
            p.normal_(0, 0.2, generator=torch.Generator().manual_seed(5))
    return m.eval()


@pytest.fixture(scope="module")
def life():
    return LI.life(("test", 1), 3, 3, turned=True)


def test_a_turned_world_is_the_straight_one_in_other_coordinates():
    a, D, _ = LI.life(("test", 2), 2, 2)
    b, F, _ = LI.life(("test", 2), 2, 2, turned=True)
    for x, y, i in [(a[t], b[t], i) for t in range(2) for i in range(2)]:
        assert torch.equal(x["y"][i], y["y"][i]) and torch.equal(x["yq"][i], y["yq"][i])     # same labels, same rows
        d = D[i]["d"]
        assert np.array_equal(D[i]["active"], F[i]["active"]) and np.allclose(F[i]["turn"] @ F[i]["turn"].T, np.eye(d), atol=1e-10)


def test_only_the_origin_is_shared(life):
    P, D, home = life
    assert home.all() and all(not torch.equal(P[0]["y"], P[t]["y"]) and not torch.allclose(P[0]["X"], P[t]["X"]) for t in (1, 2))
    Q, F, h = LI.life(("test", 1), 3, 3, foreign=1.0)
    assert h[:, 0].all() and not h[:, 1:].any()


def test_the_outer_product_is_the_change_of_the_forecast(m, life):
    ep = life[0][0]
    R = m.rows(ep["X"][:, :16], ep["y"][:, :16], ep["k"])
    f = {q: v.detach() for q, v in m.start(3).items()}
    w = torch.tensor([[0.3, 0.7]]).expand(3, 2)
    S, A = m.solve(f, R)

    def scores(X):
        d = R["X"][:, :, None] - X[:, None]
        G = m.similar(f, (d.abs(), d * d), R["X"][:, :, None] * X[:, None])
        return (((A @ G).transpose(2, 3) @ R["Y"][:, None]) * w[:, :, None, None]).sum(1)
    with torch.no_grad():                                                                    # finite differences between the kinks of the absolute differences
        J, h = [], 1e-3
        for j in range(E.D):
            e = torch.zeros(E.D)
            e[j] = h
            J.append((scores(R["X"] + e) - scores(R["X"] - e)) / (2 * h))
        J = torch.stack(J, -1)
        want = torch.einsum("bnci,bncj->bij", J, J)
        want = want / want.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]
    assert torch.allclose(FA.used(m, f, R, w), want, atol=2e-2)


def test_directions_are_carried_exactly_between_scales(life):
    """The same raw directions, whatever scales the first eight rows of a problem suggest"""
    P, D, _ = life
    T = FA.true_directions(D, E.D)
    fa = FA.Factors(2, 2)
    for ep in P:
        V, l = fa.coordinates(T, ep["sd"], 1)
        for b, d in enumerate(D):
            n, k = d["d"], len(d["active"])
            hidden = torch.as_tensor(d["turn"][d["active"]]).float() * ep["sd"][b, :n][None]  # how the hidden quantities depend on the standardized inputs
            lead = V[b][:, :k]
            rest = hidden @ V[b][:n, k:]
            assert float(rest.abs().max()) < 1e-3 * float(hidden.abs().max()) and torch.allclose(lead.T @ lead, torch.eye(k), atol=1e-5)
    assert np.allclose(FA.caught(T, D), 1, atol=1e-6)


def test_an_empty_memory_changes_nothing_and_a_full_one_does(m, life):
    P = life[0]
    torch.manual_seed(1)
    for bd in (ME.Boundary(8, 2), ME.Ledger(8, 2, 2)):
        with torch.no_grad():
            a, _ = ME.live_through(m, bd, P, (8, 16), graph=False)
            n, _ = ME.live_through(m, bd, P, (8, 16), graph=False, arm="none")
        assert all(torch.equal(x, y) for x, y in zip(a[0], n[0])) and not torch.allclose(a[1][1], n[1][1])
    fa = FA.Factors(2, 2)
    with torch.no_grad():
        a, s, G = FA.live_through(m, fa, P, (8, 16))
        n, _, _ = FA.live_through(m, fa, P, (8, 16), arm="none")
    assert all(torch.equal(x, y) for x, y in zip(a[0], n[0])) and not torch.allclose(a[1][1], n[1][1])
    assert torch.allclose(G[-1].diagonal(dim1=1, dim2=2).sum(1), torch.ones(3), atol=1e-4)


def test_later_problems_never_reach_earlier_ones(m, life):
    P = life[0]
    Q = P[:2] + [dict(P[2], X=torch.zeros_like(P[2]["X"]), y=torch.zeros_like(P[2]["y"]))]
    fa, bd = FA.Factors(2, 2), ME.Ledger(8, 2, 2)
    with torch.no_grad():
        for f in (lambda p: FA.live_through(m, fa, p, (8, 16))[0], lambda p: ME.live_through(m, bd, p, (8, 16), graph=False)[0]):
            a, b = f(P), f(Q)
            assert all(torch.equal(x, y) for t in range(2) for x, y in zip(a[t], b[t]))
