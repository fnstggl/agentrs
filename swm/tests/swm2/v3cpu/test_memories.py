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


def test_lives_in_real_tables_use_every_row_once(monkeypatch):
    seen = []
    real = LI.CO.fit
    monkeypatch.setattr(LI.CO, "fit", lambda x: (seen.append(x.copy()), real(x))[1])
    P, I, home = LI.real_life(("test", 0), 6, 4, "held", n=16, q=24)
    assert len(P) == 4 and len({i["table"] for i in I}) == 6 and home.all()
    names = {t["name"] for t in LI.tables("train")}
    assert not names & {i["table"] for i in I}
    for b, i in enumerate(I):
        t = next(t for t in LI.tables("held") if t["name"] == i["table"])
        r = [P[u]["sd"][b] > 0 for u in range(4)]
        assert all(2 <= int(P[u]["k"][b]) <= E.C and int(P[u]["y"][b].max()) < int(P[u]["k"][b]) and len(P[u]["y"][b][:8].unique()) >= 2 for u in range(4))
        assert i["same"] or len(t["cols"]) < 4 or any(not torch.equal(r[0], x) for x in r[1:]) or i["d"] >= E.D
    Q, J, _ = LI.real_life(("test", 0), 6, 4, "held", n=16, q=24)
    assert I == J and all(torch.equal(p[k], q[k]) for p, q in zip(P, Q) for k in p)


def test_rows_of_a_real_life_are_disjoint_and_groups_stay_apart(monkeypatch):
    """A table whose first column is the number of the row: no number may come back, and the groups of questions are not those of the learning rows"""
    n, r = 3000, np.random.default_rng(0)
    group = np.repeat(np.arange(n // 3), 3)
    tab = dict(name="own", block=group, cols=[("num", np.arange(n) * 1.0), ("num", r.normal(size=n)), ("num", r.normal(size=n)), ("num", r.normal(size=n)), ("cat", r.integers(0, 3, n))])
    monkeypatch.setitem(LI._TABS, "own", type("T", (), dict(tabs=[tab]))())
    raw = []
    fit = LI.CO.fit
    monkeypatch.setattr(LI.CO, "fit", lambda x: (raw.append(None), fit(x))[1])
    keep = LI.CO.apply
    rows = []
    monkeypatch.setattr(LI.CO, "apply", lambda x, *a, **k: (rows.append(x.copy()), keep(x, *a, **k))[1])
    P, I, _ = LI.real_life(("own", 1), 1, 6, "own", n=16, q=24, same=False)
    feats = next(LI.features(tab, LI.S.rng("v3 real life", "own", 1, 0, a)) for a in range(1))
    at = [i for i, _ in feats].index(0) if any(i == 0 for i, _ in feats) else None
    assert at is not None and len(rows) == 6
    ids = [x[:, at].astype(int) for x in rows if np.any(x[:, at])]                            # where the number itself is asked for (at most twice in six) it is missing
    assert len(ids) >= 4 and len(np.unique(np.concatenate(ids))) == 40 * len(ids)
    assert all(not set(group[i[:16]]) & set(group[i[16:]]) for i in ids)
