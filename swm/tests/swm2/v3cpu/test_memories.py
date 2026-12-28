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
    assert I == J and all(np.array_equal(p[k], q[k]) for p, q in zip(P, Q) for k in p)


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


@pytest.fixture(scope="module")
def origins(m):
    from swm2.v3cpu import origins as OR
    torch.manual_seed(2)
    return OR.Origins(ME.Ledger(8, 2, 2), 2, 2).eval()


def test_a_life_with_both_memories(m, origins, life):
    from swm2.v3cpu import origins as OR
    P, D, _ = life
    quick = dict(steps=3)
    run = lambda arm, p=P, **k: OR.live_through(m, origins, p, (8, 16), arm=arm, rest=quick, **k)
    with torch.no_grad():
        n = run("none")[0]
        for arm in [a for a in OR.ARMS if a != "none"]:
            L, s, G = run(arm, truth=FA.true_directions(D, E.D))
            if arm != "told":
                assert all(torch.equal(x, y) for x, y in zip(L[0], n[0]))                    # nothing remembered, nothing changed
            assert not torch.equal(L[2][1], n[2][1]) and all(torch.isfinite(x).all() for y in L for x in y), arm
            assert all(torch.allclose(sum(x.values()), torch.ones(3), atol=1e-4) for y in s for x in y)
        a = run("fixed")
        assert len(a[2]) == 1 and torch.allclose(a[0][1][0], run("memory")[0][1][0], atol=1e-5)   # after one problem still the same
        Q = P[:2] + [dict(P[2], X=torch.zeros_like(P[2]["X"]), y=torch.zeros_like(P[2]["y"]))]
        assert all(torch.equal(x, y) for t in range(2) for x, y in zip(run("memory")[0][t], run("memory", Q)[0][t]))


def test_the_track_record_silences_what_forecasts_badly(m, origins, life, monkeypatch):
    """A memory that is made to forecast badly in every problem loses its share from problem to problem, also before the first label of the next one"""
    from swm2.v3cpu import origins as OR
    P, _, _ = LI.life(("test", 9), 4, 6)
    bad = {q: torch.full_like(v, 3.0) if q in "asl" else v for q, v in m.start(4).items()}
    monkeypatch.setattr(origins.ledger, "write", lambda *a: (bad, a[-1]))
    with torch.no_grad():
        s = {arm: [float(x[0]["inputs"].mean()) for x in OR.live_through(m, origins, P, (8, 16), arm=arm, rest=dict(steps=1))[1][1:]] for arm in ("memory", "untracked")}
    assert s["memory"][-1] < 0.6 * s["untracked"][-1]


def test_a_rest_uses_earlier_rows_only_and_starts_again(m, life):
    P, D, _ = life
    a, b = FA.Shared(3, E.D, steps=4), FA.Shared(3, E.D, steps=4)
    with torch.no_grad():
        x = [a.rest(m, p) for p in P[:2]]
        y = [b.rest(m, p) for p in P]
    assert all(torch.equal(p, q) for p, q in zip(x, y)) and a.n == 4 and a.work == 4 * 1 + 4 * 2
    assert torch.allclose(y[-1], y[-1].transpose(1, 2), atol=1e-6) and torch.linalg.eigvalsh(y[-1].double()).min() > -1e-6


def test_programs_mean_what_they_say():
    from swm2.v3cpu import programs as PG
    X = np.random.default_rng(0).normal(size=(50, 4))
    p = ("max", ("ratio", 2, 3), 1)
    assert np.allclose(PG.run(p, X), np.maximum(X[:, 2] / (0.3 + X[:, 3] ** 2), X[:, 1])) and PG.uses(p) == {1, 2, 3} and PG.size(p) == 2
    assert PG.tidy(("mul", 3, 1)) == PG.tidy(("mul", 1, 3)) and PG.tidy(("sub", 3, 1)) != PG.tidy(("sub", 1, 3))
    assert len(PG.one_step([0, 1, 2])) == 9 + 3 * 4 + 6 * 2 and PG.renamed(p, {1: 0, 2: 2, 3: 1}) == ("max", ("ratio", 2, 1), 0)


def test_the_evidence_of_one_quantity_is_its_leave_one_out_forecast():
    from swm2.v3cpu import programs as PG
    r = np.random.default_rng(1)
    z, y = PG.standard(r.normal(size=(1, 20))), r.integers(0, 2, 20)
    s = []
    for w in PG.WIDTH:
        for t in PG.SHARP:
            for Z in (np.zeros(20), z[0]):
                q = 0
                for i in range(20):
                    o = np.arange(20) != i
                    K = np.exp(-(Z[o][:, None] - Z[o][None]) ** 2 / (2 * w * w)) + PG.NOISE * np.eye(19)
                    f = np.exp(-(Z[i] - Z[o]) ** 2 / (2 * w * w)) @ np.linalg.solve(K, np.eye(2)[y[o]] - .5)
                    q += t * f[y[i]] - np.log(np.exp(t * f).sum())
                s.append(q)
    want = np.logaddexp.reduce(s[1::2]) - np.logaddexp.reduce(s[::2])
    assert abs(PG.alone(z, y, 2)[0] - want) < 1e-3


def test_a_library_finds_a_product_in_foreign_units(m):
    from swm2.v3cpu import programs as PG
    r, l = np.random.default_rng(3), PG.Library(m, beam=4)
    unit, zero = np.array([1e3, 1e-2, 5.0, 1.0]), np.array([4e4, 1.0, -7.0, 0.0])
    for t in range(4):
        X = r.normal(size=(32, 4))
        s = X[:, 0] * X[:, 1]
        l.rest(X * unit + zero, (r.permutation(2)[(s > np.median(s)).astype(int)]), 2, np.ones(4, bool))
    assert any(PG.uses(p) == {0, 1} for p in l.kept)
    z = l.quantities(X * unit + zero, m.D)
    assert z.shape == (32, m.D) and np.isfinite(z).all() and not z[:, len(l.kept):].any()


def test_a_share_for_a_change_of_origin(m, origins, life):
    """``hazard`` 0 changes nothing; all of it leaves the fresh learner alone; in between the first expectation of the memory shrinks"""
    from swm2.v3cpu import origins as OR
    P, quick = life[0], dict(steps=3)
    with torch.no_grad():
        run = lambda **k: OR.live_through(m, origins, P, (8, 16), rest=quick, **k)
        a, none = run(arm="memory"), run(arm="none")[0]
        zero, some, whole = run(arm="memory", hazard=0.0), run(arm="memory", hazard=0.3), run(arm="memory", hazard=1 - 1e-7)
    assert all(torch.equal(x, y) for r, q in zip(a[0], zero[0]) for x, y in zip(r, q)) and all(torch.allclose(x, y, atol=1e-3) for r, q in zip(whole[0], none) for x, y in zip(r, q))
    assert (some[1][1][0]["fresh"] >= a[1][1][0]["fresh"] - 1e-6).all() and (some[1][1][0]["fresh"] > a[1][1][0]["fresh"] + 1e-4).any()
