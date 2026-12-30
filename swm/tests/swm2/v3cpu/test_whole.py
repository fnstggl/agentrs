"""The belief about whole problems: evidence that fits nothing before it judges, places found when the operation is known, rows of the learner's own design, formulas of physics as a world I did not build"""
import numpy as np
import pytest
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import exactread as XR, formulas as FM, inquiry as IQ, joint as JT, whole as WH

torch.set_num_threads(1)
OP = lambda a, b: np.sin(1.3 * a) * b


def host(i=0):
    return IQ.Host(("test", i), OP, E.HELD_FAM)


def test_evidence_prefers_the_quantity_that_made_the_labels_and_ignores_names():
    r = np.random.default_rng(0)
    u = r.normal(0, 1, (6, 40, 1))
    y = np.searchsorted([-.4, .5], u[2, :, 0])
    U = torch.tensor(u, dtype=torch.float32)
    l = XR.evidence(U, y, 3)
    assert int(l.argmax()) == 2 and float(l.sort().values[-1] - l.sort().values[-2]) > 5
    assert torch.allclose(l, XR.evidence(U, np.array([2, 0, 1])[y], 3), atol=1e-2)              # names of classes do not matter
    assert torch.allclose(l, XR.evidence(U, y, 3, chunk=2), atol=1e-3)
    assert not XR.evidence(U[:, :0], y[:0], 3).any()


def test_host_answers_by_the_law_of_its_problem_and_bills_every_label():
    h = host()
    t = h.score(h.raw / h.dom["unit"] - h.dom["zero"])
    again = h.answer(h.raw[:400])
    assert h.bill == 400 and np.isfinite(t).all()
    assert (again == h.y[:400]).mean() > (.99 if h.noise == 0 else .5)
    c = sorted(h.true())
    X = h.raw[:300].copy()
    X[:, [j for j in range(X.shape[1]) if j not in c]] = 0                                      # columns that do not matter
    a, b = h.score(X / h.dom["unit"] - h.dom["zero"]), h.score(h.raw[:300] / h.dom["unit"] - h.dom["zero"])
    assert np.allclose(a, b)


def test_sets_are_a_prior_and_the_belief_finds_the_columns():
    A, p = IQ.sets(5)
    assert abs(float(p.exp().sum()) - 1) < 1e-5 and set(A.sum(1).tolist()) == {2., 3., 4.}
    r = np.random.default_rng(1)
    X = r.normal(0, 1, (120, 5))
    y = (X[:, 1] * X[:, 3] > 0).astype(int)
    B = IQ.Relevance(5, 2)
    B.hear(X, y)
    c = B.columns()
    assert c[1] > .95 and c[3] > .95
    assert len(B.ask(X[:7])) == 7 and (B.ask(X[:7]) > -1e-5).all()


def test_designed_rows_are_made_of_rows_seen():
    r = np.random.default_rng(2)
    U, X = r.normal(0, 1, (50, 6)), r.normal(5, 1, (9, 6))
    V = IQ.designs(r, U, X, 50, 40)
    assert V.shape == (40, 6)
    assert all(v[j] in U[:, j] or v[j] in X[:, j] for v in V for j in range(6))
    assert ((V > 3).any(1) & (V < 3).any(1)).all()                                              # both parents in every row


def test_whole_finds_places_of_a_known_operation_and_never_reads_later_labels():
    h = host(1)
    out = {n: (B.right(h.places)[0], B.tell(U[1024:1100])) for n, B, U in WH.study(h, JT.Known([OP]), "natural", (8, 160), seed=0, particles=192, rounds=2)}
    assert out[160][0] > out[8][0] and np.allclose(out[160][1].sum(1), 1)
    g = host(1)
    g.y = g.y.copy()
    g.y[8:] = 0
    n, B, U = next(WH.study(g, JT.Known([OP]), "natural", (8,), seed=0, particles=192, rounds=2))
    assert np.allclose(B.tell(U[1024:1100]), out[8][1])


def test_formulas_of_physics():
    assert len(FM.F) >= 70 and {n.split(".")[0] for n in FM.F} == {"I", "II", "III"}
    for n in FM.F:
        X, y, k, t, at = FM.problem(n, ("test",), rows=300)
        assert np.isfinite(X).all() and np.isfinite(t).all() and 2 <= k <= 5 and set(y) <= set(range(k)), n
        assert len(set(at)) == FM.F[n][0] < X.shape[1] and np.ptp(t) > 1, n
    a, b = FM.problem("I.12.1", ("test",), rows=50), FM.problem("I.12.1", ("test",), rows=50)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("name,law", [("I.12.1", lambda a, b: a * b), ("I.25.13", lambda a, b: a / b)])
def test_a_formula_orders_the_rows_as_it_says(name, law):
    X, y, k, t, at = FM.problem(name, ("test", 2), rows=400)
    from scipy.stats import spearmanr
    U = X[:, at]
    lo, hi = X[:, at].min(0), X[:, at].max(0)
    U = 1 + 4 * (U - lo) / (hi - lo)                                                            # units taken off: inputs lie between 1 and 5
    assert spearmanr(law(*U.T), t)[0] > .999


def test_a_number_found_in_one_rich_problem_is_recalled_on_other_columns():
    from scipy.stats import spearmanr
    from swm2.v3cpu import values as VA
    unit = lambda X: ((X - X[:256].mean(0)) / X[:256].std(0)).astype(np.float32)
    X, y, k, t, at = FM.problem("I.14.3", ("rich",))
    f, c, l = VA.find(unit(X)[:1024], y[:1024], k)
    assert set(c) == set(at.tolist())
    v = f(torch.tensor(unit(X)[1024:][:, c])).numpy()
    assert abs(spearmanr(v, t[1024:])[0]) > .97 and np.abs(v).max() < 3
    M = VA.Memory()
    M.add("found", f, len(c))
    M.add("other", lambda x: x[..., 0], 1)
    X, y, k, t, at = FM.problem("I.14.3", ("again",))                                            # the same law, other columns, units, classes
    U = unit(X)
    H = M.recall(U[:64], y[:64], k)
    assert H[0][1] == "found" and set(H[0][2]) == set(at.tolist())
    lo = lambda p: -np.log(p[np.arange(500), y[1024:1524]]).mean()
    P = M.answer(H, U[:64], y[:64], k, U[1024:1524])
    assert np.allclose(P.sum(1), 1) and lo(P) < lo(np.full((500, k), 1 / k)) - .3
    assert all(h[1] == "other" for h in M.recall(U[:16], y[:16], k, skip=("found",)))
    z = y.copy()
    z[64:] = 0                                                                                  # later labels are not read
    assert np.allclose(M.answer(M.recall(U[:64], z[:64], k), U[:64], z[:64], k, U[1024:1524]), P)
