import numpy as np

from swm2.investigation import builder as U


def test_closed_form_equals_refitting():
    w = U.World(("t",), 4, 32, "practice")
    w.add(*w.candidates(), U.loo()(w, *w.candidates()))
    P, C = w.candidates()
    o = w.outcomes(P, C)
    assert np.abs(w.promise(P, C) - o["loo"]).max() < 1e-9
    r = np.random.default_rng(0)
    for c in r.choice(len(P), 12, replace=False):
        b = P[c, 0]
        A = np.concatenate([w.Z[b, :w.m[b]], C[c:c + 1]])
        T = A[:, :w.n]
        G = T @ T.T + w.lam[b] * np.eye(len(A))
        p = np.linalg.solve(G, T @ w.y[b, :w.n]) @ A
        assert abs(np.log(w.loss()[b]) - np.log(((w.y[b] - p)[w.n:] ** 2).mean()) - o["gain"][c]) < 1e-8
        e = []
        for k in range(w.n):                                                                 # leave-one-out by really leaving one out (the mean of y stays: 1/n in h)
            q = np.arange(w.n) != k
            G1 = A[:, :w.n][:, q] @ A[:, :w.n][:, q].T + w.lam[b] * np.eye(len(A))
            e.append(w.y[b, k] - np.linalg.solve(G1, A[:, :w.n][:, q] @ w.y[b, :w.n][q]) @ A[:, k])
        h0 = o["h"][c] - 1 / w.n
        e1 = (w.y[b] - p)[:w.n] / (1 - h0)
        assert np.allclose(e, e1, atol=1e-6)


def test_choices_do_not_read_independent_rows():
    a, b = U.World(("t2",), 6, 24), U.World(("t2",), 6, 24)
    b.y[:, b.n:] = np.random.default_rng(1).normal(size=b.y[:, b.n:].shape)
    U.grow(a, U.loo(), 3), U.grow(b, U.loo(), 3)
    assert a.names == b.names


def test_abstractions_are_executed_and_named():
    t = ("gate", ("mul", 0, 1), 2)
    w = U.World(("t3",), 2, 24, library=[t])
    P, C = w.candidates()
    c = int(np.flatnonzero(P[:, 1] == len(U.OPS))[0])
    w.add(P, C, np.array([c if P[c, 0] == 0 else -1, -1]))
    i = [int(v[1:]) for v in w.names[0][-1][0][3:-1].split(",")]
    x = w.Z[0]
    assert np.allclose(w.Z[0, U.D], U.std(U.std(x[i[0]] * x[i[1]], w.n) * (x[i[2]] > 0), w.n)) and w.trees[0][-1] == ("gate", ("mul", i[0], i[1]), i[2])


def test_a_program_node_and_its_stored_tree_are_the_same_computation():
    w = U.World(("t6",), 8, 48, "deeper")
    U.grow(w, U.loo(0.0), 6)
    for i in range(w.B):
        for j in range(U.D, w.m[i]):
            assert np.allclose(U.apply(w.trees[i][j], w.Z[i, :U.D], w.n), w.Z[i, j], atol=1e-8)
    t = ("abs", ("mul", 0, 1))
    v = U.World(("t6",), 2, 48, library=[t, ("max", 0, 1)])
    for turn in range(3):                                                                    # abstractions on top of abstractions
        P, C = v.candidates()
        c = [int(np.flatnonzero((P[:, 0] == b) & (P[:, 1] >= len(U.OPS)))[-1]) for b in range(2)]
        v.add(P, C, c)
    assert all(np.allclose(U.apply(v.trees[i][j], v.Z[i, :U.D], v.n), v.Z[i, j], atol=1e-8) for i in range(2) for j in range(U.D, v.m[i])) and v.names[0][-1][1] > 2


def test_untrained_judge_is_the_conventional_method():
    a, b = U.World(("t4",), 6, 24), U.World(("t4",), 6, 24)
    U.grow(a, U.loo(), 4), U.grow(b, U.judged(U.Judge()), 4)
    assert a.names == b.names


def test_description_does_not_read_independent_rows_and_learning_changes_the_judge():
    import torch
    a, b = U.World(("t5",), 3, 24), U.World(("t5",), 3, 24)
    b.y[:, b.n:] += 5
    b.fit()
    (P, C), (P2, C2) = a.candidates(), b.candidates()
    x, y = U.describe(a, P, C, a.outcomes(P, C)), U.describe(b, P2, C2, b.outcomes(P2, C2))
    assert all(torch.equal(p, q) for p, q in zip(x, y))
    net = U.Judge()
    U.learn(net, 3, U.practice(4), turns=2)
    assert float(net.out.weight.abs().sum()) > 0


def test_fast_evaluation_in_a_search_equals_the_exact_one():
    from swm2.investigation import ladder as L
    r, n = np.random.default_rng(0), 48
    x = r.normal(size=(3, 200, n))
    for t in [*L.short()[::7], *[q for l in L.ladder(0)[1:3] for q in l]]:
        a, b = U.apply(t, x, n), U.swift(t, x.astype(np.float32), n)
        assert b.dtype == np.float32 and np.quantile(np.abs(a - b), 0.999) < 1e-3
