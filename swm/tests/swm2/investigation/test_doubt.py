"""Belief in classes of hypotheses: the fast gains are the exact ones, scrambling leaves nothing to find, a wrong memory is rejected and a right one is used."""
import numpy as np

from swm2.investigation import builder as U
from swm2.investigation import doubt as Q
from swm2.investigation import ladder as L


def test_gains_equal_the_exact_leave_one_out_gains_for_single_steps_and_pairs():
    W = L.ladder(0)
    w = L.world(("t", 1), 2, 48, W[1])
    w.library, w.reach = list(W[0]) + list(L.short()[:9]), False
    P, C = w.candidates()
    want = w.outcomes(P, C)["loo"]
    for i in range(2):
        E = Q.residuals(w, i, 3, np.random.default_rng(0))
        g, c = Q.single(w, i, P, C, E)
        assert abs(g[0] - want[P[:, 0] == i].max()) < 1e-3 and P[c, 0] == i and abs(want[c] - g[0]) < 1e-3
        b, f = Q.pair(w, i, W[0], E)
        q = w.clone([i])
        q.library = list(W[0])
        I, _ = q.inner(0)
        assert abs(b[0] - q.outer(0, I)[0].max()) < 2e-3
        before = q.loo[0]
        Q.put(q, 0, f)
        assert np.isfinite(q.Z).all() and q.m[0] == w.m[i] + 2 and before > 0


def test_a_scrambled_search_promises_little_less_than_a_wrong_memory_and_much_less_than_a_right_one():
    A, B = L.ladder(0), L.ladder(1)
    gap = {}
    for name, tools in (("right", A[0]), ("wrong", B[2])):
        w, d = L.world(("t", 2), 6, 48, A[1]), []
        for i in range(6):
            f = Q.features(Q.pair(w, i, tools, Q.residuals(w, i, 19, np.random.default_rng(i)))[0])
            d.append(f[1] - f[2])
        gap[name] = np.median(d)
    assert gap["right"] > gap["wrong"] + 0.5


def test_nothing_is_added_where_there_is_nothing_and_kept_back_rows_never_reach_a_decision():
    r = np.random.default_rng(0)
    noise = lambda: U.World(("noise",), 6, 48, data=(r0.normal(size=(6, U.D, 48 + U.NQ)), r0.normal(size=(6, 48 + U.NQ))))
    tools = L.ladder(1)[0]
    r0 = np.random.default_rng(1)
    w = noise()
    Q.grow(w, tools, Q.null(), 1)
    assert (w.m == U.D).sum() >= 4                                                           # one in twenty may be fooled
    a, b = L.world(("t", 3), 3, 48, tools), L.world(("t", 3), 3, 48, tools)
    b.y[:, 48:] = r.normal(size=b.y[:, 48:].shape)                                           # other independent rows, same decisions
    Q.grow(a, tools, Q.null(), 2), Q.grow(b, tools, Q.null(), 2)
    assert a.names == b.names


def test_rehearsals_teach_distrust_of_a_class_that_never_keeps_its_promise():
    F = [np.array([1, 1.0, 0.3, 0.1, 0.5]), np.array([1, 2.5, 1.6, 0.1, 0.6])]
    rec = [(F, [0.8, -0.5]) for _ in range(12)]
    before, after = Q.trust(Q.learn([]))(F, 48), Q.trust(Q.learn(rec))(F, 48)
    assert before[1] > before[0] > 0 and after[0] > 0 > after[1]
    assert Q.tune(rec)[1] > Q.tune([(F, [0.2, 1.0])] * 5)[1]
