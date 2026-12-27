"""Operations the learner makes itself: the hidden functions are outside the language, exact shortcuts equal brute force, pooling finds the functions, building on them needs memory, and no
answer looks at labels it was not given."""
import copy

import numpy as np

from swm2.investigation import forms as F
from swm2.investigation import invent as V


def rows(w):
    return [(w.Z[i, :F.D, :w.n].copy(), w.y[i, :w.n].copy()) for i in range(w.B)]


def test_hidden_functions_are_outside_the_language_and_repeatable():
    a = F.unknown("tst_", 5, 2)
    u = F._probe()
    v = [V.LEARNED[t[0]](*u) for t in a]
    b = F.unknown("tst_", 5, 2)
    assert a == b and np.allclose(v, [V.LEARNED[t[0]](*u) for t in b])
    for t, q in zip(a, v):
        assert F.additive((q - q.mean()) / q.std(), u) <= 0.5
        assert F.L.explained(F.U.apply(t, [F.Y.PROBE[0], F.Y.PROBE[1]], F.Y.PROBE.shape[1]), F.L.short()) <= 0.6


def test_leave_one_out_shortcuts_equal_refitting():
    r = np.random.default_rng(0)
    X, y, C = r.normal(0, 1, (F.D, 20)), r.normal(0, 1, 20), r.normal(0, 1, (3, 20))
    K0 = 100.0 + 3.0 * X.T @ X

    def brute(K):
        e = []
        for i in range(20):
            o = np.arange(20) != i
            e.append(y[i] - K[i, o] @ np.linalg.solve(K[np.ix_(o, o)] + np.eye(19), y[o]))
        return np.mean(np.square(e))
    assert np.allclose(F.ones(*F.ground(X, y), C, y), [brute(K0 + F.RHO * np.outer(c, c)) for c in C], rtol=1e-6)
    a, b = F.phi(X[0]), F.phi(X[1])
    assert np.allclose(F.surfaces(X, y, X[[0]], X[[1]])[0], [brute(K0 + t * (a @ a.T) * (b @ b.T)) for t in F.TAU], rtol=1e-6)


def test_the_same_computation_is_recognised_whatever_its_order_sign_and_linear_part():
    a, b = F.unknown("sam_", 3, 2)
    V.LEARNED["sam_turned"] = lambda u, v, f=V.LEARNED[a[0]]: 2 * u - 3 * f(v, u)
    assert F.same(a, ("sam_turned", 0, 1)) > 0.99 and F.same(a, b) < 0.8


def test_pooled_evidence_finds_the_functions_and_noise_gives_none():
    M = F.unknown("poo_", 1, 3)
    m = F.learn(F.Forms(name="tp_"), F.world(("t", 1), 30, 96, M))
    new = m.advance()
    assert len(new) == 3 and min(F.found(new, M)) > 0.9
    q = lambda: F.world(("e", 1), 12, 24, M)
    own, none = F.answer(q(), m.old).mean(), F.without_memory(q()).mean()
    assert own < none - 0.5                                                                  # few rows are enough for somebody who knows the function
    z = F.learn(F.Forms(name="tz_"), F.world(("t", 2), 30, 96, M, share=0.0))
    assert not z.advance()


def test_the_second_level_needs_the_first():
    W = F.ladder(11, 2, k=2)
    assert all(t[1] in W[0] for t in W[1])
    m = F.learn(F.Forms(name="tl_"), F.world(("t", 3), 20, 128, W[0]))
    m.advance()
    old = copy.copy(m.old)
    F.learn(m, F.world(("t", 4), 16, 128, W[1]))
    new = m.advance()
    assert min(F.found(new, W[1])) > 0.85 and len(m.old) > len(old)
    a = F.learn(F.Forms(name="ta_"), F.world(("t", 4), 16, 128, W[1]))
    assert max(F.found(a.advance(), W[1])) == 0.0


def test_revision_improves_the_fit_and_keeps_the_names():
    M = F.unknown("rev_", 2, 2)
    m = F.learn(F.Forms(name="tr_"), F.world(("t", 5), 16, 64, M))
    m.advance()
    before, names = F.found(m.old, M), set(m.fixed)
    a, b = F.revise(m, 150)
    assert b < a and set(m.fixed) == names and min(F.found(m.old, M)) > min(before) - 0.02


def test_answers_do_not_depend_on_hidden_labels():
    """Every learner gives the same prediction whatever the labels of the rows it is asked about: their loss against two sets of hidden labels differs exactly as one fixed prediction would."""
    M = F.unknown("hid_", 4, 2)
    m = F.learn(F.Forms(name="th_"), F.world(("t", 6), 16, 96, M))
    m.advance()
    net = F.network([F.world(("t", 6), 16, 48, M)], steps=3, rows=(16, 24))
    flat = F.Flat()
    for X, y in rows(F.world(("t", 6), 6, 96, M)):
        flat.meet(X, y)
    flat.support = [2] * len(flat.ops)

    def bend(f):
        def squared(shift):
            w = F.world(("e", 6), 3, 24, M)
            w.y[:, w.n:] += shift
            start = w.loss().copy()                                                          # before the learner works: it changes the World
            return np.exp(f(w)) * start
        return squared(1.0) + squared(-1.0) - 2 * squared(0.0)                               # mean (p - y - s)^2 is a parabola in s; its second difference is 2 only if p stays the same
    for f in (lambda w: F.answer(w, m.old), F.without_memory, net, flat.answer):
        assert np.allclose(bend(f), 2.0, atol=1e-4)
    peeks = lambda w: np.log(((0.5 * w.y[:, w.n:].mean(1, keepdims=True) - w.y[:, w.n:]) ** 2).mean(1) / w.loss())
    assert not np.allclose(bend(peeks), 2.0, atol=0.1)                                       # the test notices a learner that uses them


def test_two_learners_cannot_share_names():
    """Found in the first run of forming.py: two lineages with one name overwrote each other's operations."""
    V.LEARNED["twice_0"] = lambda u, v: u * v
    try:
        F.Forms(name="twice_")
    except ValueError:
        return
    raise AssertionError("a second learner of the same name was accepted")


def test_a_computation_is_one_function_of_its_inputs_in_every_task():
    """Inner values standardised on the rows of a task made the hidden functions of later levels different in every task, which no whole function can represent (VERIFICATION V4)."""
    W = F.ladder(21, 3, k=2)
    x = np.random.default_rng(0).normal(0, 1, (4, 300))
    for t in W[2]:
        assert np.allclose(F.U.value(t, x, 300)[:40], F.U.value(t, x[:, :40], 40))
        a, b = F.U.apply(t, x, 300), F.U.value(t, x, 300)
        assert np.isclose(abs(np.corrcoef(a, b)[0, 1]), 1, atol=1e-3)                        # only the last standardisation differs


def test_foreign_parts_stay_and_only_own_operations_are_revised():
    """An explanation built on somebody else's computation: revision used to fail, and the frozen learner lost the part."""
    import sys
    sys.path.insert(0, "experiments/swm3/investigation")
    import forming as E
    W = F.ladder(31, 2, k=2)
    T = [(x, y) for g in (0, 1) for x, y in rows(F.world(("t", 31, g), 14, 128, W[g]))]
    u = F._probe()
    before = {t[0]: V.LEARNED[t[0]](*u).copy() for t in W[0]}
    m = F.live(T, "tforeign_", days=2, material=W[0])
    q = E.Snap(m, material=W[0])
    assert all(np.array_equal(V.LEARNED[k](*u), v) for k, v in before.items())
    assert set(W[0]) <= set(q.programs) and max(F.found(m.known_programs, W[1])) > 0.9 and any(isinstance(t[1], tuple) and t[1] in W[0] for t in m.known_programs)
    d = q.digest()
    F.revise(m, 20)
    assert E.Snap(m, material=W[0]).digest() != d


def test_answers_do_not_depend_on_the_sign_of_a_stored_computation():
    import sys
    sys.path.insert(0, "experiments/swm3/investigation")
    import forming as E
    W = F.ladder(41, 2, k=1)
    (inner,), (outer,) = W
    V.LEARNED["turned_0"] = type("Turned", (), {"whole": True, "__call__": lambda self, u, v, f=V.LEARNED[inner[0]]: -f(u, v)})()
    w = lambda: F.world(("e", 41), 10, 48, [outer])
    a = E.Snap(programs=[inner, (outer[0], inner, 2)]).answer(w())
    s = E.Snap(programs=[("turned_0", 0, 1)])
    s.ops[outer[0]] = V.LEARNED[outer[0]]
    assert abs(a.mean() - s.answer(w()).mean()) < 0.05 and a.mean() < -1


def test_new_functions_differ_from_the_old_ones():
    old = F.unknown("avo_", 1, 3)
    for t in F.unknown("avn_", 2, 3, avoid=old):
        assert not any(F.Y.alike(t, q, 0.7) for q in old)
