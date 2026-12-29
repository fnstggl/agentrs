"""Drawn operations are reproducible and not functions of old ones; the test never looks ahead; a founder starts empty, never sees names, and gives up a word that is not worth its price"""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu")]
import founder as FO                                                                         # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, fast as FA, lives as LI, population as PO, sharpen as SH, stream as ST, unitbelief as UB   # noqa: E402


def test_population():
    F, T, thrown = PO.draw("unit test", 3)
    G, U, _ = PO.draw("unit test", 3)
    a, b = np.random.default_rng(0).normal(size=(2, 500))
    assert all(np.array_equal(F[n](a, b), G[n](a, b)) for n in F) and T == U
    ring = PO.facts(ST.FRESH["ring"], LI.UNKNOWN)
    assert ring["nearest"] == "length" and ring["near"] > .95                                # the case that slipped through (V84)
    assert all(q["near"] <= .7 and q["one input"] <= .8 and q["lines"] <= .7 for q in T.values())
    assert PO.facts(lambda a, b: a + b)["lines"] > .99 and PO.facts(lambda a, b: a * 0) is None


def test_no_future():
    (X, y, k), _ = FO.raw_problem(("founder test", 1), "length", E.HELD_FAM)
    r, Y = np.random.default_rng(0), X.copy()
    Y[64:] = r.permutation(Y[64:]) * 7
    a, b = UB.seen(X, 64), UB.seen(Y, 64)
    assert np.array_equal(a[:64], b[:64])
    W = {"length": LI.UNKNOWN["length"], "wave": LI.UNKNOWN["wave"]}
    assert FA.explain(W, a, y, k, 64) == FA.explain(W, b, np.r_[y[:64], r.permutation(y[64:])], k, 64)


def test_founder():
    P = [FO.lived(FO.raw_problem(("founder test", "live", i), "length", E.TRAIN_FAM)) for i in range(2)]
    L = BO.Founder(seed=3, steps=60)
    assert not L.words
    old = BO.birth
    BO.birth = lambda X, y, k, seed, **q: old(X, y, k, seed, places=2, first=30, then=40, again=1)
    try:
        for p in P:
            L.live(*p)
    finally:
        BO.birth = old
    assert L.words and len(L.kin) == 2 and all({m for m, _ in q} <= set(L.words) for *_, q in L.kin)
    n = len(L.words)
    a = next(iter(L.words))
    L.words[99], L.price = BO.Word(5), 10.                                                   # at an absurd price only one word can stay
    L.kin[0] = (*L.kin[0][:3], [(99, L.kin[0][3][0][1]), (a, L.kin[0][3][1][1])])
    L.look()
    assert len(L.words) == 1 <= n
