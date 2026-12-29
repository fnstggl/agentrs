"""Packet V6: twins cannot be told apart by what everybody sees, the bank names nothing, one node changes outside only, and a word may be turned and negative"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
from swm2.investigation import episodes as E
from swm2.v3cpu import bank as BK
from swm2.v3cpu import revise as RV
from swm2.v3cpu import roles as RO


def words():
    r, names, kin, T = np.random.default_rng(0), [], [], []
    for i, o in enumerate(BK.OPS):
        for j in range(3):
            t = BK.true(o) + .05 * r.normal(size=(len(RO.GRID),) * 2)
            T.append((-t if j % 2 else t).astype(np.float32))
            names.append(o)
            kin.append((8, 0, j, i))
    return dict(tables=np.array(T), names=np.array(names), kin=np.array(kin))


POINTS = np.random.default_rng(1).normal(size=(9, len(RO.GRID), len(RO.GRID))).astype(np.float32)


def test_group():
    pub, host, prv = BK.group(("test", 1), E.TRAIN_FAM, words(), POINTS)
    assert pub["bank"].shape[0] == BK.SIZE and sorted(np.unique(prv["what"], return_counts=True)[1]) == [2, 2, 2, 2, 4]
    assert not {"kind", "ops", "new", "node", "what", "telling"} & set(pub)
    X = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048 + RV.REF).astype(float)
    side = X[:, prv["column"]] * prv["side"] >= 0
    assert not side[pub["first"]].any() and side[pub["lots"][int(prv["telling"])]].all() and not side[pub["lots"][1 - int(prv["telling"])]].any()
    k = [BK.KINDS[i] for i in prv["kind"]]
    inside = 1 - int(prv["telling"])
    assert all(np.array_equal(host[0, inside], host[i, inside]) for i in range(4))           # before the border the four look alike
    a, b, c, d = (host[k.index(q), int(prv["telling"])] for q in BK.KINDS)
    assert np.array_equal(b, d) and not np.array_equal(a, b) and not np.array_equal(a, c)
    assert not side[pub["asked"][k.index("no value")]].any() and str(prv["new"]) != str(prv["ops"][int(prv["node"])])


def test_same_key_same_group_and_crossed_replies():
    W = words()
    P = [BK.pack(("test", 2), 2, E.TRAIN_FAM, W, POINTS) for _ in range(2)]
    assert all(np.array_equal(P[0][i][q], P[1][i][q]) for i in range(3) for q in P[0][i])
    pub, rep, prv = P[0]
    for g in range(2):
        assert not np.array_equal(rep["replies"][g], rep["crossed"][g])


def test_order_and_sign_of_a_word():
    for o in ("wave", "angle"):
        for t, want in ((BK.true(o), (0, 1)), (BK.true(o).T, (1, 1)), (-BK.true(o), (0, -1)), (-BK.true(o).T, (1, -1))):
            assert BK.turned(t, o) == want or o == "angle" and BK.turned(t, o)[0] == want[0]
        X = np.random.default_rng(0).normal(size=(50, 4))
        assert np.allclose(BK.read(-BK.true(o).T, X, (1, 3), 1, -1), BK.read(BK.true(o), X, (1, 3)), atol=1e-5)


def test_candidates_and_ceilings():
    import bank as B
    C = B.candidates(BK.SIZE)
    assert len(C) == 97 and C[0] == B.KEEP and len(set(C)) == 97
    pub, host, prv = BK.group(("test", 3), E.TRAIN_FAM, words(), POINTS)
    P = {q: np.asarray(v)[None] for q, v in prv.items()}
    c = B.ceilings(pub["bank"], P, 0, "operation replaced")
    assert c["true"][1][0] == int(prv["node"]) and B.ceilings(pub["bank"], P, 0, "holds")["matched"][1] is None
    X = np.random.default_rng(0).normal(size=(400, 4))
    for (t, o, s), op in zip(c["matched"][0], prv["ops"]):
        assert np.corrcoef(BK.read(t, X, (0, 1), o, s), BK.read(BK.true(str(op)), X, (0, 1)))[0, 1] > .8
