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
    assert pub["bank"].shape[:2] == (1, BK.SIZE) and sorted(np.unique(prv["what"], return_counts=True)[1]) == [2, 2, 2, 2, 4]
    assert not {"kind", "ops", "new", "node", "what", "telling"} & set(pub)
    X = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048 + RV.REF).astype(float)
    side = X[:, prv["column"]] * prv["side"] >= 0
    assert not side[pub["first"]].any() and side[pub["lots"][int(prv["telling"])]].all() and not side[pub["lots"][1 - int(prv["telling"])]].any()
    k = [BK.KINDS[i] for i in prv["kind"]]
    inside = 1 - int(prv["telling"])
    assert all(np.array_equal(host[0, inside], host[i, inside]) for i in range(5))           # before the border the five look alike
    a, b, u, c, d = (host[k.index(q), int(prv["telling"])] for q in BK.KINDS)
    assert np.array_equal(b, d) and len({x.tobytes() for x in (a, b, u, c)}) == 4
    assert not side[pub["asked"][k.index("no value")]].any() and len({str(prv["ops"][int(prv["node"])]), *map(str, prv["new"])}) == 3


def test_same_key_same_group_and_crossed_replies():
    W = words()
    P = [BK.pack(("test", 2), 2, E.TRAIN_FAM, W, POINTS) for _ in range(2)]
    assert all(np.array_equal(P[0][i][q], P[1][i][q]) for i in range(3) for q in P[0][i])
    pub, rep, prv = P[0]
    for g in range(2):
        k = [BK.KINDS[i] for i in prv["kind"][g]]
        assert np.array_equal(rep["crossed"][g, k.index("replaced A")], rep["replies"][g, k.index("replaced B")]) and np.array_equal(rep["crossed"][g, k.index("replaced B")], rep["replies"][g, k.index("replaced A")])
        assert rep["twin"][g, k.index("replaced A")] == k.index("replaced B") and rep["twin"][g, k.index("replaced B")] == k.index("replaced A") and (rep["twin"][g] >= 0).sum() == 2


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
    said = lambda q: dict(ops=prv["ops"], node=prv["node"], what=prv["what"], needs=B.needs({"new": prv["new"][None]}, 0, q))
    assert B.ceiling(said("replaced B"))[1][0] == int(prv["node"]) and B.ceiling(said("holds"), pub["bank"][0])[1] is None
    X = np.random.default_rng(0).normal(size=(400, 4))
    for (t, o, s), op in zip(B.ceiling(said("replaced A"), pub["bank"][0])[0], prv["ops"]):
        assert np.corrcoef(BK.read(t, X, (0, 1), o, s), BK.read(BK.true(str(op)), X, (0, 1)))[0, 1] > .8


def test_swapping_the_identity_only():
    import bank as B
    C = B.candidates(BK.SIZE)
    own, twin = np.zeros(98), np.zeros(98)
    i, j, k = C.index((1, 3, 1, -1)), C.index((1, 7, 0, 1)), C.index((1, 7, 1, 1))
    own[i], own[k], twin[j], twin[C.index((0, 5, 0, 1))] = 9, 3, 5, 8                         # the twin's best lies in the other node: only its ranking for this node counts
    assert B.swapped(C, own, twin) == k and B.swapped(C, own, own) == i                      # order and sign by the recipient's own evidence; the own ranking restores the choice
    for q in (0, 97):
        own = np.zeros(98)
        own[q] = 1
        assert B.swapped(C, own, twin) == q                                                  # keeping and falling back are left alone


def test_the_class_is_chosen_by_its_pooled_weight():
    import bank as B
    C = B.candidates(BK.SIZE)
    e = np.full(98, -9.)
    e[0], e[5], e[6], e[7] = 0, -.5, -.6, -.7                                                # no single edit outweighs keeping, together they do
    assert int(e.argmax()) == 0 and B.gated(C, e) == 5
    e[0] = 3
    assert B.gated(C, e) == 0 and B.gated(C, e, "edit") == 5 and B.gated(C, e, "raw") == 97
    assert C[B.gated(C, e, "edit", lambda c: c[0] == 1)][0] == 1 and B.gated(C, e, "edit", lambda c: c[1] == C[7][1] and c == C[7]) == 7


def test_two_banks_keep_their_order_and_the_arms_run():
    import bank as B
    W = words()
    W["tables"] = np.stack([W["tables"], np.stack([BK.true(o) for o in W["names"]])])
    pub, rep, prv = BK.pack(("test", 5), 1, E.TRAIN_FAM, W, POINTS)
    assert pub["bank"].shape[:3] == (1, 2, BK.SIZE)
    for t in np.flatnonzero(prv["what"][0] != "nothing"):
        a, b = pub["bank"][0, :, t]
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) > .8
    z = B.own(pub, rep, prv)
    assert z["logp"].shape == (len(B.arms(2)), 1, 5, RV.ASKED, 4) and np.isfinite(z["logp"][..., :int(pub["k"][0])]).all()
    weights = {f"{b}, {s}": [.5, .3, .2] for b in B.BANKS for s in B.SETS}
    r = B.judged(*({q: np.concatenate([v, v]) for q, v in d.items()} for d in (pub, prv)), weights, {q: np.concatenate([v, v], 1 if q == "logp" else 0) if q not in ("arms", "seconds") else v for q, v in z.items()})
    assert "choice over swapped identity" in r["sharp, own rows"] and "rough, all rows: blind selector" in r["loss (inside, outside)"]
