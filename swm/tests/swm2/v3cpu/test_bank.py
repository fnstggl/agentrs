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
    x = r["rough, all rows"]
    assert set(x["all questions, every recipient"]["told class over pooled choice"]) == set(BK.KINDS)


def test_a_gain_on_the_twins_and_a_loss_elsewhere_have_opposite_signs():
    """R000054/F101: gains of .04 on both twins outside, losses of .06 on *holds* and *other law*: the average over the twins says yes, the average over all recipients and questions no"""
    import bank as B
    pub, rep, prv = BK.pack(("test", 7), 3, E.TRAIN_FAM, words(), POINTS)
    from swm2.v3cpu import linked as LK
    side, names, Z = LK.sides(pub, prv), B.arms(1), []
    for a in names:
        p = np.full((3, 5, RV.ASKED), .5)                                                    # probability of the true class
        if a.endswith(": told class"):
            for g in range(3):
                for r in range(5):
                    q = BK.KINDS[prv["kind"][g, r]]
                    p[g, r, side[g, r]] = .5 * np.exp({"replaced A": .04, "replaced B": .04, "holds": -.06, "other law": -.06}.get(q, 0))
        l = np.zeros((3, 5, RV.ASKED, 4))
        np.put_along_axis(l, prv["yq"][..., None].astype(int), 1, -1)
        Z.append(np.log(np.where(l == 1, p[..., None], (1 - p[..., None]) / 3)))
    z = dict(logp=np.array(Z), arms=np.array(names), picks=np.zeros((3, 5, 1, 4), int), nodes=np.zeros((3, 1, 2, 2), int), groups=np.arange(3), seconds=0)
    o = B.judged(pub, prv, {f"rough, {s}": [1, 0, 0] for s in B.SETS}, z)["rough, own rows"]
    assert o["told class over pooled choice"][0] == .04 and abs(o["ALL five recipients, all questions (R000054/F101)"]["told class over pooled choice"][0] + .004) < 1e-3


def test_small_file_gives_the_packet_back():
    r = np.random.default_rng(3)
    pool = r.normal(size=(9, 2, 5, 5)).astype(np.float32)
    pub = dict(seed=np.arange(6), bank=pool[r.integers(9, size=(6, 4))].swapaxes(1, 2))
    small = BK.compact(pub, 7)
    back = BK.opened(small)
    assert small["pool"].shape[0] <= 9 and np.array_equal(back["bank"], pub["bank"]) and np.array_equal(back["seed"], pub["seed"]) and back.keys() == pub.keys()
    assert BK.opened(pub) is pub
