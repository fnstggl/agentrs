"""Packet V5: packet V4 stays what it was, both sides are asked alike, even groups have nothing to turn, the judge tells sides and kinds apart"""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import linked as LK, revise as RV, roles as RO


def fitted(X, y, k):
    return lambda Z: np.eye(k)[y[((Z[:, None] - X[None]) ** 2).sum(-1).argmin(1)]] * .9 + .1 / k


@pytest.fixture(scope="module")
def made():
    a, b = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    ops = (*RO.ORDERED, *RO.EVEN)
    w = dict(names=np.array([*ops, *ops]), tables=np.array([*(LI(o, a, b) for o in ops), *(LI(o, b, a) for o in ops)], np.float32), kin=np.array([[9, 9, i // 4, 1] for i in range(8)]))      # the second half reads its inputs the other way round
    return LK.pack(("test", 0), 8, E.TRAIN_FAM, w, fitted)


def LI(o, a, b):
    from swm2.v3cpu import lives
    return lives.UNKNOWN[o](a, b)


def test_v4_is_what_it_was():
    p, h, q = RO.group(("dev", 1), E.TRAIN_FAM)
    s = np.sum([(np.where(RV.inputs(p["seed"], p["d"], RV.DONOR + 2048)[a][:, q["column"]] * q["side"] >= 0, 1, 0)).mean() for a, j in zip(p["asked"], q["kind"]) if RO.ROLES[j] != "no value"]) / 3
    assert s == pytest.approx(.75, abs=.01) and "tables" in p


def test_half_inside_half_outside_and_even_groups(made):
    pub, rep, prv = made
    s = LK.sides(pub, prv)
    for g in range(8):
        for r, j in enumerate(prv["kind"][g]):
            assert s[g, r].mean() == (0 if RO.ROLES[j] == "no value" else .5)
        at = {RO.ROLES[j]: r for r, j in enumerate(prv["kind"][g])}
        same = (rep["replies"][g, at["holds"]] == rep["replies"][g, at["roles exchanged"]]).all()
        assert same if prv["even"][g] else not same
        if prv["even"][g]:
            assert np.allclose(pub["tables"][g, 0], pub["tables"][g, 0].transpose(0, 2, 1))


def test_found_tables_are_turned_to_the_donors_order(made):
    pub, _, prv = made
    for g in range(8):
        t, f = pub["tables"][g]
        if not prv["even"][g]:                                                               # a word that reads its inputs the other way round is put right from the donor's rows
            assert np.abs(t[0] - f[0]).mean() < np.abs(t[0].T - f[0]).mean()


def test_the_judge_sees_sides_and_kinds(made):
    pub, _, prv = made
    s, k = LK.sides(pub, prv), pub["k"]
    lp = np.full((2, 8, 4, RV.ASKED, 4), -np.inf)
    for g in range(8):
        lp[:, g, :, :, :k[g]] = -np.log(k[g])
        for r in range(4):
            q = np.full((RV.ASKED, k[g]), .1 / (k[g] - 1))
            q[np.arange(RV.ASKED), prv["yq"][g, r]] = .9
            lp[1, g, r, s[g, r], :k[g]] = np.log(q[s[g, r]])                                 # the second arm knows the answers outside only
    L = LK.losses(pub, prv, lp)
    assert np.allclose(L["inside"][0], L["inside"][1]) and np.allclose(L["outside"][1][:, :3], -np.log(.9)) and np.isnan(L["outside"][:, :, 3]).all() and np.allclose(L["inside"][0], np.log(k)[:, None])
