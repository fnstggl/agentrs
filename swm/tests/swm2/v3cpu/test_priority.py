"""Packet V7: the eight look alike before a purchase but for the questions, laws change independently on both sides, and the judge counts lots and preferences rightly"""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import priority as PO
from swm2.v3cpu import revise as RV


@pytest.fixture(scope="module")
def packet():
    return PO.pack("test", 3, E.TRAIN_FAM)


def test_recipients(packet):
    pub, rep, prv = packet
    for g in range(3):
        X = RV.inputs(pub["seed"][g], pub["d"][g], PO.DONOR + 4096)
        where, case, right = PO.region(prv["side"][g] * X[:, prv["column"][g]]), [PO.CASES[j] for j in prv["case"][g]], int(prv["right"][g])
        assert sorted(case) == sorted(PO.CASES) and (where[pub["first"][g]] == 1).all() and (where[pub["lots"][g, right]] == 2).all() and (where[pub["lots"][g, 1 - right]] == 0).all()
        for r, (a, b, q) in enumerate(case):
            assert (where[pub["asked"][g, r]] == (2 if q else 0)).mean() == .75
            for s, (a2, b2, q2) in enumerate(case):
                same = lambda n: np.array_equal(rep["replies"][g, r, n], rep["replies"][g, s, n])
                assert same(right) == (b == b2) and same(1 - right) == (a == a2)              # one side says nothing about the other
                assert np.array_equal(pub["asked"][g, r], pub["asked"][g, s]) == (q == q2)
        t = rep["twin"][g]
        assert all(case[t[r]][:2] == case[r][:2] and case[t[r]][2] != case[r][2] for r in range(8))
    assert not {"case", "right", "column", "side"} & (set(pub) | set(rep))


def test_judge(packet):
    pub, _, prv = packet
    p = np.full((3, 8, PO.ASKED, 4), np.log(.25))
    ask = np.array([[PO.CASES[j][2] for j in c] for c in prv["case"]])
    good = np.where(ask == 1, prv["right"][:, None], 1 - prv["right"][:, None])
    lots = np.stack([np.zeros((3, 8, 2), int), np.eye(2, dtype=int)[good], np.eye(2, dtype=int)[1 - good]])
    o = PO.judged(pub, prv, np.stack([p, p, p]), lots, ["none", "right", "wrong"], ["none"])
    assert o["over, loss with price"]["right over none"][0] == -.01 and o["loss"]["none"] == round(np.log(4), 4)
    s = o["share of buying recipients that prefer the lot of the asked region (half is chance)"]
    assert s["right"][0] == 1 and s["wrong"][0] == 0 and "none" not in s
    with pytest.raises(RV.Refused):
        PO.judged(pub, prv, np.stack([p]) + .1, lots[:1], ["none"], [])
