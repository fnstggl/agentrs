"""Recipients that agree on what is given and differ on what has to be bought."""
import numpy as np
import pytest

from swm2.investigation import episodes as E
from swm2.v3cpu import revise as RV


def test_the_group():
    telling = []
    for i in range(12):
        pub, host, prv = RV.group(("test", i), E.TRAIN_FAM)
        X, k = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048), int(pub["k"])
        z = prv["side"] * X[:, prv["column"]] < 0
        t, at = int(prv["telling"]), {RV.KINDS[j]: i for i, j in enumerate(prv["kind"])}
        assert z[pub["first"]].all() and not z[pub["lots"][t]].any() and z[pub["lots"][1 - t]].all()
        assert (host[:, 1 - t] == host[0, 1 - t]).all()                                      # the placebo says the same to all
        a, b = host[at["holds"], t], host[at["reversed"], t]
        assert (a != b).mean() > .4 and (host[at["no value"], t] == b).all() and not set(pub["first"]) & set(pub["lots"].ravel())
        q = pub["asked"]
        assert z[q[at["no value"]]].all() and .7 < (~z[q[at["holds"]]]).mean() < .8 and (q[at["holds"]] == q[at["other"]]).all()
        assert set(pub) == {"seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked"} and pub["donor_y"].max() < k
        assert not set(q.ravel()) & (set(pub["lots"].ravel()) | set(pub["first"]) | set(range(RV.DONOR)))
        telling.append(t)
    assert set(telling) == {0, 1}


def test_the_host_sells_and_counts():
    pub, host, prv = RV.group(("test", 3), E.HELD_FAM)
    h, x = RV.Host(host), RV.Host(host, crossed=True)
    assert (h.buy(2, 1) == host[2, 1, :4]).all() and (h.buy(2, 1) == host[2, 1, 4:8]).all() and h.bought.sum() == 2 and (x.buy(2, 1) == host[3, 1, :4]).all()
    for _ in range(4):
        h.buy(2, 1)
    with pytest.raises(RV.Refused):
        h.buy(2, 1)


def test_price_and_groups():
    L, n = {"a": np.full((5, 4), .5), "b": np.full((5, 4), .6)}, {"a": np.full((5, 4), 2), "b": np.zeros((5, 4))}
    L["b"][:, 0] += np.arange(5) * .01
    o = RV.compare(L, n, "a", "b")
    assert abs(o["all"][0] - .085) < 1e-6 and o["reversed"] == [.08, .08, .08] and o["all"][1] > 0
