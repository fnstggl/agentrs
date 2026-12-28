"""C3 (scarce.py): twins agree on 128 rows and differ afterwards, kinds do what they say, the judge tells use of outcomes from none"""
import numpy as np
import pytest

from swm2.v3cpu import scarce as SC
from swm2.v3cpu.challenge import Refused, digest


def toy(r, i):
    p = i % 3
    return "abc"[p], {}, lambda r: (lambda w: lambda x: (x[:, 2 * p] @ w) + 1e-6 * x[:, 0, 0])(r.normal(size=4))


@pytest.fixture(scope="module")
def made():
    return SC.make(toy, b"x", (16, 4, 4))


def answers(pub, private, good, harm=0.0):
    P = len(pub["k"])
    base = np.zeros((P, 2, SC.Q, SC.C))
    for i, k in enumerate(pub["k"]):
        base[i, :, :, :k] = 1 / k
    hot = np.eye(SC.C)[private["yq"]]
    lg = lambda p: np.where(p > 0, np.log(np.maximum(p, 1e-12)), -30.0)
    a = {"digest": digest(pub)}
    for c in SC.NEED:
        a[f"{c}/logp"], a[f"{c}/work"] = lg(base), np.full((P, 2), 100)
    d = private["kind"] == "differ"
    own = base.copy()
    own[d] = (1 - good) * base[d] + good * hot[d]
    n = private["kind"] == "noise"
    own[n] = own[n] * (1 - harm) + harm * np.eye(SC.C)[np.zeros((n.sum(), 2, SC.Q), int)]
    a["own/logp"] = lg(own)
    return a


def test_twins(made):
    pub, priv = made
    X, Xq = SC.rows(pub)
    assert X.shape[1:] == (2, SC.N, 8, 4) and Xq.shape[1:] == (SC.Q, 8, 4)
    F = SC.FIRST
    assert np.array_equal(X[:, 0, :F], X[:, 1, :F]) and np.array_equal(pub["y"][:, 0, :F], pub["y"][:, 1, :F])
    apart = (pub["y"][:, 0, F:] != pub["y"][:, 1, F:]).mean(1)
    k = priv["kind"]
    assert (apart[k == "differ"] > .3).all()
    assert all(np.array_equal(X[i, 0], X[i, 1]) == (k[i] != "same") for i in range(len(k)))
    assert set(pub) == {"seed", "k", "at", "y"} and digest(pub) == digest(SC.make(toy, b"x", (16, 4, 4))[0])
    assert all(len(np.unique(a)) == SC.N and a.min() >= SC.Q for p in pub["at"] for a in p)     # no query among the rows, no row twice


def test_judge(made):
    pub, priv = made
    assert SC.judge(pub, priv, answers(pub, priv, .2))["verdict"] == "SUPPORTED"
    assert SC.judge(pub, priv, answers(pub, priv, 0))["verdict"] == "UNSUPPORTED"
    assert SC.judge(pub, priv, answers(pub, priv, .2, .3))["verdict"] == "INCONCLUSIVE"         # it harms where there is nothing to find
    a = answers(pub, priv, .2)
    a["twin/logp"] = a["own/logp"]                                                              # the twin's outcomes do as well: nothing was used
    assert SC.judge(pub, priv, a)["verdict"] == "UNSUPPORTED"
    a = answers(pub, priv, .2)
    a["own/work"] = a["own/work"] * 2
    with pytest.raises(Refused):
        SC.judge(pub, priv, a)
    a = answers(pub, priv, .2)
    del a["practice/logp"]
    with pytest.raises(Refused):
        SC.judge(pub, priv, a)
