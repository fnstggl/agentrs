"""The transfer protocol (R000038/F85): what the researcher gets says nothing about which offer is related, the judge tells reuse from no reuse, and refuses what it cannot check"""
import numpy as np
import pytest

from swm2.v3cpu import transfer as TR
from swm2.v3cpu.challenge import Refused, digest


def toy(r, i):
    """Two toy structures, coefficients = one direction"""
    p = i % 2
    f = [lambda x, w: (x[:, 0] @ w) * (x[:, 1] @ w), lambda x, w: (x[:, 6] @ w)][p]

    def draw(r):
        w = r.normal(size=4)
        return lambda x: f(np.asarray(x, float), w)
    return ("a", "b")[p], {"p": p}, draw


HOW = dict(sources=36, orphans=4, noise=8)


def answers(pub, private, good):
    """A stand-in whose forecasts with the same mechanism are better by ``good``; everything else is the base rate"""
    R, S = len(pub["k"]), len(pub["source_k"])

    def base(k, shape):
        p = np.zeros((len(k),) + shape + (TR.Q, TR.C))
        for i, n in enumerate(k):
            p[i, ..., :n] = 1 / n
        return p
    with np.errstate(divide="ignore"):
        lg = lambda p: np.where(p > 0, np.log(np.maximum(p, 1e-12)), -30.0)
    a = {"digest": digest(pub), **{f: lg(base(pub["k"], ())) for f in TR.FIXED}}
    P = base(pub["k"], (2,))
    better = P.copy()
    for i, t in enumerate(private["true"]):
        if t >= 0 and good:
            hot = np.eye(TR.C)[private["yq"][i]]
            better[i, t] = (1 - good) * P[i, t] + good * hot
    a.update({"evolution/offer8": lg(P), "evolution/offer32": lg(better), "evolution/replay32": lg(P), "evolution/refit": lg(base(pub["source_k"], ())), "evolution/work": np.full((R, 2), 7), "evolution/search": np.full(S, 9)})
    return a


def test_public_part_has_no_kind_no_query_answers_and_is_reproducible():
    pub, priv = TR.make(toy, b"x", **HOW)
    assert set(pub) == {"source_seed", "source_k", "source_y", "seed", "k", "y", "offers"}
    assert digest(pub) == digest(TR.make(toy, b"x", **HOW)[0]) != digest(TR.make(toy, b"y", **HOW)[0])
    assert (np.diff(pub["offers"], axis=1) != 0).all() and (pub["source_k"][pub["offers"]] == pub["k"][:, None]).all()
    t = priv["true"][priv["kind"] == "shared"]
    assert 0 < t.mean() < 1 and (priv["true"][priv["kind"] != "shared"] == -1).all()
    for i in np.flatnonzero(priv["kind"] == "shared"):
        f = priv["source_family"][pub["offers"][i]]
        assert f[priv["true"][i]] == priv["family"][i] != f[1 - priv["true"][i]]
    for i in np.flatnonzero(priv["kind"] == "orphan"):
        assert (priv["source_family"][pub["offers"][i]] != priv["family"][i]).all()


def test_a_longer_call_starts_with_the_rows_of_a_shorter_one():
    for s in range(12):
        assert np.array_equal(TR.inputs(s, 32), TR.inputs(s, 32, 500)[:32 + TR.Q])


def test_answers_follow_the_law_and_noise_starts_after_the_fork():
    r = np.random.default_rng(0)
    law = lambda x: np.asarray(x, float)[:, 0, 0]
    seed, y, yq = TR.problem(r, law, 2, 2048)
    z = law(TR.inputs(seed, 2048))[:2048]
    assert abs(np.corrcoef(z > np.median(z), y)[0, 1]) > .85
    seed, y, yq = TR.problem(r, law, 2, 2048, noisy=True)
    z = law(TR.inputs(seed, 2048))
    assert abs(np.corrcoef(z[8:2048], y[8:])[0, 1]) < .1


def test_the_judge_tells_reuse_from_none_and_refuses_what_it_cannot_check():
    pub, priv = TR.make(toy, b"x", **HOW)
    yes, no = (TR.judge(pub, priv, answers(pub, priv, g))["arms"]["evolution"] for g in (.3, 0))
    assert yes["reuse"] == "SUPPORTED" and no["reuse"] == "UNSUPPORTED" and yes["new rows over replay"][1] > 0 and yes["edge at 32 less edge at 8"][1] > 0
    a = answers(pub, priv, .3)
    a["evolution/offer32"] = a["evolution/offer32"][:, ::-1]                                  # the offers exchanged: the harm shows
    assert TR.judge(pub, priv, a)["arms"]["evolution"]["same mechanism over another one, 32 rows"][2] < 0
    for change in ({"digest": "0"}, {"evolution/work": np.full((len(pub["k"]), 2), .5)}, {"evolution/offer8": np.zeros_like(a["evolution/offer8"])}):
        with pytest.raises(Refused):
            TR.judge(pub, priv, {**answers(pub, priv, .3), **change})
    b = answers(pub, priv, .3)
    del b["evolution/search"]
    with pytest.raises(Refused):
        TR.judge(pub, priv, b)
