"""E19: price and error of a new sequence rule, on invented tables, and one small real run."""
import numpy as np
import pytest

from swm2.discovery2 import bridge as B


def table(gain, ratio, practice, seed=0):
    r = np.random.default_rng(seed)
    f = np.repeat([f"k{i}" for i in range(30)], 2)
    base = -np.linspace(0.5, 3, 5)[None] + r.normal(0, 0.3, 60)[:, None]
    one = lambda e, s: {"error": base + e + r.normal(0, 0.05, base.shape), "seconds": np.full(base.shape, s)}
    return {"network": one(gain, ratio), "practised": one(0, 1.0), "no practice": one(practice, 1.0), "random worlds": one(practice / 2, 1.0)}, f


def test_cheap_and_as_good():
    r = B.judge(*table(0.3, 40.0, 0.4), 1000.0)
    assert set(r["verdicts"].values()) == {"SUPPORTED"} and abs(r["rules until practice is paid"] - 1000 / 39) < 0.2


def test_cheap_but_worse_or_equal_but_expensive():
    assert B.judge(*table(-0.5, 40.0, 0.4), 1.0)["verdicts"]["B1"] == "UNSUPPORTED"
    r = B.judge(*table(0.3, 2.0, 0.0), 1.0)["verdicts"]
    assert r["B1"] == "UNSUPPORTED" and r["B2"] != "SUPPORTED"


def test_price_of_the_network_is_that_of_both(monkeypatch):
    from swm2.discovery2 import rec as R
    q = {"transformer": {"all": -1.0, "seconds": 3.0, "held out": 0.2}, "gru": {"all": -2.0, "seconds": 5.0, "held out": 0.1}, "practised": {"all": -2.0, "seconds": 0.1}}
    monkeypatch.setattr(R, "result", lambda j: {"rows": [{"family": "a", "world": 1, "by demonstrations": {str(k): q for k in B.SIZES}}]})
    X, f = B.table(["x"])
    assert (X["network"]["error"] == -2).all() and (X["network"]["seconds"] == 8).all()


def test_a_real_run_is_complete():
    import os

    from swm2.discovery2.rec import art
    if not all(os.path.exists(art(f"P_{n}.pkl")) for n in B.LEARNERS.values()):
        pytest.skip("needs the learners")
    r = B.study("acclimate", "fresh", first=700, n=1, sizes=(2, 4))["rows"]
    assert len(r) == 1 and set(r[0]["by demonstrations"]["2"]) == {"transformer", "gru", *B.LEARNERS} and all(v["seconds"] > 0 for v in r[0]["by demonstrations"]["4"].values())
    print(r[0]["by demonstrations"])
