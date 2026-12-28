"""E20: memories of growing size never contain the kind of the test, and the rule tells a trend from none."""
import os

import numpy as np
import pytest

from swm2.discovery2 import crowd as A
from swm2.discovery2.rec import art


def table(gain, seed=0):
    r, f = np.random.default_rng(seed), np.repeat([f"k{i}" for i in range(30)], 5)
    base = -np.linspace(0.6, 3.2, 7)[None] + r.normal(0, 0.3, (150, 1))
    return {f"{s}|trust{t}": base - gain * np.log1p(s) / np.log(70) + r.normal(0, 0.05, base.shape) for s in A.SIZES for t in range(3)}, f


def test_rule():
    assert A.judge(*table(0.6))["verdicts"] == {"A1": "SUPPORTED", "A2": "SUPPORTED"}
    assert A.judge(*table(0.0))["verdicts"]["A2"] == "UNSUPPORTED"


def test_memory_grows_and_leaves_the_kind_out(monkeypatch):
    from swm2.discovery2 import encounters as E, recall as C
    files = [*E.SCHOOL, *(f"L_E18.c.school.{q}.pkl" for q in range(10))]
    if not all(os.path.exists(art(f)) for f in [*files, *E.TRUSTS.values()]):
        pytest.skip("needs the memories")
    seen, real = {}, C.beliefs
    monkeypatch.setattr(C, "beliefs", lambda w, spaces, k, *a: seen.setdefault(len({n.split("/")[0] for n in spaces}), set(spaces)) and None or real(w, spaces, k, *a))
    r = A.study("acclimate", "fresh", 700, n=1, memory=files, trusts=E.TRUSTS, ks=(1, 2))
    assert sorted(seen) == [10, 20, 40, 69] or sorted(seen) == [0, 10, 20, 40, 69]
    big = [seen[k] for k in sorted(seen)]
    assert all(a <= b for a, b in zip(big, big[1:])) and not any(n.startswith("acclimate/") for n in big[-1]) and r["others"] == 69
    assert r["rows"][0]["x"]["0|trust0"] == r["rows"][0]["x"]["general"]


def test_controls_are_not_judged_as_the_learner():
    X, f = table(0.6)
    spoiled = {**X, **{k.replace("trust", "exchanged"): v + 3 for k, v in X.items()}, "general": X["0|trust0"]}
    assert A.judge(spoiled, f) == A.judge(X, f)
