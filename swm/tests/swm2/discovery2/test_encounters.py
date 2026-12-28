"""Judging code of E18 on invented tables, and its registration."""
import numpy as np
import pytest

from swm2.discovery2 import encounters as Z
from swm2.discovery2 import newkinds

KINDS = [*newkinds.NEW, *(f"later{i:02d}" for i in range(12))]


def tables(own=1.0, sorted_=0.8, exchanged=0.1, rival=0.3, harm=0.0, seed=0):
    r = np.random.default_rng(seed)
    base = lambda k, n: np.repeat(r.normal(0, 0.2, k), n)[:, None] - np.linspace(0.3, 2.6, 7)
    f, g = np.repeat([f"p{i}" for i in range(40)], 3), np.repeat(KINDS, 5)
    A, B = base(40, 3), base(30, 5)
    noise = lambda X: X + r.normal(0, 0.05, X.shape)
    known = {"60|general": A, "60|usual law of the kind": A + 1, **{f"{l}|trust{s}": noise(A - (own if l else 0)) for l in (0, 60) for s in range(3)}, **{f"60|exchanged{s}": noise(A + 0.3) for s in range(3)}}
    new = {"0|general": B, **{f"{l}|trust{s}": noise(B + harm - own * np.log1p(l) / np.log(17)) for l in Z.MET for s in range(3)}}
    key = [(k, i % 5) for i, k in enumerate(g)]
    heap = lambda x: ({f"0|trust{s}": noise(B - x) for s in range(3)}, g, key)
    at = [i for i, k in enumerate(g) if k in KINDS[8:20]]
    return (known, f, None), (new, g, key), {"sorted": heap(sorted_), "exchanged": heap(exchanged)}, ({"tuned": noise(B - rival)[at], "practised": B[at]}, g[at], [key[i] for i in at])


def test_a_learner_that_keeps_kinds_is_recognised():
    v = Z.judge(*tables())["verdicts"]
    assert v["K1"] == v["K2"] == v["K3"] == v["K4"] == v["K5"] == v["K6"] == v["K7"] == "SUPPORTED"


def test_broken_learners_are_caught():
    v = Z.judge(*tables(own=0.0, sorted_=0.0, exchanged=0.0, rival=0.5, harm=0.4))["verdicts"]
    assert v["K1"] != "SUPPORTED" and v["K2"] == "UNSUPPORTED" and v["K3"] != "SUPPORTED" and v["K4"] != "SUPPORTED" and v["K5"] != "SUPPORTED" and v["K6"] != "SUPPORTED" and v["K7"] == "UNSUPPORTED" and v["K8"] == "UNSUPPORTED"


def test_other_worlds_are_refused():
    a, b, h, r = tables()
    h["sorted"] = (h["sorted"][0], h["sorted"][1], h["sorted"][2][::-1])
    with pytest.raises(AssertionError):
        Z.judge(a, b, h, r)


def test_every_rule_has_a_verdict():
    assert set(Z.judge(*tables())["verdicts"]) == set(Z.RULES)


def test_repeated_jobs_are_the_frozen_ones_with_a_guard_against_rounding(monkeypatch):
    import torch

    from swm2.discovery2 import encounters, mend
    bad = torch.ones(3, 3, dtype=torch.double) - 1e-9 * torch.eye(3, dtype=torch.double)
    good = torch.eye(3, dtype=torch.double) * 2
    seen = {}
    monkeypatch.setattr(encounters, "tune", lambda **kw: seen.update(kw, bad=torch.linalg.cholesky(bad), good=torch.linalg.cholesky(good)))
    mend.tune(lr=1)
    assert seen["lr"] == 1 and torch.isfinite(seen["bad"]).all() and torch.equal(seen["good"], torch.linalg.cholesky(good))
    got = {}
    add = mend.through(lambda name, fn, modules, *a, **k: got.__setitem__(name, (fn, modules)))
    add("E18.c.tune.sorter", "encounters.tune", ("a",)), add("E18.c.tune.flock", "encounters.tune", ("a",))
    assert got == {"E18.c.tune.sorter": ("mend.tune", ("a", "fields", "mend")), "E18.c.tune.flock": ("encounters.tune", ("a",))}
