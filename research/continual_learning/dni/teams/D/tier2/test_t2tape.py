"""Tests for the T2-TAPE generator:  PYTHONPATH=src:. python -m pytest -q dni/teams/D/tier2/test_t2tape.py"""
import itertools

import numpy as np

from dni.teams.D.tier2 import t2tape as T2


def test_determinism():
    a, b = T2.make({}, 3), T2.make({}, 3)
    for s, t in zip(a.stream, b.stream):
        assert s["ctx"] == t["ctx"] and np.array_equal(s["x"], t["x"]) and np.array_equal(s["y"], t["y"])
    for c, d in zip(a.caps, b.caps):
        assert np.array_equal(c.test["y"], d.test["y"])


def test_rules_are_balanced_permutive():
    rng = np.random.default_rng(0)
    for kind in "LR":
        T = T2.random_permutive_rule(rng, 6, kind)
        for u, v in itertools.product(range(6), range(6)):
            line = T[:, u, v] if kind == "L" else T[u, v, :]
            assert sorted(line) == list(range(6))
        for pos in range(3):           # output uniform given any single input token
            for a in range(6):
                sl = np.take(T, a, axis=pos)
                assert np.all(np.bincount(sl.ravel(), minlength=6) == 6)


def test_heldout_disjoint_and_programs_private():
    ep = T2.make({}, 1)
    trained = {p for _, p in ep.private["sequence"]}
    for c in ep.heldout():
        assert c.program not in trained and c.adapt is not None and c.learned_at == -1
    for t in ep.stream:
        assert set(t) == {"ctx", "x", "y", "tok"}
    assert all(isinstance(k, int) for k in ep.oracle_program)


def test_measure_preservation():
    ep = T2.make({}, 2)
    rng = np.random.default_rng(1)
    X = rng.integers(0, 6, (20000, 12))
    Y = T2.apply_program(ep.private["tables"], (0, 3, 5), X)
    w = Y[:, 0] * 36 + Y[:, 1] * 6 + Y[:, 2]
    c = np.bincount(w, minlength=216) / len(w)
    assert 0.5 * np.abs(c - 1 / 216).sum() < 0.06     # sampling noise level for n = 20000 is ~0.04
