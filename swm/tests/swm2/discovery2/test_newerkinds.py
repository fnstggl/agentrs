"""The twelve kinds written after the freeze of E18, tested without any learner."""
import numpy as np
import pytest

from swm2.discovery2 import labs as L, newerkinds as K, newkinds


def hidden(kind, i):
    w, j, _ = L.cached("later", kind, i)
    return w, w.simulate(j.y0, j.U, w.T_long, L.rng("test", i), hidden=True)[1], j


def test_names_are_new():
    assert len(K.NEW) == 12 and {v["split"] for v in K.NEW.values()} == {"later"} and set(L.families("later")) == set(K.NEW)
    assert not set(K.NEW) & {f for s in ("train", "dev", "confirm", "surprise", "surprise_confirm", "fresh") for f in L.families(s)}


@pytest.mark.parametrize("kind", list(K.NEW))
def test_worlds_are_usable_and_repeat(kind):
    good, bad = L.usable("later", kind, 4, first=700, limit=20)
    assert len(good) == 4 and len(bad) <= 4
    a, b = (L.Judge(L.World("later", kind, good[0])).truth for _ in range(2))
    assert np.array_equal(a, b) and not np.array_equal(a, L.Judge(L.World("later", kind, good[1])).truth) and np.isfinite(a).all()


@pytest.mark.parametrize("kind,happens", [("siphon", lambda w, h: (np.ptp(h[:, :, 0], axis=1) > 0.5)), ("windup", lambda w, h: np.ptp(h[:, :, 0], axis=1) > 0.3), ("twowells", lambda w, h: np.ptp(h[:, :, 0], axis=1) > 0.1), ("rivalry", lambda w, h: np.ptp(h[:, :, 0], axis=1) > 0.2)])
def test_the_hidden_part_moves(kind, happens):
    share = np.mean([happens(*hidden(kind, i)[:2]).mean() for i in range(700, 712)])
    print(kind, share)
    assert share > 0.25


@pytest.mark.parametrize("kind", ["auction", "icealbedo", "ratchet"])
def test_the_law_changes_with_the_place(kind):
    """The nonlinear part is met: the best linear law of one step leaves at least 5 % unexplained somewhere."""
    left = []
    for i in range(700, 706):
        w, j, _ = L.cached("later", kind, i)
        Y = j.truth
        X = np.concatenate([Y[:, :-1].reshape(-1, w.N), np.repeat(j.U[:, : Y.shape[1] - 1], 1, 1).reshape(-1, w.M), np.ones((Y[:, :-1].size // w.N, 1))], 1)
        d = np.diff(Y, axis=1).reshape(-1, w.N)
        e = d - X @ np.linalg.lstsq(X, d, rcond=None)[0]
        left.append((e.var(0) / d.var(0)).max())
    print(kind, np.round(left, 3))
    assert np.median(left) > 0.05
