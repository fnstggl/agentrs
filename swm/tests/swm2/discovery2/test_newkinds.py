"""The kinds of the second confirmation, tested without any learner: new names, usable worlds, exact repetition, and the event that defines a kind really happens."""
import numpy as np
import pytest

from swm2.discovery2 import labs as L, newkinds as K


def hidden(kind, i):
    w, j, _ = L.cached("fresh", kind, i)
    return w, w.simulate(j.y0, j.U, w.T_long, L.rng("test", i), hidden=True)[1]


def test_names_are_new_and_belong_to_no_other_split():
    assert len(K.NEW) == 18 and {v["split"] for v in K.NEW.values()} == {"fresh"} and set(L.families("fresh")) == set(K.NEW)
    assert not set(K.NEW) & {f for s in ("train", "dev", "confirm", "surprise", "surprise_confirm") for f in L.families(s)}
    assert len({v["cls"] for v in K.NEW.values()}) >= 7


@pytest.mark.parametrize("kind", list(K.NEW))
def test_worlds_are_usable_and_repeat(kind):
    good, bad = L.usable("fresh", kind, 4, first=700, limit=20)
    assert len(good) == 4 and len(bad) <= 4
    a, b = (L.Judge(L.World("fresh", kind, good[0])).truth for _ in range(2))
    assert np.array_equal(a, b) and not np.array_equal(a, L.Judge(L.World("fresh", kind, good[1])).truth)


@pytest.mark.parametrize("kind,happens", [("tideclock", lambda w, h: (np.diff(h[:, :, 0], axis=1) < -0.3).any(1)), ("blackout", lambda w, h: (h[:, -1] > 0.5).any(1)), ("backlash", lambda w, h: np.abs(np.diff(h[:, :, 0], axis=1)).max(1) > 1e-3),
                                          ("thixotropy", lambda w, h: np.ptp(h[:, :, 0], axis=1) > 0.2), ("acclimate", lambda w, h: np.ptp(h[:, :, 0], axis=1) > 0.2)])
def test_the_defining_event_happens(kind, happens):
    share = np.mean([happens(*hidden(kind, i)).mean() for i in range(700, 712)])
    print(kind, share)
    assert share > 0.25
