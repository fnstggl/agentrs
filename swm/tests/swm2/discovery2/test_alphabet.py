"""The alphabets written after the freeze: finite, bounded, sensitive to every input, new, and no test arrangement among the practised ones."""
import numpy as np
import pytest

from swm2.discovery2 import alphabet as B
from swm2.discovery2 import arrangements as A
from swm2.discovery2 import labs as L
from swm2.discovery2 import mixes as M


@pytest.mark.parametrize("name", B.NAMES)
def test_laws(name):
    r, g = np.random.default_rng(0), np.linspace(-1.2, 1.2, 9)
    s, a, b = (v.ravel() for v in np.meshgrid(g, g, g))
    parts = getattr(B, name)
    assert len(parts) == 10 and not set(parts) & set(M.PARTS)
    for k, (n, numbers, law) in parts.items():
        for _ in range(5):
            p = numbers(r)
            d = law(s, a, b, p)
            assert np.isfinite(d).all() and np.abs(d).max() < 25, k
            assert np.ptp(law(np.full(9, .5), g, np.full(9, .2), p)) > .1, k
            assert (np.ptp(law(np.full(9, .5), np.full(9, .7), g, p)) > .05) == (n == 2), k
            assert law(np.array([3.]), np.array([.3]), np.array([.3]), p)[0] < 0 < law(np.array([-3.]), np.array([.3]), np.array([.3]), p)[0], k      # comes back from far away


@pytest.mark.parametrize("name", B.NAMES)
def test_kinds(name):
    parts = getattr(B, name)
    known, test, big = A.kinds(name)
    same = lambda f, n, t: tuple((k, tuple(i)) for k, i in M.plan(int(f[-3:]), parts, n, M.M, t))
    assert not {same(f, 3, (name,)) for f in known} & {same(f, 3, (name,)) for f in test}
    assert {k for f in known for k, _ in same(f, 3, (name,))} == set(parts)                     # every law was practised in some arrangement
    for f, split, n in [(test[0], name, 3), (big[0], name + "big", 5)]:
        w = L.World(split, f, 1)
        assert (w.N, w.M) == (n, 2)


def test_most_worlds_can_be_used():
    good = 0
    for a in B.NAMES:
        k, t, b = A.kinds(a)
        for f, s in [(q, a) for q in [*k[::8], *t[::3]]] + [(q, a + "big") for q in b[::2]]:
            good += len(L.usable(s, f, 1, first=700, limit=6)[0])
    assert good >= 0.9 * 3 * (5 + 4 + 3)
