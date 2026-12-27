"""The stock of mechanisms is large, its halves share nothing, and the scout practises on one half only."""
import numpy as np

from swm2.investigation import memory as Y
from swm2.investigation import pool as P
from swm2.investigation import scout as K


def test_halves_are_large_and_unrelated():
    a, b = P.stock()
    assert min(len(a), len(b)) > 250
    r = np.random.default_rng(0)
    for i in r.permutation(len(b))[:40]:
        assert not any(Y.alike(b[i], t, 0.85) for t in a)                                     # one probe set, as in the stock itself
        assert P.U.size(b[i])[1] >= 2 and len(set(P._leaves(b[i]))) == P.U.size(b[i])[0] >= 2


def test_old_generator_is_small():
    """Why this module exists (ledger V19)."""
    seen = []
    for w in range(12):
        seen += [t for t in Y.mechanisms(w) if not any(Y.alike(t, q, 0.95) for q in seen)]
    assert len(seen) < 20


def test_lessons_use_the_practice_half_and_label_delayed_value(monkeypatch):
    halves = []
    true = P.pick
    monkeypatch.setattr(K.P, "pick", lambda part, key, k: halves.append(part) or true(part, key, k))
    (I, X, e), v = K.lesson(("t", 1), 48, extra=1)
    assert set(halves) == {0} and len(I) == len(v) and float(v.max()) >= 0.3 and I.shape[1] == 48
