"""The oracle bounds what evidence allows. Its replay of stored worlds must be exact, otherwise every distance to it is meaningless."""
import numpy as np

from swm2.discovery import episodes as EP
from swm2.discovery import oracle as O
from swm2.discovery import worlds as W


def _case(family, i=0):
    rec, _ = EP.episode(("otest", family, i, "o", 0), 4, 2, "random", 0, {"clean": True})
    g = {k: (v[None] if isinstance(v, np.ndarray) else np.array([v])) for k, v in rec.items() if k not in ("key", "family", "kind")}
    w = W.World("otest", family, i, "o", 0, clean=True)
    q = O.arrays({k: (v[:, 0] if k.startswith("q_") else v) for k, v in g.items()}, 0, "q_")
    return w, g, q


def test_true_constants_replay_stored_futures_exactly():
    for f in ("power", "trail", "nlperm", "valve", "cut"):
        w, _, q = _case(f)
        assert O.missed(w, w.sim.p, q, 0) < 1e-3, f


def test_wrong_constants_are_noticed_and_the_fit_stays_close():
    w, g, q = _case("power")
    bad = dict(w.sim.p, g=2.5 * w.sim.p["g"])
    assert O.missed(w, bad, q, 0) > 0.05
    p, n = O.fit(w, O.arrays(g, 0), 0, steps=2)
    assert n >= 5 and O.missed(w, p, q, 0) < 0.05
