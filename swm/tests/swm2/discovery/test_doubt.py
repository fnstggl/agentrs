"""Full trust is the plain learner, no trust is the error of "nothing acts", and trust falls where the outcomes contradict the learner."""
import numpy as np
import torch

from swm2.discovery import doubt as DB
from swm2.discovery import episodes as EP
from swm2.discovery import neural as N


def worlds(n=3, fam="power"):
    r = [EP.episode(("unit", fam, i, "doubt", 0), K=6, Q=2)[0] for i in range(n)]
    return EP.groups([x for x in r if x is not None])


def test_levels():
    G, m = worlds(), N.Learner("whole", B=10, mem=4, width=16, seed=0)
    f, c = N.curves(m, G)
    assert np.allclose(N.curves(DB.doubting(m, (1.0,)), G)[1], c, atol=1e-5)
    assert np.allclose(N.curves(DB.doubting(m, (0.0,)), G)[1], 1.0, atol=1e-4)
    assert np.allclose(N.curves(m, G)[1], c, atol=1e-6)                         # the learner itself is unchanged afterwards


def test_a_learner_whose_expectations_are_wrong_loses_trust():
    G, m = worlds(), N.Learner("whole", B=10, mem=4, width=16, seed=0)
    wrong = {k: dict(g, y=-3 * g["y"], x=-3 * g["x"]) for k, g in G.items()}
    L, g = DB.doubting(m), next(iter(wrong.values()))
    b = N.batch(g, np.arange(len(g["n"])))
    e = L.evidence(b["runs"], b["dt"], [6])[0]
    assert torch.allclose(e[:, -1], torch.log(torch.tensor(1.0 + 1e-3, dtype=e.dtype)).expand(len(e)), atol=1e-3)      # knowing nothing leaves everything unexplained, exactly
    assert (e.min(-1)[0] <= e[:, 0] + 1e-9).all()
