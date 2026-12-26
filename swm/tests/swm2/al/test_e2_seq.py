import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "swm3" / "efficiency"))
import e2_active as E  # noqa: E402
from swm2.al.query import replay  # noqa: E402


def test_sequences_round_trip_including_an_empty_pool():
    rng = np.random.default_rng(0)
    for n, m in [(4, 0), (5, 1), (9, 7), (16, 33)]:
        X = rng.integers(0, 2, (m, n)).astype(np.uint8)
        back = E.unpack_seq(E.pack_seq(list(X), n), n)
        assert back.shape == (m, n) and (back == X).all()


def test_empty_sequence_scores_the_fallback_at_every_budget():
    ev = np.array([[a >> t & 1 for t in range(4)] for a in range(16)], np.uint8)
    o = SimpleNamespace(n=4, eval_X=ev, eval_y=ev[:, 0].copy())
    X = E.unpack_seq(E.pack_seq([], 4), 4)
    r = replay(o, X, np.zeros(0, int), ["tree", "fringe"], [1, 2, 3])
    for curve in r.values():
        assert len(curve) == 9 and all(c["berr"] == 0.5 for c in curve)
