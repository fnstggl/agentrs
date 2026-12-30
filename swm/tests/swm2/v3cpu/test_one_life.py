import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import one_life as O                                                                         # noqa: E402
from swm2.v3cpu import chains as CH                                                          # noqa: E402


def small(monkeypatch):
    torch.set_num_threads(1)
    names = ["I.12.1", "I.25.13", "I.14.4", "I.26.2"]
    monkeypatch.setattr(O, "sources", lambda: {n: O.FM.F[n] for n in names})
    for q, v in (("PAIRS", 1), ("LONG", 4), ("AT", (16, 32)), ("SCHOOLS", (2,)), ("PAID", 48), ("ASK", 128)):
        monkeypatch.setattr(O, q, v)
    plain = O.CO.Corrected.forecasts
    monkeypatch.setattr(O.CO.Corrected, "forecasts", lambda self, **kw: plain(self, warm=3, steps=3))
    monkeypatch.setattr(O.BK, "ordinary", lambda U, y, k, n, A: np.full((6, len(A), k), 1 / k))
    monkeypatch.setattr(O.DI, "learned", lambda P, rounds, seed: (CH.person(), {n: ([], float(v[1].sum())) for n, v in P.items()}))
    return names


def test_a_life_uses_only_what_was_paid_before(tmp_path, monkeypatch):
    names, d = small(monkeypatch), str(tmp_path)
    seen, learned = [], O.DI.learned
    monkeypatch.setattr(O.DI, "learned", lambda P, rounds, seed: (seen.append({n: v[0].shape for n, v in P.items()}), learned(P, rounds, seed))[1])
    O.common("t", d, 0, 1)
    for way in (0, 1):
        for kind in ("own", "alien"):
            O.live("t", d, 0, way, kind)
    order = O.streams("t")[0]
    assert sorted(order) == sorted(names) and [list(s) for s in seen] == [order[:2]] * 2 + [order[::-1][:2]] * 2 and all(v[0] == 48 for s in seen for v in s.values())      # the school of a life: the problems before it, paid rows only
    a, b = (torch.load(O.GR.file(d, "life", "own", 0, w), weights_only=False) for w in (0, 1))
    assert (order[0], 16) not in a and (order[3], 16) in a and (order[3], 16) not in b and a[order[3], 32].shape == (48 - 32 + 128, O.problem("t", order[3])[2])
    assert np.array_equal(a[order[2], "position"], 2) and b[order[2], "position"] == 1
    U, y, k, asked = O.problem("t", order[2])                                                # labels after the first m change nothing in the forecast at m
    z = y.copy()
    z[16:] = (z[16:] + 1) % k
    assert np.array_equal(O.corrected(CH.person(), U, y, k, 16, 2), O.corrected(CH.person(), U, z, k, 16, 2)) and np.array_equal(O.corrected(CH.person(), U, y, k, 16, 2), a[order[2], 16])
    monkeypatch.setattr(O.RV, "interval", lambda v: (float(np.mean(v)), float(np.min(v)), float(np.max(v))))
    J = O.read(d, "t")
    assert J["laws"] == 4 and J["own over plain columns by position in the life"]["0 to 2"] == {16: 0., 32: 0.}      # before the first school the learner is the one with plain columns


def test_trust_learns_from_paid_rows_after_the_forecast_only(monkeypatch):
    monkeypatch.setattr(O, "PAID", 40)
    y = np.zeros(40, int)
    good, bad = np.tile([.9, .1], (24 + 10, 1)), np.tile([.1, .9], (24 + 10, 1))
    T = O.BK.Trust()
    first = O.trusted(np.stack([good, bad]), y, T, 16)
    assert first.shape == (10, 2) and np.allclose(first, .5)                                 # no trust before anything was scored
    then = O.trusted(np.stack([good, bad]), y, T, 16)
    assert then[0, 0] > .7 and len(T.past[16]) == 2 and T.past[16][0].shape == (2, 24)
