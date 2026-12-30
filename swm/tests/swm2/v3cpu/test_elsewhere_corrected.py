"""Part C on formulas of volume I and hand-made languages: no fresh law is touched here"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import elsewhere as EL                                                                       # noqa: E402
import elsewhere_corrected as EC                                                             # noqa: E402
from swm2.v3cpu import chains as CH, correction as CO                                        # noqa: E402


def test_asked_and_judged(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(EL.LA, "fresh", lambda: ["I.12.1", "I.25.13"])
    monkeypatch.setattr(EL.LA, "L", {n: EL.FM.F[n] for n in ("I.12.1", "I.25.13")})
    monkeypatch.setattr(EC, "ARMS", tuple((a, b, (16, 128)) for a, b in (("own", "sum"), ("own", "either"), ("line", "sum"), ("alien", "sum"))))
    monkeypatch.setattr(EC, "AT", (16, 128))
    plain = CO.Corrected.forecasts
    monkeypatch.setattr(CO.Corrected, "forecasts", lambda self, **kw: plain(self, warm=3, steps=4))
    langs, d, g = (str(tmp_path / q) for q in "ldg")
    [os.makedirs(q) for q in (langs, d, g)]
    for k in ("own", "alien"):
        for i in range(4):
            torch.save((CH.person() if k == "own" else CH.line(), {}), EL.GR.file(langs, "language", k, 28, i))
    pub, prv = EL.draw("t")
    EC.ask(pub, langs, d, 0, 1)
    R = torch.load(EL.GR.file(d, "corrected", 0), weights_only=False)
    late = {q: v.copy() for q, v in pub.items()}                                             # labels nobody has paid for (at 16), the problems asked later
    late["new_y"][0, 16:] = 0
    late["new_X"][1:] = 7.
    EC.ask({q: v[:1] for q, v in late.items()}, langs, str(tmp_path), 0, 1)
    again = torch.load(EL.GR.file(str(tmp_path), "corrected", 0), weights_only=False)
    assert all(np.array_equal(R[q], again[q]) for q in R if q[1] == 16) and not np.array_equal(R["own sum", 128], again["own sum", 128])
    assert np.allclose(R["own sum", 128].sum(1), 1, atol=1e-4) and R["share own either", 128][1] < 1e-9
    r, N = np.random.default_rng(0), 4
    P = np.full((N, 5, 256, 5), .2, dtype=np.float32)                                        # the frozen learner says nothing
    for i in range(N):
        torch.save({(q, n): P[0, 0] for q in ("own 28", "line 0", "alien 28") for n in (16, 128)}, EL.GR.file(g, "grow", i))
    monkeypatch.setattr(EL.FP.BK, "AT", (0, 16, 128, 32, 64))
    np.savez(tmp_path / "f.npz", **{"arm:conventional": P, "arm:own": P})
    monkeypatch.setattr(EC, "contrasts", lambda M: {"C3": (M["conventional"] - M["own sum"])[:, 1], "noise": np.array([1., -1.])})
    J = EC.judge(pub, prv, d, str(tmp_path / "f.npz"), g)
    assert J["laws"] == 2 and abs(J["loss"]["conventional"][0] - np.log(5)) < 1e-3 and J["registered"]["noise"]["holds"] is False
    y = prv["asked_y"].astype(int)
    hand = np.mean([-np.log(np.maximum(torch.load(EL.GR.file(d, "corrected", i), weights_only=False)["own sum", 128][np.arange(256), y[i]], 1e-4)).mean() for i in range(4)])
    assert abs(J["loss"]["own sum"][1] - hand) < 1e-4 and abs(J["registered"]["C3"]["interval"][0] - (np.log(5) - hand)) < 1e-3


def test_the_registered_contrasts_have_the_right_sign():
    M = {q: np.full((3, 4), v) for q, v in (("own sum", .4), ("own either", .5), ("conventional", .7), ("line sum", .6), ("alien sum", .55), ("line theory", .65))}
    M["own either"], M["line theory"] = M["own either"] - np.array([.1, .05, 0, 0]), M["line theory"] - np.array([0, .1, 0, 0])
    c = {q: v[0] for q, v in EC.contrasts(M).items()}
    assert np.allclose(list(c.values()), [.1, .1, .1, .3, .2, .15, .1])
