"""Part D on formulas of volume I and hand-made memories: no fresh law is touched here"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import elsewhere as EL                                                                       # noqa: E402
import elsewhere_joined as EJ                                                                # noqa: E402
from swm2.v3cpu import chains as CH, correction as CO, joins as JO                           # noqa: E402


def test_asked_and_judged(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(EL.LA, "fresh", lambda: ["I.12.1", "I.13.12"])
    monkeypatch.setattr(EL.LA, "L", {n: EL.FM.F[n] for n in ("I.12.1", "I.13.12")})
    monkeypatch.setattr(EJ, "AT", (32, 64))
    plain = CO.Corrected.forecasts
    monkeypatch.setattr(CO.Corrected, "forecasts", lambda self, **kw: plain(self, warm=4, steps=4))
    langs, lives, d = (str(tmp_path / q) for q in ("g", "l", "d"))
    [os.makedirs(q) for q in (langs, lives, d)]
    sign = JO.Join(torch.exp(.45 * JO.AT)[None], JO.AT[None], use=3.)
    other = JO.Join(torch.sin(JO.AT)[None], torch.cos(JO.AT)[None])
    for i in range(4):
        torch.save((CH.person(), {}), EL.GR.file(langs, "language", "own", 28, i))
        torch.save({"joins": [other, sign]}, EL.GR.file(lives, "life", "own", i))
        torch.save({"joins": []}, EL.GR.file(lives, "life", "alien", i))
    assert [len(EJ.memories(lives, 0)[q]) for q in ("kept", "alien", "cut", "signed")] == [2, 0, 1, 1] and torch.equal(EJ.memories(lives, 0)["cut"][0].a, other.a)
    pub, prv = EL.draw("t")
    EJ.ask(pub, langs, lives, d, 0, 1)
    R = [torch.load(EL.GR.file(d, "joined", i), weights_only=False) for i in range(4)]
    assert all(np.array_equal(r["alien", n], r["free", n]) for r in R for n in (32, 64))      # an empty memory adds nothing
    late = {q: v.copy() for q, v in pub.items()}                                             # labels nobody has paid for, the problems asked later
    late["new_y"][0, 32:] = 0
    late["new_X"][1:] = 7.
    EJ.ask({q: v[:1] for q, v in late.items()}, langs, lives, str(tmp_path), 0, 1)
    again = torch.load(EL.GR.file(str(tmp_path), "joined", 0), weights_only=False)
    assert all(np.array_equal(R[0][q, 32], again[q, 32]) for q in EJ.ARMS)
    monkeypatch.setattr(EL.FP.BK, "AT", (32, 64))
    np.savez(tmp_path / "f.npz", **{"arm:conventional": np.full((4, 2, 256, 5), .2, dtype=np.float32)})
    monkeypatch.setattr(EJ, "contrasts", lambda M: {"x": M["conventional"][:, 1] - M["kept"][:, 1], "nothing": (M["free"] - M["alien"])[:, 1]})
    J, y = EJ.judge(pub, prv, d, str(tmp_path / "f.npz")), prv["asked_y"].astype(int)
    hand = np.mean([-np.log(np.maximum(R[i]["kept", 64][np.arange(256), y[i]], 1e-4)).mean() for i in range(4)])
    assert J["laws"] == 2 and abs(J["loss"]["kept"][1] - hand) < 1e-4 and abs(J["registered"]["x"]["interval"][0] - (np.log(5) - hand)) < 1e-3
    assert J["registered"]["nothing"]["interval"] == [0, 0, 0] and not J["registered"]["nothing"]["holds"]


def test_the_registered_contrasts_have_the_right_sign():
    M = {q: np.full((3, 4), v) for q, v in (("kept", .4), ("free", .5), ("sums", .6), ("alien", .55), ("cut", .45), ("conventional", .9))}
    assert np.allclose([v[0] for v in EJ.contrasts(M).values()], [.1, .15, .05, .1, .5])
