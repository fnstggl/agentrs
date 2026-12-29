"""An unmarked stream: the open file does not say which kind a problem is of, shuffling keeps problem and labels together, weights of the parts follow what they had said, the judge credits only what was won"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import kinds as KP                                                                           # noqa: E402
import streams as ST                                                                         # noqa: E402


def test_stream(tmp_path):
    pub, prv = ST.draw("stream test", 2, each=6, new=3)
    n, m = 6 * ST.FEW, 3 * (ST.FEW + ST.ABSENT)
    assert pub["past_y"].shape == (2, n, KP.SEEN) and pub["new_y"].shape == (2, m, KP.PAID) and prv["asked_y"].shape == (2, m, KP.ASKED)
    assert not {"past_kind", "new_kind", "asked_y", "salt"} & set(pub) and sorted(set(prv["past_kind"][0])) == list(range(ST.FEW)) and (np.diff(prv["past_kind"][0]) != 0).sum() > ST.FEW
    T = KP.problems(pub, "new", 0)
    at = np.take_along_axis(T["curves"].max(-1)[:, :KP.PAID], T["y"][:, :KP.PAID, None], 2)
    assert (at > .02).all()                                                                  # the label heard is possible at some value of the operation: rows, readout and labels belong together
    k, eye = prv["new_kind"], np.eye(4)
    for s in range(2):
        right, flat = np.broadcast_to(eye[prv["asked_y"][s]], (len(ST.AT), m, KP.ASKED, 4)), np.full((len(ST.AT), m, KP.ASKED, 4), .25)
        mix = lambda w: w * right + (1 - w) * flat
        good = np.where((k[s] < ST.FEW)[None, :, None, None], mix(.6), mix(.2))
        e = np.zeros((4, len(ST.AT), m))
        e[1, 1:], e[2, 1:] = 5., -5.                                                         # part one had foretold the labels, part two had not
        np.savez(tmp_path / f"stream.{s}.npz", p=np.stack([mix(.2), good, flat, flat]).astype(np.float16), evidence=e, share=np.array([.5, .5]), seconds=np.array([1., 2., 3.]))
        np.savez(tmp_path / f"told.{s}.npz", p=mix(.6).astype(np.float16))
    p, w = ST.spoken(np.load(tmp_path / "stream.0.npz"), "evidence")
    assert w[1, -1].min() > .95 and np.allclose(w.sum(0), 1) and np.allclose(p.sum(-1), 1, atol=1e-2)
    r = ST.judge(pub, prv, str(tmp_path))
    assert r["contrasts"]["recurring: found over pooled"]["24"][0] > .1 and abs(r["contrasts"]["absent: found over pooled"]["24"][0]) < .02 and len(r["verdicts"]) == 4
