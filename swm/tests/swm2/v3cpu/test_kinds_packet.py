"""The packet of kinds: nothing private in the public file, twins differ in labels only, the pointwise control is level at every single row, the judge rewards what is right and nothing else"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import kinds as K                                                                            # noqa: E402
from swm2.v3cpu import manner as MA                                                          # noqa: E402

torch.set_num_threads(1)


def test_packet_control_and_judge(tmp_path):
    pub, prv, _ = K.draw("test packet", 3, past=24, new=6)
    assert not any(q in pub for q in ("asked_y", "u", "order", "kinds")) and pub["new_y"].shape == (3, 12, K.PAID) and pub["past_y"].shape == (3, 24, K.SEEN)
    for i in range(3):
        at = np.argsort(prv["order"][i])                                                     # problem j and its twin j + 6
        a, b = at[:6], at[6:]
        assert np.array_equal(pub["new_x"][i][a], pub["new_x"][i][b]) and np.array_equal(pub["new_r"][i][a], pub["new_r"][i][b]) and np.allclose(prv["u"][i][a], -prv["u"][i][b])
        assert np.array_equal(pub["crossed_y"][i][a], pub["new_y"][i][b][:, 8:32]) and (pub["new_y"][i][a] != pub["new_y"][i][b]).mean() > .1
    T, ask = K.problems(pub, "new", 0), slice(K.PAID, K.PAID + K.ASKED)
    P = K.problems(pub, "past", 0)
    own, mixed = (MA.practise(MA.Manner(64), P, rounds=20, weight=4., over=1.8, seed=s)[0] for s in (0, 1))
    c = MA.Pointwise(own, mixed)
    (A, m), (B, n), (D, _) = own.maps(T["x"]), c.maps(T["x"]), mixed.maps(T["x"])
    assert torch.equal(m, n) and torch.allclose((A ** 2).sum(-1), (B ** 2).sum(-1), rtol=1e-4)                   # the same normal at every row
    cor = lambda Q: (Q @ Q.transpose(1, 2)) / (Q.norm(dim=-1)[:, :, None] * Q.norm(dim=-1)[:, None])
    assert torch.allclose(cor(B), cor(D), atol=1e-4) and not torch.allclose(cor(B), cor(A), atol=.05)            # between rows only the other's
    p, z, e = MA.answers(own, T, 4, ask, upto=8, steps=40, keep=2, K=8)
    assert np.allclose(p.sum(-1), 1, atol=1e-3) and e.shape == (12,) and (e < 0).all()
    # restoring the replies restores the forecasts; the twin's replies give others
    y = T["y"].copy()
    y[:, 8:32] = pub["crossed_y"][0]
    f = lambda y=None: MA.answers(own, T, 32, ask, y=y, steps=16, keep=2, K=4, start=z[:, :4], seed=1)[0]
    assert np.array_equal(f(), f()) and np.abs(f() - f(y)).max() > .05
    # the judge
    right = lambda w: np.stack([np.stack([w * np.eye(4)[prv["asked_y"][i]] + (1 - w) / 4] * len(K.AT)) for i in range(3)])
    better = np.linspace(.3, .8, len(K.AT))[None, :, None, None, None]
    arm = {"none": .2, "mixed": .3, "foreign": .1, "own 64": .35, "own 256": .45, "own 1024": .6, "pointwise": .4, "pointwise, generic": .35, "recall": .2, "own or mixed": .55, "foreign or mixed": .3, "told": .7}
    noise = np.random.default_rng(0).uniform(.97, 1.03, (3, 1, 1, 1, 1))
    write = lambda arm, fork: np.savez(tmp_path / "a.npz", kinds=[0, 1, 2], **{f"arm:{a}": right(w) * better * noise + (1 - better * noise) / 4 for a, w in arm.items()}, **{f"fork:{a}": right(w)[:, 0] for a, w in fork.items()})
    fork = {"on": .6, "crossed": .1, "again": .4, "restart": .6, "restored": .6}
    write(arm, fork)
    good = K.judge(pub, prv, [str(tmp_path / "a.npz")])
    assert all(good["verdicts"].values()) and good["after 8 labels"]["restored equals on"] and 8 < good["labels own needs for what mixed reaches"]["48"]["mean"] < 48 or good["labels own needs for what mixed reaches"]["48"]["mean"] < 8
    write({**arm, "pointwise": .6, "foreign or mixed": .2, "own 256": .6}, {**fork, "crossed": .7})
    bad = K.judge(pub, prv, [str(tmp_path / "a.npz")])["verdicts"]
    assert [v for q, v in bad.items()] == [True, False, False, False, True, False]


def test_needed():
    assert K.needed([1, .9, .8, .7, .6, .5, .4], .75) == 12 and K.needed([1, .9, .8, .7, .6, .5, .4], 1.2) == 0 and np.isnan(K.needed([1] * 7, .5))
