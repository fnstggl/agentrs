"""The learned maker of operations: probabilities, either sign, more labels of a known family sharpen the forecast, learning from past labels lowers the loss of new operations, questions' labels are never used"""
import numpy as np
import torch

from swm2.v3cpu import kinds as KI, maker as MK


def family(g):
    a, b, s = g.uniform(1, 2.5), g.uniform(0, 6), g.choice([-1, 1])
    return lambda x: np.clip(s * 1.4 * np.sin(a * x[..., 0] + b) * x[..., 1], -4, 4)


def test_maker_learns_a_family():
    torch.set_num_threads(1)
    P, T = KI.world([family], ("maker", "past"), 200, 24), KI.world([family], ("maker", "new"), 12, 24, 32)
    ask, M0 = slice(24, 56), MK.Maker(z=3, width=24, layers=2)
    M, book = MK.schooled(P, steps=300, codes=64, batch=32, lr=1e-2, check=100, M=M0)
    p = MK.forecast(M, T, 16, ask, codes=1024)
    assert p.shape[:2] == (12, 32) and np.allclose(p.sum(-1), 1, atol=1e-4)
    blind = {**T, "y": T["y"].copy()}
    blind["y"][:, 16:] = 0
    assert np.array_equal(p, MK.forecast(M, blind, 16, ask, codes=1024))                     # nothing after the 16th label is seen
    assert book[-1][1] < book[0][1] - .02
    before, after = (MK.losses(MK.forecast(m, T, 16, ask, codes=1024), T, ask).mean() for m in (M0, M))
    assert after < before - .02


def test_either_sign():
    M = MK.Maker(z=3, width=16, layers=2)
    x, z = torch.randn(2, 5, 2), torch.randn(1, 7, 3)
    cu = torch.rand(2, 5, KI.BINS)
    l, u = MK.said(M, x, cu, z)
    m, v = MK.said(M, x, cu.flip(-1), z)                                                     # a turned readout is a turned operation
    assert l.shape == (2, 14, 5) and torch.allclose(l[:, :7], m[:, 7:], atol=1e-4) and torch.allclose(u, v)
