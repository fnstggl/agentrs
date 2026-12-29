"""Kinds of operation: the world is what it says, the learner sees labels only, and experience with a kind helps its new operations and not by itself those of another"""
import numpy as np
import torch

from swm2.v3cpu import kinds as KI, manner as MA


def test_world_and_reader():
    torch.set_num_threads(1)
    r = np.random.default_rng(3)
    # two kinds with opposite habits: waves along one axis, a saddle
    up = lambda g: (lambda a: lambda x: np.clip(1.4 * np.sin(a * x[..., 0] + .3 * x[..., 1]), -4, 4))(1.5 + .2 * g.normal())
    saddle = lambda g: (lambda a: lambda x: np.clip(x[..., 0] * x[..., 1] * a, -4, 4))(1 + .2 * g.normal())
    P, Q = (KI.world([op], ("test", n), 160, 24) for op, n in ((up, "up"), (saddle, "saddle")))
    T = KI.world([up], ("test", "ask"), 32, 24, 64)
    R = KI.Readout(**{q: T[q][0] for q in ("W", "p", "o", "k", "cuts")})
    assert (R.label(T["u"][0], T["v"][0]) == T["y"][0]).mean() > .99                          # stored in single precision
    assert np.allclose(T["curves"].sum(2), 1, atol=1e-5) and (MA.fits(torch.tensor(T["u"][:, None]), MA.heard(T, slice(0, 88))).log().mean() > -.35)
    ask, none = slice(24, 88), MA.Manner(96)
    own, foreign = (MA.practise(none, D, rounds=30)[0] for D in (P, Q))
    l = {n: MA.read(M, T, 8, ask).mean() for n, M in (("none", none), ("own", own), ("foreign", foreign))}
    assert l["own"] < l["none"] - .1 and l["own"] < l["foreign"] - .1
    # values and unseen labels never enter: overwritten, nothing changes
    D = {**T, "u": np.full_like(T["u"], np.nan), "y": np.where(np.arange(88) < 24, T["y"], 0)}
    a, b = (MA.read(own, d, 8, ask, whole=True, K=4) for d in (T, {**D, "y": np.concatenate([D["y"][:, :24], T["y"][:, 24:]], 1)}))
    assert torch.equal(a, b)
    H = {**P, "u": np.full_like(P["u"], np.nan)}
    assert torch.equal(MA.practise(none, H, rounds=3)[0].m, MA.practise(none, P, rounds=3)[0].m)
    # evidence tells the kinds apart
    q = MA.Manners([own, foreign], [.5, .5])
    assert q.odds(T, 24)[:, 0].mean() > .75 and np.allclose(q.odds(T, 0), .5)


def test_kinds_are_drawn_and_repeat():
    A, B = (KI.draw("test", 3)[0] for _ in range(2))
    x = np.random.default_rng(0).normal(size=(50, 2))
    for (a, _), (b, _) in zip(A, B):
        assert np.array_equal(a(np.random.default_rng(1))(x), b(np.random.default_rng(1))(x))
