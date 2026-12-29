"""The network that revises: classes are nameless, unbought rows are invisible, twins agree on what is given."""
import numpy as np
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import revise as RV, reviser as RW


def test_groups_with_seven_kinds():
    K = RW.PRACTISED + RW.NOVEL
    away = {q: [] for q in K}
    for i in range(16):
        g = RW.group(("t", i), E.TRAIN_FAM)
        X = RV.inputs(g["seed"], g["d"], RV.DONOR + 2048)
        z = g["side"] * X[g["rows"], g["column"]] > 0
        assert not z[:32].any() and z[32:56].all() and not z[56:88].any() and z[88:].all() and len(set(g["rows"])) == len(g["rows"])
        assert (g["y"][:, ~z] == g["y"][0, ~z]).all()                                        # inside nothing changes
        for q, y in zip(K, g["y"]):
            away[q].append((y[z] != g["y"][0, z]).mean())
    m = {q: np.mean(v) for q, v in away.items()}
    assert m["holds"] == 0 and m["reversed"] > .5 and all(m[q] > .08 for q in K[1:]), m


def _batch(k=3, B=2, N=56 + 10):
    g = torch.Generator().manual_seed(1)
    p = torch.zeros(B, N, 4)
    p[..., :k] = torch.rand(B, N, k, generator=g)
    p = p / p.sum(-1, keepdim=True)
    return torch.randn(B, N, 10, generator=g), p, torch.randn(B, N, generator=g), torch.randint(0, k, (B, 56), generator=g), (torch.arange(4) < k)[None].expand(B, 4)


def test_names_mean_nothing_and_unbought_rows_are_invisible():
    torch.manual_seed(0)
    M = RW.Reviser(32, 4, 2).eval()
    x, p, s, y, real = _batch()
    live = RW.bought([1, 3], [2, 0])
    assert live.sum(1).tolist() == [8 + 12, 8 + 12] and live[0, 32:36].all() and not live[0, 36:].any()
    a, w = M(x, p, s, y, live, real)
    turn = torch.tensor([2, 0, 1, 3])
    b, v = M(x, p[..., torch.argsort(turn)], s, turn[y], live, real)
    assert torch.allclose(a[..., :3], b[..., turn[:3]], atol=1e-4) and torch.allclose(w, v, atol=1e-4) and (a[..., 3] < -1e6).all()
    y2, x2, p2 = y.clone(), x.clone(), p.clone()
    hidden = ~live[0]
    y2[0, hidden], x2[0, :56][hidden], p2[0, :56][hidden] = 1, 5., p[0, 0]
    c, u = M(x2, p2, s, y2, live, real)
    assert torch.allclose(a[0], c[0], atol=1e-4) and torch.allclose(w[0], u[0], atol=1e-4)
    y3 = y.clone()
    y3[:, 8:] = (y3[:, 8:] + 1) % 3
    assert torch.allclose(M(x, p, s, y, live, real, deaf=True)[0], M(x, p, s, y3, live, real, deaf=True)[0], atol=1e-5) and not torch.allclose(a, M(x, p, s, y3, live, real)[0], atol=1e-3)
