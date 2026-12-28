"""Weights shared by many problems: the same answers as separate fits, and a derivative that is one."""
import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, pooled as PO, solve as SO, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")


def setting(M=5, P=4, n=16):
    key, w, env, judge = T.problems("pooled", P, W.TRAIN)
    X, y, on = env.rows(torch.full((P,), n, device="cuda"))
    g = G.randomly(KE.keys("pooled graphs", M), name="pooled test").to("cuda")
    from types import SimpleNamespace
    return g, SimpleNamespace(X=X, y=y, on=on, classes=env.classes), judge


def test_same_answers_as_one_fit_a_problem(monkeypatch):
    g, d, judge = setting()
    s = PO.Shared(g, KE.keys("w", 5), E=3, at=4)
    own, said = s.rows(d, torch.arange(4, device="cuda"), judge.X, judge.y)
    i = torch.arange(5, device="cuda").repeat_interleave(4)
    pr = torch.arange(4, device="cuda").repeat(5)
    W_ = {k: v.view(5, 3, *v.shape[1:])[i].flatten(0, 1) for k, v in s.W.items()}
    eye = dict(O=torch.eye(G.H, device="cuda").expand(60, 1, G.H, G.H), Ob=torch.zeros(60, 1, G.H, device="cuda"))
    monkeypatch.setattr(SO, "starts", lambda *a, **k: G.Params({k: eye[k] if k in eye else W_[k] for k in G.shapes(4)}))
    f = SO.Fit(g.pick(i), pr, d.X, d.y, d.on, d.classes, KE.keys("x", 20), "x", judge.X, E=3)
    assert torch.allclose(f.said.gather(2, judge.y[pr][..., None])[..., 0].view(5, 4, -1), said, atol=2e-3)
    assert torch.allclose(f.own.gather(2, d.y[pr][..., None])[..., 0].view(5, 4, -1), own, atol=2e-3)


def test_derivative_is_a_difference_and_learning_lowers_the_loss():
    g, d, _ = setting(M=8, P=8, n=32)
    s = PO.Shared(g, KE.keys("w", 8), E=2, at=8)
    d64 = type(d)(X=d.X.double(), y=d.y, on=d.on, classes=d.classes)
    s.W, s.O = {k: v.double() for k, v in s.W.items()}, {k: v.double() for k, v in s.O.items()}
    l, D = s.gradient(d64.X, d.y, d.on, d.classes)
    torch.manual_seed(0)
    V = {k: torch.randn_like(v) for k, v in s.W.items()}
    W0, e = s.W, 5e-5                                                                   # the scores come back in 32 bits
    f = []
    for h in (e, -e):
        s.W = {k: v + h * V[k] for k, v in W0.items()}
        f.append(s.gradient(d64.X, d.y, d.on, d.classes)[0].double())
    want, got = (f[0] - f[1]) / (2 * e), sum((D[k] * V[k]).view(8, -1).sum(1) for k in D)
    assert ((want - got).abs() <= 0.003 + 0.03 * want.abs()).float().mean() >= 0.87, (want, got)      # a node at a kink may differ
    s.W = {k: v.float() for k, v in W0.items()}
    s.O = {k: v.float() for k, v in s.O.items()}
    i = torch.arange(8, device="cuda")
    c = s.learn(d, i, i, KE.keys("learn", 1), steps=50)
    assert (s.judge(d, i) <= c[0] + 1e-5).all() and float((c[0] - s.judge(d, i)).mean()) > 0.02


def test_batches_go_through_all_rows_and_replay_is_the_same_as_running():
    from swm2.v3gpu import learn as LE
    g, d, judge = setting(M=6, P=3, n=64)
    key = KE.keys("order", 3)
    out = []
    for fast in (True, False):
        r = LE.rule(18, "cuda", lr=0.01)
        c = LE.start(g.pick(torch.arange(6, device="cuda").repeat(3)), torch.arange(3, device="cuda").repeat_interleave(6), 3, d.classes, KE.keys("c", 18), r)
        w = torch.ones(3, 64, device="cuda")
        w[:, 60:] = 0
        l = c.learn(d.X, d.y, w, r, 30, fast=fast, batch=16, key=key)
        out.append((l, c.nll(judge.X, judge.y).mean(1), c.work))
    assert torch.allclose(out[0][0], out[1][0], atol=2e-3) and torch.allclose(out[0][1], out[1][1], atol=5e-3)
    f = g.pick(torch.arange(6, device="cuda"))
    assert torch.allclose(out[0][2][:6], 3 * G.Plan(f, torch.zeros(6, dtype=torch.long, device="cuda"), 1, check=False).flops * 16 * 30 + G.Plan(f, torch.zeros(6, dtype=torch.long, device="cuda"), 1, check=False).flops * judge.X.shape[1])
