"""The researcher as its own problem: rows from public numbers alone, the same rows inside the loop and from recorded histories, deciders that survive being written down."""
import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, lab as LAB, mirror as MI, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")


def loop(J=None, B=4):
    key, w, env, _ = T.problems("mirror test", B, W.TRAIN, most=256)
    plan = LAB.Plan(updates=10, batch=32, final=10, top=2, purse=1e9)
    return key, env, LAB.run(env, 256, key, plan, G.randomly(KE.sub(key, 16), name="first"), LAB.evolution(), kids=16, rounds=1, J=J and W.Judge(w, 64)), plan


def test_rows_know_nothing_private_and_a_decider_can_be_written_down():
    key, env, N, plan = loop(J=True)
    O = 2
    X = torch.randn(O, 512, 8, 16, device="cuda")
    y = (X[:, :, 0, 0] > 0).long() + 2 * (X[:, :, 1, 1] > 0).long()
    M = MI.Mirror(X, y, 128)
    n = LAB.run(M, 512, KE.keys("own", O), plan, G.randomly(KE.keys("f", O * 8), name="first"), LAB.evolution(), kids=8, rounds=1)
    assert bool((n.w[:, -128:] == 0).all()) and bool((n.w[:, :-128] == 1).all())
    d = LAB.deploy(n, MI.judge(X[:, :64], y[:, :64]))
    seen = {}
    D = MI.Decide(d.learners, None, O, torch.tensor([0, 1, 0, 1], device="cuda"))
    keep = D.scores
    D.scores = lambda X: (seen.setdefault("X", X), keep(X))[1]
    g, p, c = LAB.children(N, key, 32)
    s, cost = D(N, g, p, c)
    assert s.shape == (4, 32) and bool((cost > 0).all()) and seen["X"].shape == (4, 32, 8, 16)
    N.loss = N.loss * 0 + 7                                                                  # another private judge
    assert torch.equal(D(N, g, p, c)[0], s)
    E = MI.Decide(MI.unpack(MI.pack(d)), None, O, D.which)
    assert torch.allclose(E.scores(seen["X"])[0], s, atol=1e-5)
    one = MI.Decide(MI.unpack(MI.pack(d), owner=1), None, 1, torch.zeros(4, dtype=torch.long, device="cuda"))
    assert torch.allclose(one.scores(seen["X"])[0][[1, 3]], s[[1, 3]], atol=1e-5)
    # neighbours in the batch change nothing
    i = torch.tensor([2], device="cuda")
    assert torch.allclose(MI.Decide(d.learners, None, O, torch.tensor([0], device="cuda")).scores(seen["X"][i])[0], s[i], atol=1e-5)


def test_labels_are_ranks_within_a_pool():
    h = torch.arange(100.0, device="cuda")[None]
    y = MI.labels(h)[0]
    assert y[-1] == 3 and y[0] == 0 and torch.bincount(y).tolist() == [45, 30, 17, 8] and bool((y.diff() >= 0).all())


def test_guided_children_are_charged():
    key, env, N, plan = loop()
    D = lambda notes, g, p, c: (torch.arange(p.shape[1], device="cuda").float().expand(len(p), -1), torch.full((len(p),), 5.0, device="cuda"))
    a = LAB.run(env, 256, key, plan, G.randomly(KE.sub(key, 16), name="first"), LAB.guided(D, times=4), kids=8, rounds=1)
    assert a.N == 24 and torch.allclose(a.spent - a.start - a.trained, torch.full((4,), 5.0, device="cuda"), atol=1e-3)


def test_blind_sees_no_outcome_and_shuffled_scores_are_the_same_scores():
    key, env, N, plan = loop()
    got = {}

    class D(MI.Decide):
        def scores(self, X):
            got["X"] = X
            return X[..., 0].sum(-1), torch.ones(len(X), device=X.device)
    which = torch.zeros(4, dtype=torch.long, device="cuda")
    g, p, c = LAB.children(N, key, 32)
    D([], None, 1, which, blind=True)(N, g, p, c)
    a, held = got["X"], N.held.clone()
    N.held = N.held + torch.randn_like(N.held)
    D([], None, 1, which, blind=True)(N, g, p, c)
    assert torch.equal(a, got["X"]) and bool((a != 0).any())
    D([], None, 1, which)(N, g, p, c)
    x = got["X"]
    D([], None, 1, which, shuffled=True)(N, g, p, c)
    y = got["X"]
    assert not torch.allclose(x[:, :, 7], y[:, :, 7]) and torch.allclose(x[:, :, 0, :5], y[:, :, 0, :5], atol=1e-4) and torch.equal(x[:, :, 2:5], y[:, :, 2:5])
    N.held = held
