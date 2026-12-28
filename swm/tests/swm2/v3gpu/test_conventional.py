"""The conventional rival is a fair one: it learns what it should, networks do not see each other, and its count of operations is the count of its products."""
import pytest
import torch

from swm2.v3gpu import conventional as CO, keyed as KE, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")


def problem(B, n, fams):
    key, w, env, _ = T.problems("conventional test", B, fams, most=n)
    X, y, _ = env.rows(torch.full((B,), n, device="cuda"))
    return key, w, env, X[..., :4], y


def test_networks_learn_a_simple_mechanism_far_below_even_odds():
    key, w, env, X, y = problem(6, 2048, ("linear",))
    J, prob = W.Judge(w, 512), torch.arange(6, device="cuda")
    even = float(torch.log(env.k.float()).mean())
    for kind, width in (("dense", 64), ("transformer", 32)):
        net = CO.Net(key, 4, kind, width, 2)
        CO.fit(net, X, y, torch.ones_like(y, dtype=torch.bool), env.classes, prob, 600, lr=3e-3)
        l = -CO.logp(net, J.X[..., :4], env.classes, prob).gather(2, J.y[..., None]).mean()
        assert float(l) < 0.6 * even, (kind, float(l), even)


def test_a_network_does_not_depend_on_its_neighbours():
    key, w, env, X, y = problem(4, 512, W.TRAIN)
    a, b = CO.Net(key, 4, "transformer", 32, 2), CO.Net(key[1:3], 4, "transformer", 32, 2)
    p = torch.arange(4, device="cuda")
    x = CO.logp(a, X, env.classes, p)[1:3]
    assert torch.allclose(x, CO.logp(b, X, env.classes, p[1:3]), atol=1e-4)
    z = CO.Net(key, 4, "dense", 32, 2)(X).sum((1, 2))
    assert z.shape == (4,)


def test_rows_that_are_held_back_do_not_train():
    key, w, env, X, y = problem(3, 1024, W.TRAIN)
    on = torch.ones_like(y, dtype=torch.bool)
    on[:, 700:] = False
    p, out = torch.arange(3, device="cuda"), []
    for bad in (False, True):
        v = y.clone()
        if bad:
            v[:, 700:] = 0
        net = CO.Net(key, 4, "dense", 32, 2)
        CO.fit(net, X, v, on, env.classes, p, 60)
        out.append(CO.logp(net, X, env.classes, p))
    assert torch.equal(*out)


def test_operations_are_those_of_the_products():
    n = CO.Net(torch.arange(2, device="cuda"), 4, "dense", 64, 3)
    assert n.flops == 2.0 * sum(v.shape[1] * v.shape[2] for q, v in n.p.items() if q[0] in "WO")


def test_the_share_of_random_answers_rises_with_random_answers():
    key, w, env, X, y = problem(8, 2048, ("linear",))
    r = torch.rand(y.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    bad = torch.where(r < 0.3, (torch.rand(y.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(2)) * env.k[:, None]).long(), y)
    p, e = torch.arange(8, device="cuda"), []
    for v in (y, bad):
        net = CO.Net(key, 4, "dense", 32, 1, share=True)
        CO.fit(net, X, v, torch.ones_like(y, dtype=torch.bool), env.classes, p, 1000, lr=1e-2)
        e.append(torch.sigmoid(net.e.detach()))
        assert torch.allclose(CO.logp(net, X, env.classes, p).exp().sum(2), torch.ones(8, 2048, device="cuda"), atol=1e-4)
    assert float((e[1] - e[0]).mean()) > 0.1 and float((e[1] > e[0]).float().mean()) >= 0.75, e
