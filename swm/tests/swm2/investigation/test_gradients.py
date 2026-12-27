"""R000002/F5: the loss on independent rows must reach the generator through every update. Each check has a mutant that must fail it."""
import numpy as np
import pytest
import torch

from swm2.investigation import child as CH
from swm2.investigation import episodes as E
from swm2.investigation import investigator as I
from swm2.investigation import rule as R


def scalar(a, detach=False, steps=3):
    w = torch.zeros((), dtype=torch.float64)
    a_ = a.detach() if detach else a
    for _ in range(steps):
        w = w - a_ * (w - 1)
    return (w - 1) ** 2 / 2


def test_scalar_witness():
    a = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    L = scalar(a)
    g, = torch.autograd.grad(L, a)
    h = 1e-6
    num = (scalar(a.detach() + h) - scalar(a.detach() - h)) / (2 * h)
    exact = -3 * (1 - 0.5) ** 5
    assert abs(float(L.detach()) - 0.0078125) < 1e-12
    assert abs(exact + 0.09375) < 1e-12
    assert abs(float(g) - exact) < 1e-6 and abs(float(num) - exact) < 1e-6


def test_scalar_mutant_without_path():
    a = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    assert not scalar(a, detach=True).requires_grad


def small(seed=0, n=24):
    ep = I.tensors(E.batch(("grad", seed), 3, n, 32, 0.0))
    ep["X"], ep["Xq"] = ep["X"].double(), ep["Xq"].double()
    return ep


def terminal(P, z, ep, steps, **kw):
    P = CH.unroll(P, z, ep["X"], ep["y"], steps, I.classes(ep), **kw)
    return CH.nll(P, ep["Xq"], ep["yq"], I.classes(ep)).sum()


@pytest.mark.parametrize("steps", [1, 5])
def test_directional_derivative_of_generated_network(steps):
    """Start weights and learning rule of a real small network: autodiff through the whole training against a central difference, 64 bits, no other loss."""
    ep = small()
    g = torch.Generator().manual_seed(1)
    P = [p.double().requires_grad_(True) for p in CH.random_init(E.D, 8, E.C, 3, g)]
    z = (torch.randn(3, 4, R.D, generator=g, dtype=torch.float64) * 0.3).requires_grad_(True)
    G = torch.autograd.grad(terminal(P, z, ep, steps), P + [z])
    dirs = [torch.randn(p.shape, generator=g, dtype=torch.float64) for p in P + [z]]
    f = lambda e: terminal([p.detach() + e * d for p, d in zip(P, dirs)], z.detach() + e * dirs[-1], ep, steps)
    f2 = lambda e: float(f(e).detach())
    num = (f2(1e-6) - f2(-1e-6)) / 2e-6
    ana = float(sum((a * d).sum() for a, d in zip(G, dirs)))
    assert abs(num) > 1e-4
    assert abs(num - ana) < 1e-4 * max(1, abs(num))
    only_rule = float((G[-1] * dirs[-1]).sum())
    fz = lambda e: float(terminal([p.detach() for p in P], z.detach() + e * dirs[-1], ep, steps).detach())
    assert abs((fz(1e-6) - fz(-1e-6)) / 2e-6 - only_rule) < 1e-4 * max(1, abs(only_rule)) and abs(only_rule) > 1e-6


def test_approximations_differ_from_exact_and_are_measured():
    ep = small()
    P = [p.double().requires_grad_(True) for p in CH.random_init(E.D, 8, E.C, 3, torch.Generator().manual_seed(1))]
    z = torch.zeros(3, 4, R.D, dtype=torch.float64).requires_grad_(True)
    full = torch.cat([g.flatten() for g in torch.autograd.grad(terminal(P, z, ep, 6), P + [z])])
    fo = torch.cat([g.flatten() for g in torch.autograd.grad(terminal(P, z, ep, 6, first_order=True), P + [z])])
    cos = float(torch.cosine_similarity(full, fo, 0))
    assert 0.5 < cos < 0.999999                                                              # a real approximation: related, not equal
    with pytest.raises(RuntimeError):                                                        # truncated to the last step: no path to the starting weights
        torch.autograd.grad(terminal(P, z, ep, 6, last=1), P)


def test_independent_loss_reaches_every_part_of_the_parent():
    torch.manual_seed(0)
    I.FAST[0] = False
    try:
        m = I.Investigator(d=64, blocks=2, depth=2, slots=8, K=2, hidden=8, dec=32)
        ep = I.tensors(E.batch(("grad", 1), 4, 16, 32, 0.0))
        P, w, z = m(ep)
        loss = I.mixture(I.logp(I.study(P, z, ep, 4, 2), ep["Xq"], ep, 2), w, ep["yq"]).mean()
        loss.backward()
        for part in ("x_in", "y_in", "enc", "core", "gen", "belief", "rule"):
            g = [p.grad.abs().sum() for p in getattr(m, part).parameters() if p.grad is not None]
            assert g and sum(g) > 0, part
        # the mutant that detaches what the parent produced leaves every parameter of the parent without a gradient
        P0, w0, z0 = m(ep)
        cut = I.mixture(I.logp(I.study([p.detach() for p in P0], z0.detach(), ep, 4, 2), ep["Xq"], ep, 2), w0.detach(), ep["yq"]).mean()
        assert all(g is None for g in torch.autograd.grad(cut, list(m.parameters()), allow_unused=True))
    finally:
        I.FAST[0] = True


def test_answers_of_the_judging_rows_are_not_seen():
    m = I.Investigator(d=64, blocks=2, depth=2, slots=8, K=2, hidden=8, dec=32)
    ep = I.tensors(E.batch(("grad", 2), 4, 16, 32, 0.0))
    a = m(ep)
    ep2 = dict(ep, yq=(ep["yq"] + 1) % 2, Xq=ep["Xq"] * 0)
    b = m(ep2)
    assert all(torch.equal(p, q) for p, q in zip(a[0] + [a[1], a[2]], b[0] + [b[1], b[2]]))


def test_known_optimizers_are_points_of_the_rule():
    """The generated expression reproduces torch's own AdamW and SGD where its numbers say so."""
    torch.manual_seed(0)
    for kind in ("adamw", "sgd"):
        p0 = torch.randn(6, 5, dtype=torch.float64)
        z = R.inverse(lr=1e-2, beta1=0.9, beta2=0.99) if kind == "adamw" else R.inverse(lr=0.05, beta1=0.0, power=0.0)
        c = R.decode(z[None].double(), [0.5], [True], 50)
        c["wd"], c["w"], c["c"] = c["wd"] * 0, c["w"] * 0 + 1, c["c"] * 0
        lr = float(torch.exp(c["lr"][0, 0]))
        q = p0.clone().requires_grad_(True)
        o = torch.optim.AdamW([q], lr=lr, betas=(float(c["b1"]), float(c["b2"])), eps=1e-8, weight_decay=0) if kind == "adamw" else torch.optim.SGD([q], lr=lr)
        P, m, v = [p0[None].clone()], [torch.zeros(1, 6, 5, dtype=torch.float64)], [torch.zeros(1, 6, 5, dtype=torch.float64)]
        A = torch.randn(7, 6, dtype=torch.float64)
        for t in range(12):
            loss = (torch.tanh(A @ q) ** 2).sum()
            o.zero_grad()
            loss.backward()
            o.step()
            x = P[0][0].clone().requires_grad_(True)
            g, = torch.autograd.grad((torch.tanh(A @ x) ** 2).sum(), x)
            P, m, v = R.apply(c, P, [g[None]], m, v, torch.tensor([t]))
        assert torch.allclose(P[0][0], q.detach(), atol=1e-5), kind


def test_a_cut_inside_the_update_is_found(monkeypatch):
    """Found by the test above on 2026-12-27: the size of the weights was detached inside the rule. The mutant puts the cut back."""
    old = R.apply
    monkeypatch.setattr(R, "apply", lambda c, P, G, m, v, t: old(c, P, [g.detach() for g in G], m, v, t))
    with pytest.raises(AssertionError):
        test_directional_derivative_of_generated_network(5)
