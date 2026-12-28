"""Replay on tables whose answer is known: listening helps exactly where kinds exist, and nothing unpaid is used."""
import torch

from swm2.v3gpu import replay as RP


def made(P, G, kinds, seed, spread=0.05):
    """With kinds: a problem asks for two properties, one of ``kinds`` each; a graph has one of each. So few probes can find both, trying every pair cannot"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    n = max(1, kinds)
    one, two = torch.arange(G) % n, torch.arange(G) // n % n
    p, q = torch.randint(0, n, (P,), generator=g), torch.randint(0, n, (P,), generator=g)
    base = 0.25 + 0.1 * torch.randn(G, generator=torch.Generator().manual_seed(7))
    s = base + spread * r(P, G) + (0.4 * (p[:, None] == one[None]) + 0.4 * (q[:, None] == two[None]) if kinds else 0)
    k = torch.full((P,), 4)
    held = s - torch.log(k.float())[:, None]
    return RP.table(held, -held + 0.02 * r(P, G), torch.full((P, G), 100.0), k), p


def test_listening_helps_where_there_are_kinds_and_only_there():
    for kinds, helps in ((8, True), (0, False)):
        a, _ = made(400, 128, kinds, 1)
        b, p = made(200, 128, kinds, 2)
        o = RP.order(a, 24)
        G = RP.Gauss(a, shrink=0.1)
        fixed, own = o.expand(b.P, -1), RP.play(b, G, 24)
        other = RP.play(b, G, 24, told=torch.arange(b.P).roll(1))
        f, w, x = (RP.worth(b, t, [1200.0]).mean() for t in (fixed, own, other))
        assert (float(f - w) > 0.05 and float(x - w) > 0.05) if helps else abs(float(f - w)) < 0.03, (kinds, f, w, x)


def test_unpaid_outcomes_are_not_used():
    a, _ = made(300, 120, 12, 1)
    b, _ = made(50, 120, 12, 3)
    G = RP.Gauss(a)
    t = RP.play(b, G, 10)
    assert all(len(set(r.tolist())) == 10 for r in t)
    paid = torch.zeros(b.P, b.G, dtype=torch.bool).scatter(1, t, True)
    b.s = torch.where(paid, b.s, torch.tensor(5.0))
    assert torch.equal(t, RP.play(b, G, 10))


def test_the_posterior_is_the_textbook_one():
    a, _ = made(300, 30, 5, 1)
    G = RP.Gauss(a, noise=0.1)
    took, seen = torch.tensor([[3, 7, 11]]), torch.tensor([[0.1, 0.9, 0.4]])
    m, s = G.posterior(took, seen)
    o = took[0]
    K = G.cov[o][:, o].double() + 0.01 * torch.eye(3).double()
    C = G.cov[:, o].double()
    want = G.mean.double() + C @ torch.linalg.solve(K, (seen[0] - G.mean[o]).double())
    var = G.cov.diag().double() - (C @ torch.linalg.inv(K) * C).sum(1)
    assert torch.allclose(m[0].double(), want, atol=1e-4) and torch.allclose(s[0].double(), var.sqrt(), atol=1e-4)
