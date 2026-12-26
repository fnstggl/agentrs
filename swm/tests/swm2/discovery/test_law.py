"""The learned form of laws must do what the closed form cannot: predict effects nobody tested from effects of the same entity that were tested."""
import numpy as np
import torch

from swm2.discovery import neural as N

B, NN, S = 3, 4, 6                                                              # entities 4, one control, one clamp


def worlds(n, r, shared=True, tested=0.5):
    """Coefficients = kind-specific numbers x one hidden factor per receiver (or independent factors: then nothing can be carried over). Some push and clamp relations are never tested."""
    live = torch.ones(n, NN, S)
    m = np.exp(r.normal(0, 0.5, (n, NN)))
    ind = np.exp(r.normal(0, 0.5, (n, NN, S)))
    kind = np.array([[1.0, -0.5, 0.2], [0.6, 0.3, -0.4], [1.2, 0.0, 0.5], [0.8, -0.7, 0.0]])
    ty = torch.full((NN, S), 1)
    ty[range(NN), range(NN)], ty[:, NN], ty[:, NN + 1] = 0, 2, 3
    c = kind[ty.numpy()][None] * (m[:, :, None] if shared else ind)[..., None]
    X = r.normal(0, 1, (n, NN, 60, S, B))
    miss = r.random((n, NN, 2)) > tested
    X[:, :, :, NN:] *= ~miss[:, :, None, :, None]
    X = X.reshape(n, NN, 60, -1)
    y = np.einsum("wnqp,wnp->wnq", X, c.reshape(n, NN, -1)) + r.normal(0, 0.1, (n, NN, 60))
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    ev = (f(np.einsum("wnqp,wnqk->wnpk", X, X) / 60), f(np.einsum("wnqp,wnq->wnp", X, y) / 60), torch.full((n,), 60.0), f((y ** 2).mean(-1)))
    return ev, live, ty, f(c), torch.tensor(miss)


def error(m, w):
    ev, live, ty, c, miss = w
    st = m(m.init(len(live), NN, S, ty), ev, None, live)
    e = ((m.coef(st) - c) ** 2).sum(-1)[:, :, NN:]
    return e[miss].mean(), e[~miss].mean()


def practise(kind, shared, steps=250, lr=1e-2):
    torch.manual_seed(0)
    m, r = N.KINDS[kind](B, D=16), np.random.default_rng(0)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(steps):
        a, b = error(m, worlds(32, r, shared))
        opt.zero_grad()
        (a + b).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        return [float(x) for x in error(m, worlds(400, np.random.default_rng(99), shared))]


def test_untested_effects_follow_from_tested_ones_only_if_they_share_a_number():
    torch.set_num_threads(1)
    law, old = practise("law", True), practise("solve", True)
    assert law[0] < 0.35 * old[0], (law, old)                                   # positive control
    law, old = practise("law", False), practise("solve", False)                 # negative control: nothing to carry over
    assert law[0] > 0.9 * old[0], (law, old)


def test_silent_decoder_is_the_closed_form():
    w = worlds(8, np.random.default_rng(3))
    a, b = N.Law(B, D=16), N.Solve(B)
    a.off = True
    with torch.no_grad():
        x, y = (m.coef(m(m.init(8, NN, S, w[2]), w[0], None, w[1])) for m in (a, b))
    assert torch.allclose(x, y)
