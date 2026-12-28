"""An operation that outgrows the learned space: a point of the space plus a free function that evidence from several origins can afford (results/swm3/v3cpu/DESIGN_PRECISION.md). And its conventional rival, a network with
free weights on the same evidence"""
import math
import time

import numpy as np
import torch

from . import invent as IN
from . import space as SP

M = 300


def _waves():
    g = torch.Generator().manual_seed(5)
    return torch.randn(2, M, generator=g) * torch.exp(torch.rand(1, M, generator=g) * 2.3 - 0.7), torch.rand(1, M, generator=g) * 2 * math.pi


W, H = _waves()


class Loose:
    """point(a, b) + weights . cosines of all scales; called with a tensor [.., 2] or with two arrays, like space.Point"""

    def __init__(self, point, scale=0.3, c=None):
        self.point, self.scale, self.c = point, scale, torch.zeros(M) if c is None else c

    @property
    def z(self):
        return self.point.z

    def _at(self, x):
        return self.point.space(x, self.point.z.expand(*x.shape[:-2], -1)) + self.scale * (torch.cos(x @ W + H) * math.sqrt(2 / M)) @ self.c

    def __call__(self, x, b=None):
        if b is None:
            return self._at(x)
        with torch.no_grad():
            x = torch.stack([torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in (x, b)], -1)
            return self._at(x[None])[0].numpy().astype(float)


class Net(torch.nn.Module):
    """The conventional rival: two inputs, one number, free weights"""

    def __init__(self, seed, width=64):
        super().__init__()
        torch.manual_seed(seed)
        L, a = torch.nn.Linear, torch.nn.SiLU
        self.net = torch.nn.Sequential(L(2, width), a(), L(width, width), a(), L(width, 1))

    def forward(self, x, b=None):
        if b is None:
            return self.net(x)[..., 0]
        with torch.no_grad():
            return self.net(torch.stack([torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in (x, b)], -1))[:, 0].numpy().astype(float)


def seated(op, origins):
    """Every origin's two pairs in the order in which ``op`` explains it best -> X [origins, 2, problems, rows, 2], y, k"""
    out = []
    for o in origins:
        p, q = SP._two_pairs(op, o)
        x = torch.stack([o.columns([a, b]) for a in (p, p[::-1]) for b in (q, q[::-1])])     # [orders, 2, problems, rows, 2]
        Q, _, T, n, _ = x.shape
        with torch.no_grad():
            v = op(x.reshape(-1, n, 2)).view(Q, 2, T, n)
            e = IN.evidence(v.permute(0, 2, 3, 1).reshape(-1, n, 2), o.y[None].expand(Q, T, n).reshape(-1, n), o.k[None].expand(Q, T).reshape(-1)).view(Q, T).sum(1)
        out.append(x[int(e.argmax())])
    return torch.stack(out), torch.stack([o.y for o in origins]), torch.stack([o.k for o in origins])


def explained(op, X, y, k):
    """Nats that the operation explains in the seats: one quantity or both, summed over origins"""
    N, _, T, n, _ = X.shape
    v, yy, kk = op(X.reshape(-1, n, 2)).view(N, 2, T, n), y.reshape(-1, n), k.reshape(-1)
    one = IN.evidence(v[:, 0].reshape(-1, n), yy, kk).view(N, T).sum(1)
    two = IN.evidence(v.permute(0, 2, 3, 1).reshape(-1, n, 2), yy, kk).view(N, T).sum(1)
    return (torch.logaddexp(one, two) - math.log(2)).sum()


@torch.enable_grad()
def loosen(op, origins, scale=0.3, steps=100, lr=0.05):
    """The free function that the evidence of the origins supports beside the point (normal prior on its weights)"""
    f = Loose(op.point if isinstance(op, Loose) else op, scale)
    X, y, k = seated(f, origins)
    f.c = torch.zeros(M, requires_grad=True)
    o = torch.optim.Adam([f.c], lr=lr)
    for i in range(steps):
        l = explained(f, X, y, k) - 0.5 * (f.c ** 2).sum()
        o.zero_grad()
        (-l).backward()
        o.step()
    f.c = f.c.detach()
    return f


@torch.enable_grad()
def network(X, y, k, seconds, seed=0, steps=300, lr=0.01, decay=1e-2, least=3):
    """Ordinary training on the same evidence, the seats given: networks from new starts until the ``seconds`` are used up (at least ``least``); the best by evidence, less the same normal prior on its weights -> Net"""
    t, best, i = time.process_time(), (-1e18, None), 0
    while i < least or time.process_time() - t < seconds:
        f = Net(1000 * seed + i)
        o = torch.optim.AdamW(f.parameters(), lr=lr, weight_decay=decay)
        for j in range(steps):
            for p in o.param_groups:
                p["lr"] = lr * (0.5 + 0.5 * math.cos(math.pi * j / steps)) + 1e-5
            l = explained(f, X, y, k)
            o.zero_grad()
            (-l / X.shape[0]).backward()
            o.step()
        with torch.no_grad():
            v = float(explained(f, X, y, k))
        best, i = max(best, (v, f), key=lambda q: q[0]), i + 1
    return best[1].requires_grad_(False)


ARMS, AT, FROM = ("climbed", "again", "loosened", "network"), (1, 2, 4, 8, 16), 8          # the free function comes with the eighth origin


def ages(space, origins, true, at=AT, seed=0, scale=0.3, tries=112, network_too=True, **how):
    """The operation of every arm after the first N origins, for every N of ``at`` (doublings). ``true``: the pairs of every origin in their true order, for the network only -> {(N, arm): (body, seconds of this stage)}"""
    clock, out = time.process_time, {}
    t = clock()
    first, _ = SP.find(space, origins[:1], seed=seed, rest=[origins[0].best()], tries=tries, best=4)
    s1 = clock() - t
    climbed = again = first
    for N in at:
        O = origins[:N]
        t = clock()
        if N > 1:
            climbed = SP.find(space, O, start=climbed.z, steps=25, lr=0.05)[0]
        out[N, "climbed"] = (climbed, clock() - t if N > 1 else s1)
        t = clock()
        if N > 1:
            again = SP.refind(space, O, again, seed=seed + N, **how)[0]
        a = clock() - t if N > 1 else s1
        t = clock()
        out[N, "again"] = (again, a)
        out[N, "loosened"] = (loosen(again, O, scale) if N >= FROM else again, a + clock() - t)
        if network_too:
            t = clock()
            X = torch.stack([o.columns([p, q]) for o, (p, q) in zip(O, true)])
            f = network(X, torch.stack([o.y for o in O]), torch.stack([o.k for o in O]), out[N, "loosened"][1], seed=seed + N)
            out[N, "network"] = (f, clock() - t)
    return out


def experiment(m, space, key, op, fams, at=AT, B=6, T=9, before=4, D=20, say=print):
    """One operation, one trained learner: one history of max(at) origins, its operation at every age exchanged in the common state of B recipients -> rows (bodies.exchange, with "origins": N), seconds"""
    from . import bodies as BO
    from . import lives as LI
    _, pairs, L = BO.lived(m, (*key, "donors"), max(at), 8, op, fams)
    O, true = [IN.Origin(l) for l in L], []
    for l, p in zip(L, pairs):                                                               # an origin whose two quantities are one gets another pair of its inputs as the second seat
        true.append((p[0], p[1] if len(p) > 1 else next((a, b) for a in range(l.d) for b in range(l.d) if a != b and {a, b} != set(p[0]))))
    made = ages(space, O, true, at)
    say("bodies", op)
    _, _, F = BO.lived(m, (*key, "reference"), 4, 8, op, fams)
    F = [IN.Origin(l) for l in F]
    reference = SP.find(space, F, seed=99, rest=[o.best() for o in F], tries=340)[0]
    rows = BO.exchange(m, key, op, fams, reference, [({"origins": N}, {a: made[N, a][0] for a in ARMS}) for N in at], B, T, before, D)
    return rows, [dict(operation=op, origins=N, arm=a, seconds=round(v[1], 1)) for (N, a), v in made.items()]
