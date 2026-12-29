"""Learning what kinds of operations a world is made of: the prior over points of the learned space, changed by the words found so far (results/swm3/v3cpu/DESIGN_FAMILY.md)"""
import math

import numpy as np
import torch

from . import ask as AS
from . import space as SP

FAMILIES = ("angles", "choices", "waves", "bumps")


def member(family, r):
    """An operation of a family with numbers drawn by ``r``"""
    if family == "angles":
        t, s = r.uniform(0, 2 * np.pi), np.exp(r.uniform(-.7, .7))
        return lambda a, b: np.arctan2(a * np.cos(t) + b * np.sin(t), s * (b * np.cos(t) - a * np.sin(t)))
    if family == "choices":
        c, e = np.exp(r.uniform(-.7, .7)), r.choice([-1, 1]) * r.uniform(.5, 1.5)
        return lambda a, b: np.where(np.abs(a) < c * np.abs(b), a, e * b)
    if family == "waves":
        t, w, p = r.uniform(0, 2 * np.pi), r.uniform(1.5, 3), r.uniform(0, 2 * np.pi)
        return lambda a, b: np.sin(w * (a * np.cos(t) + b * np.sin(t)) + p)
    p, q, s = r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(.5, 1)
    return lambda a, b: np.exp(-((a - p) ** 2 + (b - q) ** 2) / (2 * s * s))


@torch.enable_grad()
def closest(space, op, seed=0, tries=400, best=8, steps=150):
    """The point that writes a known operation best on normal inputs (privileged) -> point [d], share of the spread it explains"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(400, 2, generator=g)
    v = torch.as_tensor(op(*x.double().numpy().T), dtype=torch.float32)
    std = lambda u: (u - u.mean(-1, keepdim=True)) / (u.std(-1, keepdim=True) + 1e-6)
    v, X = std(v), x[None]
    with torch.no_grad():
        z = torch.randn(tries, space.d, generator=g)
        e = (std(space(X.expand(tries, -1, -1), z)) - v).pow(2).mean(1)
        z = z[e.argsort()[:best]].clone()
    z.requires_grad_(True)
    o = torch.optim.Adam([z], lr=.05)
    for _ in range(steps):
        e = (std(space(X.expand(best, -1, -1), z)) - v).pow(2).mean(1)
        o.zero_grad()
        (e + .002 * (z ** 2).sum(1)).sum().backward()
        o.step()
    with torch.no_grad():
        e = (std(space(X.expand(best, -1, -1), z)) - v).pow(2).mean(1)
    return z[int(e.argmin())].detach(), 1 - float(e.min())


class Prior:
    """Half the prior the space was trained with, half (or what earlier words say) kernels around the points met so far. Without points it is the old prior"""
    WIDTHS, SHARES = (.15, .25, .4, .6, .85), (0., .25, .5, .75, .9)

    def __init__(self, d, points=()):
        self.d, self.points = d, torch.stack(list(points)) if len(points) else torch.zeros(0, d)
        self.width, self.share = 1.0, 0.0
        if len(self.points) > 1:                                                             # how well would the others have foretold each of them?
            s = {(w, a): float(sum(self._log(p[None], self.points[[j for j in range(len(self.points)) if j != i]], w, a)[0] for i, p in enumerate(self.points))) for w in self.WIDTHS for a in self.SHARES}
            self.width, self.share = max(s, key=s.get)

    def _log(self, z, points, w, a):
        n = -.5 * (z ** 2).sum(1) - .5 * self.d * math.log(2 * math.pi)
        if not len(points) or a == 0:
            return n
        k = torch.logsumexp(-.5 * ((z[:, None] - points[None]) ** 2).sum(-1) / w ** 2, 1) - math.log(len(points)) - .5 * self.d * math.log(2 * math.pi * w * w)
        return torch.logaddexp(n + math.log(1 - a), k + math.log(a))

    def log(self, z):
        return self._log(z, self.points, self.width, self.share)

    def draw(self, n, g):
        """Exactly the share of kernels, drawn apart from the rest: the first draws are those of the blank prior in every arm"""
        z = torch.randn(n, self.d, generator=g)
        m = int(round(n * self.share))
        if m:
            i = torch.randint(len(self.points), (m,), generator=g)
            z[n - m:] = self.points[i] + self.width * torch.randn(m, self.d, generator=g)
        return z


@torch.enable_grad()
def invent(space, origins, prior, seed, tries=340, best=6, steps=50, lr=.08, chunk=85):
    """The most probable operation behind the origins (their pairs told) under ``prior``. The same number of starts and steps for every prior -> point"""
    z = prior.draw(tries, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        s = torch.cat([SP._scores(space, q, origins).sum(1) + prior.log(q) for q in z.split(chunk)])
        z = z[s.argsort(descending=True)[:best]].clone()
    z.requires_grad_(True)
    o = torch.optim.Adam([z], lr=lr)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * (.55 + .45 * math.cos(math.pi * i / steps))
        l = SP._scores(space, z, origins).sum(1) + prior.log(z)
        o.zero_grad()
        (-l.sum()).backward()
        o.step()
    with torch.no_grad():
        l = SP._scores(space, z, origins).sum(1) + prior.log(z)
    return SP.Point(space, z[int(l.argmax())].detach().clone())


def lived(key, name, fams, N, T=6):
    """N origins of an operation (a name of lives.UNKNOWN), rows by chance, pairs told"""
    out = []
    for g in range(N):
        pairs, _, P = AS.world((*key, "origin", g), name, fams, T)
        out.append(AS.seen(pairs, [(X[:AS.ROWS], y[:AS.ROWS], k) for X, y, k in P]))
    return out
