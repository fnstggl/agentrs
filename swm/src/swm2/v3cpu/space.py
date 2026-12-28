"""A learned space of operations of two inputs. In practice the learner sees very many random functions (sums of one to four ridges; none of the operations that worlds are examined with is singled out) and learns
coordinates for them: ``dec(a, b; z)``, z about standard normal. To invent an operation for a part of the world is then to find a point: a handful of numbers with a prior, not a hundred free weights, so a few
problems can be enough. The named operations of programs.py are no more than points of this space."""
import math
import os

import numpy as np
import torch

from . import invent as IN

SHAPES = (lambda t: t, torch.abs, torch.square, lambda t: torch.tanh(3 * t), torch.relu)
G = torch.stack(torch.meshgrid(torch.linspace(-2.2, 2.2, 7), torch.linspace(-2.2, 2.2, 7), indexing="ij"), -1).view(-1, 2)


def practice(B, x, g):
    """B random functions at the points x [n, 2] -> standardized values [B, n]"""
    J, n = 4, len(x)
    w, b = torch.randn(B, J, 2, generator=g), torch.randn(B, J, generator=g) * 0.7
    axis = torch.rand(B, J, generator=g) < 0.3                                              # some ridges look at one input only
    w = torch.where(axis[..., None], w * torch.nn.functional.one_hot(torch.randint(0, 2, (B, J), generator=g), 2) * 1.4, w)
    c = torch.randn(B, J, generator=g) * (torch.arange(J)[None] < torch.randint(1, J + 1, (B, 1), generator=g))
    t, k = torch.einsum("bjd,nd->bjn", w, x) + b[..., None], torch.randint(0, len(SHAPES), (B, J), generator=g)
    v = sum((k == i)[..., None] * f(t) for i, f in enumerate(SHAPES))
    return (c[..., None] * v).sum(1)


def shape(B, t, g, knots=9):
    """Random functions of one number: straight lines between random heights at places of their own, some of them jumping. t [B, n]"""
    at = (torch.rand(B, knots, generator=g) * 7 - 3.5).sort(1).values
    h = torch.randn(B, knots + 1, generator=g)
    i = torch.searchsorted(at, t.contiguous()).clamp(0, knots)                               # the piece every number falls into
    lo, hi = (i - 1).clamp(min=0), i.clamp(max=knots - 1)
    a, b = at.gather(1, lo), at.gather(1, hi)
    w = ((t - a) / (b - a).clamp(min=0.05)).clamp(0, 1)
    line = h.gather(1, lo) * (1 - w) + h.gather(1, hi) * w
    return torch.where(torch.rand(B, 1, generator=g) < 0.25, h.gather(1, i), line)


def rich(B, x, g):
    """A wider practice: sums of ridges as in ``practice``; ridges of any shape; two such functions with a ridge deciding which one counts (soft or sharp); products of two. Written without a look at any operation of the worlds"""
    n = len(x)

    def ridge():
        w = torch.randn(B, 2, generator=g)
        w = torch.where(torch.rand(B, 1, generator=g) < 0.3, w * torch.nn.functional.one_hot(torch.randint(0, 2, (B,), generator=g), 2) * 1.4, w)
        return w @ x.T + torch.randn(B, 1, generator=g) * 0.5

    def some():
        v = torch.where(torch.rand(B, 1, generator=g) < 0.5, practice(B, x, g), shape(B, ridge(), g))
        return (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-3)
    a, b, kind = some(), some(), torch.rand(B, 1, generator=g)
    far = ridge()
    split = torch.where(torch.rand(B, 1, generator=g) < 0.4, far * ridge(), far)              # the border may be a pair of lines
    gate = torch.sigmoid(split * torch.exp(torch.rand(B, 1, generator=g) * 3))
    v = torch.where(kind < 0.4, a, torch.where(kind < 0.55, a + b, torch.where(kind < 0.7, a * b, gate * a + (1 - gate) * b)))
    assert v.shape == (B, n)
    return v


PRACTICE = {"ridges": practice, "rich": rich}


class Space(torch.nn.Module):
    def __init__(self, d=10, width=96, waves=0):
        """``waves``: the decoder also sees the inputs through so many sines and cosines of fixed random directions; without them it cannot follow a function that turns more than once"""
        super().__init__()
        self.d, self.width, self.waves = d, width, waves
        self.register_buffer("turn", torch.randn(2, waves, generator=torch.Generator().manual_seed(1)) * 1.5)
        L, a = torch.nn.Linear, torch.nn.SiLU
        self.enc = torch.nn.Sequential(L(len(G), 128), a(), L(128, 128), a(), L(128, 2 * d))
        self.one, self.two = torch.nn.Sequential(L(2 + 2 * waves, width), a(), L(width, width)), torch.nn.Sequential(L(d, width), a(), L(width, width))
        self.out = torch.nn.Sequential(a(), L(width, width), a(), L(width, 1))

    def forward(self, x, z):
        """x [.., n, 2], z [.., d] -> [.., n]"""
        if self.waves:
            t = x @ self.turn
            x = torch.cat([x, torch.sin(t), torch.cos(t)], -1)
        p, q = self.one(x), self.two(z)[..., None, :]
        return self.out(p * (1 + q) + q)[..., 0]


def scaled(v, by):
    return (v - by.mean(1, keepdim=True)) / (by.std(1, keepdim=True) + 1e-3)


def train(seed=0, steps=6000, B=128, lr=2e-3, kl=2e-3, world="ridges", **cfg):
    torch.manual_seed(seed)
    s, g = Space(**cfg), torch.Generator().manual_seed(seed)
    o = torch.optim.Adam(s.parameters(), lr=lr)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * min(1, (i + 1) / 100) * (0.5 + 0.5 * math.cos(math.pi * i / steps)) + 1e-6
        x = torch.randn(48, 2, generator=g) * 1.1
        v = PRACTICE[world](B, torch.cat([G, x]), g)
        near = torch.exp(-(G ** 2).sum(1) / 2)                                               # where rows are, values matter
        m = (v[:, :len(G)] * near).sum(1, keepdim=True) / near.sum()
        v = (v - m) / (((v[:, :len(G)] - m) ** 2 * near).sum(1, keepdim=True) / near.sum() + 1e-6).sqrt()
        mu, ls = s.enc(v[:, :len(G)].clamp(-6, 6)).chunk(2, 1)
        z = mu + torch.randn_like(mu) * torch.exp(ls)
        e = ((s(x[None].expand(B, -1, -1), z) - v[:, len(G):].clamp(-6, 6)) ** 2).mean()
        l = e + kl * (0.5 * (mu ** 2 + torch.exp(2 * ls)) - ls - 0.5).sum(1).mean()
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0)
        o.step()
        if (i + 1) % 500 == 0:
            print(f"space {i + 1} squared error {float(e):.4f} spread of z {float(mu.detach().std()):.2f}", flush=True)
    return s.requires_grad_(False)


def save(s, name):
    from . import practice as PR
    torch.save({"d": s.d, "width": s.width, "waves": s.waves, "state": s.state_dict()}, PR.path(name))


def load(name):
    from . import practice as PR
    b = torch.load(PR.path(name), weights_only=True)
    s = Space(d=b["d"], width=b.get("width", 96), waves=b.get("waves", 0))
    s.load_state_dict({**b["state"], **({} if "turn" in b["state"] else {"turn": s.turn})})                       # spaces saved before there were waves
    return s.requires_grad_(False).eval()


class Point:
    """An operation of the space, usable like every other word"""

    def __init__(self, space, z):
        self.space, self.z = space, z

    def __call__(self, a, b=None):
        if b is None:
            return self.space(a, self.z.expand(*a.shape[:-2], -1))
        with torch.no_grad():
            return self.space(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32), self.z).double().numpy()


def _scores(space, z, origins, most=20000, two=True):
    """Log evidence for points z [S, d] and every origin -> [S, origins]: one quantity on an unknown pair of inputs, or (``two``) that one and a second made by the same operation from another pair, judged together"""
    out = []
    for o in origins:
        q = IN.both(o.pairs)
        x = o.columns(q)                                                                     # [pairs, problems, rows, 2]
        P, T, n, _ = x.shape
        g = []
        for zz in z.split(max(1, most // (P * T))):
            S = len(zz)
            v = space(x.flatten(0, 1)[None].expand(S, -1, -1, -1), zz[:, None].expand(-1, P * T, -1))
            e = IN.evidence(v.flatten(0, 1), o.y[None, None].expand(S, P, -1, -1).flatten(0, 2), o.k[None, None].expand(S, P, -1).flatten())
            e = e.view(S, P, T).sum(2)
            l = torch.logsumexp(e, 1) - math.log(P)
            if two:
                v = v.view(S, P, T, n)
                a = v[torch.arange(S), e.detach().argmax(1)]                                 # beside the best pair every other one
                both = torch.stack([a[:, None].expand(-1, P, -1, -1), v], -1)
                f = IN.evidence(both.flatten(0, 2), o.y[None, None].expand(S, P, -1, -1).flatten(0, 2), o.k[None, None].expand(S, P, -1).flatten()).view(S, P, T).sum(2)
                l = torch.logaddexp(l, torch.logsumexp(f, 1) - 2 * math.log(P)) - math.log(2)
            g.append(l)
        out.append(torch.cat(g))
    return torch.stack(out, 1)


@torch.enable_grad()                                                                         # also from within a rest, which keeps no gradients
def find(space, origins, seed=0, tries=64, best=3, steps=25, lr=0.1, rest=None, look=4, start=None, also=None, ask=None):
    """The most probable operation: many points of the prior, a gradient from the best ones (or from ``start``), and from the points ``also`` [n, d]. ``ask`` (propose.Asker): names further points for the rough look, from what a battery of probes explained on the last origins. ``rest`` [origins]: what known operations explain already -> (Point, log posterior in nats)"""
    z = torch.randn(tries, space.d, generator=torch.Generator().manual_seed(seed)) if start is None else start.clone()[None]
    rest = torch.full((len(origins),), -1e9) if rest is None else torch.as_tensor(rest, dtype=torch.float32)
    if start is None:
        if ask is not None:
            z = torch.cat([z] + [ask(o) for o in origins[-look:]])
        with torch.no_grad():
            s = torch.logaddexp(_scores(space, z, origins[-look:], two=False), rest[None, -look:]).sum(1)      # a rough look, one quantity only
        z = z[s.argsort(descending=True)[:best]].clone()
    if also is not None and len(also):
        z = torch.cat([z, also.detach().clone()])
    z.requires_grad_(True)
    o = torch.optim.Adam([z], lr=lr)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        l = torch.logaddexp(_scores(space, z, origins), rest[None]).sum(1) - 0.5 * (z ** 2).sum(1)
        o.zero_grad()
        (-l.sum()).backward()
        o.step()
    with torch.no_grad():
        l = torch.logaddexp(_scores(space, z, origins), rest[None]).sum(1) - 0.5 * (z ** 2).sum(1)
    i = int(l.argmax())
    return Point(space, z[i].detach().clone()), float(l[i])
