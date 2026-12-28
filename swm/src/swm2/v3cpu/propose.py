"""Learning where to look for an operation. A battery of probe operations is judged on the problems of an origin; how well each of them explains the answers is all the network sees, and it names operations that would explain them
better. The scores add up over problems and know neither the names of the classes nor the order of the rows. Practice: random functions and random laws (``simulate``), nothing of the worlds."""
import math

import torch

from . import invent as IN
from . import space as SP

C = 4


def laws(q, g):
    """q [B, T, n, 2]: two quantities of every row -> classes [B, T, n] by a random law for every problem, k [B, T]"""
    B, T, n, _ = q.shape
    w, b, a = torch.randn(B, T, 3, 2, generator=g), torch.randn(B, T, 3, 1, generator=g), torch.randn(B, T, 3, 1, generator=g)
    w = w * torch.exp(.7 * torch.randn(B, T, 1, 2, generator=g))                             # one of the two may count for little
    s = (a * torch.tanh(w @ q.transpose(2, 3) + b)).sum(2) + .05 * torch.randn(B, T, n, generator=g)
    k = torch.randint(2, C + 1, (B, T), generator=g)
    rank = s.argsort(2).argsort(2)
    y = (rank * k[..., None]) // n
    y = torch.where(torch.rand(B, T, n, generator=g) < .05, (torch.rand(B, T, n, generator=g) * k[..., None]).long(), y)
    return y, k


def battery(space, M=64, seed=11):
    return torch.randn(M, space.d, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def scores(space, probes, x, y, k, most=6000):
    """x [Q, n, 2], y [Q, n], k [Q] -> nats that every probe explains on every problem [Q, M]"""
    Q, M = len(x), len(probes)
    out = []
    for i in torch.arange(Q).split(max(1, most // M)):
        v = space(x[i][:, None].expand(-1, M, -1, -1), probes[None].expand(len(i), -1, -1))
        out.append(IN.evidence(v.flatten(0, 1), y[i][:, None].expand(-1, M, -1).flatten(0, 1), k[i][:, None].expand(-1, M).flatten()).view(len(i), M))
    return torch.cat(out)


def simulate(space, probes, B, T, g, n=32, look=256):
    """One batch of origins that share their inputs and differ in operation and laws -> scores [B, T, M], points [look, 2] and the true operation there [B, look]"""
    x = torch.randn(T * n, 2, generator=g) * (1 + .3 * torch.randn(1, 2, generator=g)).clamp(.5, 1.6)
    at = torch.randn(look, 2, generator=g) * 1.1
    v = SP.rich(B, torch.cat([x, at]), g)
    v = (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-3)
    q = torch.stack([v[:, :T * n].reshape(B, T, n), torch.randn(B, T, n, generator=g)], -1)
    y, k = laws(q, g)
    s = scores(space, probes, x.view(1, T, n, 2).expand(B, -1, -1, -1).flatten(0, 1), y.flatten(0, 1), k.flatten())
    return s.view(B, T, -1), at, v[:, T * n:]


class Proposer(torch.nn.Module):
    def __init__(self, d, M=64, J=8, width=256):
        super().__init__()
        self.d, self.M, self.J, self.width = d, M, J, width
        L, a = torch.nn.Linear, torch.nn.SiLU
        self.net = torch.nn.Sequential(L(2 * M + 2, width), a(), torch.nn.LayerNorm(width), L(width, width), a(), L(width, J * d))
        self.free = torch.nn.Parameter(torch.randn(J, d) * .3)                                # what it says without having seen anything

    def forward(self, s, T):
        """s [.., M] summed over T problems -> [.., J, d]"""
        T = torch.as_tensor(T, dtype=s.dtype).expand(s.shape[:-1])[..., None]
        top = s.max(-1, keepdim=True).values
        f = torch.cat([s / 10, torch.softmax(s / 2, -1) * 8, top / 20, torch.log(T + 1)], -1)
        return self.free + self.net(f).view(*s.shape[:-1], self.J, self.d)


def agreement(space, z, at, v):
    """Squared correlation of proposed operations z [B, J, d] with the true ones v [B, look]: a sign, a shift and a scale do not count -> [B, J]"""
    B, J, _ = z.shape
    a = space(at[None, None].expand(B, J, -1, -1), z)
    a, v = a - a.mean(2, keepdim=True), (v - v.mean(1, keepdim=True))[:, None]
    return (a * v).sum(2) ** 2 / ((a ** 2).sum(2) * (v ** 2).sum(2) + 1e-6)


def loss(space, z, at, v):
    c = agreement(space, z, at, v)
    return (1 - c.max(1).values).mean() + .05 * (1 - c).mean() + 2e-3 * (z ** 2).sum(2).mean()


def train(space, data, seed=0, steps=6000, B=8, lr=1e-3, blind=False, **cfg):
    """``data``: list of batches of ``simulate``. Every step sees each origin through some of its problems, one to all. ``blind``: only what it says without having seen anything learns"""
    torch.manual_seed(seed)
    P, g = Proposer(space.d, data[0][0].shape[2], **cfg), torch.Generator().manual_seed(seed)
    o = torch.optim.AdamW([P.free] if blind else P.parameters(), lr=lr, weight_decay=1e-3)
    for i in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * min(1, (i + 1) / 100) * (.5 + .5 * math.cos(math.pi * i / steps)) + 1e-6
        s, at, v = data[int(torch.randint(len(data), (1,), generator=g))]
        j = torch.randperm(len(s), generator=g)[:32]
        T = int(torch.randint(1, s.shape[1] + 1, (1,), generator=g))
        t = torch.randperm(s.shape[1], generator=g)[:T]
        z = P.free.expand(len(j), -1, -1) if blind else P(s[j][:, t].sum(1), T)
        w = torch.randperm(len(at), generator=g)[:96]
        l = loss(space, z, at[w], v[j][:, w])
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(P.parameters(), 1.0)
        o.step()
    return P.requires_grad_(False)


@torch.no_grad()
def judge(P, space, data, T, blind=False, dealt=False):
    """Mean agreement of the best of its proposals with the truth on origins it has not practised"""
    out = []
    for s, at, v in data:
        q = s[:, :T].sum(1)
        q = q.roll(1, 0) if dealt else q                                                     # the scores of another origin
        out.append(agreement(space, P.free.expand(len(s), -1, -1) if blind else P(q, min(T, s.shape[1])), at, v).max(1).values)
    return float(torch.cat(out).mean())


class Asker:
    """The proposer at work on an origin of the learner: probes on every candidate pair of inputs, proposals for the ``pairs`` most promising ones. ``mode``: "own"; "free": the same number of points without having seen
    anything (a learned prior); "dealt": probes judged on answers dealt anew within every problem"""
    def __init__(self, space, net, pairs=8, mode="own", seed=0):
        self.space, self.net, self.pairs, self.mode, self.probes, self.g = space, net, pairs, mode, battery(space, net.M), torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def __call__(self, o):
        q = IN.both(o.pairs)
        x = o.columns(q)                                                                     # [pairs, problems, rows, 2]
        P, T, n, _ = x.shape
        if self.mode == "free":
            return (self.net.free[None] + .3 * torch.randn(self.pairs, *self.net.free.shape, generator=self.g)).flatten(0, 1)
        y = o.y if self.mode != "dealt" else torch.stack([v[torch.randperm(n, generator=self.g)] for v in o.y])
        s = scores(self.space, self.probes, x.flatten(0, 1), y[None].expand(P, -1, -1).flatten(0, 1), o.k[None].expand(P, -1).flatten()).view(P, T, -1).sum(1)
        i = s.max(1).values.topk(min(self.pairs, P)).indices
        return self.net(s[i], T).flatten(0, 1)


def save(P, name, **info):
    from . import practice as PR
    torch.save({"d": P.d, "M": P.M, "J": P.J, "width": P.width, "state": P.state_dict(), "info": info}, PR.path(name))


def load(name):
    from . import practice as PR
    b = torch.load(PR.path(name), weights_only=True)
    P = Proposer(b["d"], b["M"], b["J"], b["width"])
    P.load_state_dict(b["state"])
    return P.requires_grad_(False).eval()
