"""Operations found once and kept (results/swm3/v3cpu/DESIGN_PLANES.md, act two). An operation joins two inner parts into one number: J(p, q) = sum over r of a_r(p) b_r(q), curves a_r, b_r free. It is fitted to the labels of the problem in which a free function on a plane
(planes.py) explained what no sum could, and from then on offered to every later problem as a thing with nothing free: the later problem has only to find its parts.
The parts are read as plain sums, not in units of their spread: a part of three factors is wider than one of two, the operation is the same. That an operation is a short sum of products of curves is built in; which, is learned"""
import math

import numpy as np
import torch

from . import direct as DI, planes as PL

ENDS, KNOTS, RANK = 6., 25, 2
AT = torch.linspace(-ENDS, ENDS, KNOTS, dtype=torch.float64)


def curve(c, x):
    """Values at the knots c [.., knots] -> at x, a line between knots and beyond the ends"""
    h = float(AT[1] - AT[0])
    i = ((x - AT[0]) / h).detach().floor().long().clamp(0, KNOTS - 2)
    w = (x - AT[0]) / h - i
    return c[..., i] * (1 - w) + c[..., i + 1] * w


class Join:
    """a, b [rank, knots]"""

    def __init__(self, a, b, use=1., name=""):
        self.a, self.b, self.use, self.name = a.double(), b.double(), use, name

    def __call__(self, p, q):
        return sum(curve(self.a[r], p) * curve(self.b[r], q) for r in range(len(self.a)))


def ranks(v, n):
    """Places of the first n among the ranks of the others"""
    o = v[..., n:].sort(-1).values
    return torch.special.ndtri((torch.searchsorted(o, v[..., :n].contiguous()).double() + .5) / (o.shape[-1] + 1))


def fit(P, heards, steps=300, rate=.05, smooth=.3, starts=4, seed=0, begin=None):
    """One operation for the parts of one or several problems. P: [(p, q)] raw sums, labelled rows first; heards: their labels -> Join, log chance a label. Uphill on the exact chance; units of the number from all rows, softly by its spread"""
    best, g = (-1e9, None), torch.Generator().manual_seed(seed)
    n = sum(len(h.y) for h in heards)
    for s in range(1 if begin else starts):
        if begin:
            a, b = begin.a.clone(), begin.b.clone()
        else:                                                                                # lines and level curves with some noise
            x = AT / 2
            mix = torch.randn(4, RANK, 1, generator=g, dtype=torch.float64)
            a, b = mix[0] + mix[1] * x, mix[2] + mix[3] * x
        a, b = a.requires_grad_(True), b.requires_grad_(True)
        opt = torch.optim.Adam([a, b], lr=rate)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps)
        for _ in range(steps):
            opt.zero_grad()
            J, up = Join(a, b), 0.
            for (p, q), h in zip(P, heards):
                v = J(p, q)
                up = up + DI.chance(h, ((v - v.mean()) / v.std().clamp(min=1e-6))[:len(h.y)])
            bow = sum(((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).sum() for c in (a, b))
            (-(up - smooth * 10 * bow) / n).backward()
            opt.step()
            plan.step()
        if float(up) > best[0]:
            best = float(up), Join(a.detach(), b.detach())
    return best[1], best[0] / n


class Search(PL.Planes):
    """The search of ``planes.py`` with operations that are held already. Every way to hand the parts over counts as a hypothesis of its own (which first, either sign). Evidence: the exact chance of the labels, after a quick look at how often the class changes along the number"""

    def __init__(self, T, y, k, joins, heard, close=300, **kw):
        super().__init__(T, y, k, **kw)
        total = sum(j.use for j in joins)
        self.joins, self.heard, self.close, self.way = joins, heard, close, {}
        self.usual = [math.log(j.use / total / 8) for j in joins]
        self.how = [(j, s, a, b) for j in range(len(joins)) for s in (0, 1) for a in (1., -1.) for b in (1., -1.)]

    def raw(self, p, T):
        return sum(w * T[c, a] for c, a, w in p) if p else torch.zeros(T.shape[-1], dtype=torch.float64)

    def read(self, P, Q, way):
        j, s, a, b = self.how[way]
        return self.joins[j](b * Q, a * P) if s else self.joins[j](a * P, b * Q)

    def value(self, h, way, T=None):
        """A plane read by one operation -> places at the labelled rows, or at the rows of T [columns, scales, rows]"""
        T = self.T[..., :self.n] if T is None else torch.as_tensor(T).double()
        T = torch.cat([T, self.T[..., self.n:]], -1)
        return ranks(self.read(self.raw(h[0], T), self.raw(h[1], T), way), T.shape[-1] - (self.T.shape[-1] - self.n))

    def look(self, H, got, chunk=256):
        H = [h for h in dict.fromkeys(H) if h not in got]
        if not H:
            return
        price, V = torch.tensor([self.price(h) for h in H], dtype=torch.float64), []
        for i in range(0, len(H), chunk):
            P, Q = (torch.stack([self.raw(e[j], self.T) for e in H[i:i + chunk]]) for j in (0, 1))
            V.append(torch.stack([ranks(self.read(P, Q, w), self.n) for w in range(len(self.how))], 1))
        V = torch.cat(V)                                                                     # [planes, ways, n]
        y = self.heard.y[V.argsort(-1)]
        quick = price[:, None] - 1.3 * (y[..., 1:] != y[..., :-1]).sum(-1) + torch.tensor([self.usual[w[0]] for w in self.how], dtype=torch.float64)
        i = quick.flatten().topk(min(self.close, quick.numel())).indices
        h, w = i // len(self.how), i % len(self.how)
        v = self.heard.evidence(V[h, w]).double() + price[h] + torch.tensor([self.usual[self.how[x][0]] for x in w.tolist()], dtype=torch.float64)
        for a, b, x in zip(h.tolist(), w.tolist(), v.tolist()):
            if H[a] not in got or x > got[H[a]]:
                got[H[a]], self.way[H[a]] = x, b
        for e in H:
            got.setdefault(e, -1e9)                                                          # looked at and passed over
        self.tried += quick.numel()

    def forecasts(self, H, A, most=16):
        """-> chances at the asked rows A [columns, scales, rows], log evidence of the hypotheses kept"""
        H = [e for e in H[:most] if e[0] > H[0][0] - 12]
        w = torch.softmax(torch.tensor([v for v, _ in H], dtype=torch.float64), 0)
        P = sum(float(q) * self.heard.tell(self.value(h, self.way[h]), self.value(h, self.way[h], A))[0].double() for q, (_, h) in zip(w, H))
        return P.numpy(), float(torch.logsumexp(torch.tensor([v for v, _ in H], dtype=torch.float64), 0))


def alike(f, g, rows=512, seed=7):
    """Do two operations order rows alike, up to which part comes first, the sign of a part and the direction? Largest rank likeness, on parts of ordinary spread"""
    r = np.random.default_rng(seed)
    p, q = (torch.tensor(r.normal(0, 1.4, rows)) for _ in range(2))
    z = lambda v: (lambda x: (x - x.mean()) / x.std())(v.argsort().argsort().double())
    u = z(f(p, q))
    return max(abs(float((u * z(g(*((b * q, a * p) if s else (a * p, b * q))))).mean())) for s in (0, 1) for a in (1., -1.) for b in (1., -1.))
