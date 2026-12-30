"""Abstraction from one's own discoveries (DESIGN_SCALES.md): a stored computation is a whole and fits only problems with the same inputs. Many of them are sums once every input is put on the right scale. ``split`` asks a stored computation whether it is one and
which scales it needs, ``Language`` counts over all of them which scales, weights and lengths occur, and ``Sums`` looks for a new sum of any length in a new problem by the exact chance of its labels (``readers.Heard``).
That the form is a sum under one reading is built in; which scales there are, how often they are used, with which weight and how many inputs go together is learned"""
import math

import numpy as np
import torch

from . import readers as RE

KNOTS = torch.linspace(-1.9, 1.9, 17)                                                        # a scale is a line of 17 points over a column in units of its rows
WEIGHTS = (1., -1., 2., -2., .5, -.5)
MOST = 7


def curve(points, u):
    """points [.., 17] of one scale each, u [..]: linear between the points, on at the ends"""
    x = ((u - KNOTS[0]) / (KNOTS[1] - KNOTS[0])).clamp(-1, 17)
    i = x.floor().long().clamp(0, 15)
    lo = torch.gather(points.expand(*u.shape[:-1], 17), -1, i)
    hi = torch.gather(points.expand(*u.shape[:-1], 17), -1, i + 1)
    return lo + (hi - lo) * (x - i)


def unit(points):
    """Mean 0, deviation 1 for a column spread evenly, rising on the whole -> points, deviation with sign"""
    u = torch.linspace(-1.732, 1.732, 801)
    v = curve(points, u.expand(*points.shape[:-1], 801))
    s = v.std(-1, keepdim=True) * torch.sign((v * u).mean(-1, keepdim=True))
    return (points - v.mean(-1, keepdim=True)) / s, s[..., 0]


def split(f, m, rows=1536, steps=500, seed=0):
    """Is the computation f of m inputs a sum on some scales, read in any way? -> share of its spread that is told on fresh rows, scales [m, 17] in units, weights [m] (the largest is 1)"""
    g = torch.Generator().manual_seed(seed)
    X = (torch.rand(rows + 1024, m, generator=g) * 2 - 1) * 1.732
    with torch.no_grad():
        y = torch.nan_to_num(f(X))
        y = (y - y.mean()) / y.std()
        slope = (X[:rows] * y[:rows, None]).mean(0)
    P = (slope[:, None] * KNOTS).clone().requires_grad_(True)                                # starts as the straight fit
    G = [(torch.randn(a, b, generator=g) * s).requires_grad_(True) for a, b, s in ((1, 24, 1.), (1, 24, 1.), (24, 1, .2))]
    line = torch.tensor([1., 0.], requires_grad=True)

    def out(x):
        v = curve(P, x.T).sum(0)[:, None]
        return (torch.tanh(v @ G[0] + G[1]) @ G[2])[:, 0] + line[0] * v[:, 0] + line[1]
    opt = torch.optim.Adam([P, *G, line], lr=.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, .03, total_steps=steps)
    for _ in range(steps):
        b = torch.randint(rows, (384,), generator=g)
        opt.zero_grad()
        (((out(X[b]) - y[b]) ** 2).mean() + 1e-3 * ((P[:, 2:] - 2 * P[:, 1:-1] + P[:, :-2]) ** 2).sum()).backward()
        opt.step()
        plan.step()
    with torch.no_grad():
        told = 1 - float(((out(X[rows:]) - y[rows:]) ** 2).mean() / y[rows:].var())
        p, w = unit(P.detach())
    return told, p, w / w[w.abs().argmax()]


class Language:
    """Scales [K, 17] and what is usual: log chance of a scale, of a weight beside the first term, of the number of terms"""

    def __init__(self, scales, use=None, weight=None, length=None):
        n = lambda c, m: torch.log(torch.as_tensor(np.ones(m) if c is None else np.asarray(c, float) + 1.).float() / (m if c is None else float(np.sum(c)) + m))
        self.scales, self.use, self.weight, self.length = scales, n(use, len(scales)), n(weight, len(WEIGHTS)), n(length, MOST)

    @classmethod
    def learned(cls, splits, kinds=3, least=.95, seed=0):
        """splits: what ``split`` said of every stored computation. Scales: centres of the shapes met (k-means, every computation has one voice), then counts"""
        S = [(p, w) for told, p, w in splits if told > least]
        if not S:
            return plain()
        Q, v, use = torch.cat([p[w.abs() > .1] for p, w in S]), torch.cat([torch.full((int((w.abs() > .1).sum()),), 1 / max(int((w.abs() > .1).sum()), 1)) for _, w in S]), None
        g = torch.Generator().manual_seed(seed)
        best = None
        for _ in range(8):
            C = Q[torch.multinomial(v, min(kinds, len(Q)), generator=g)]
            for _ in range(30):
                near = torch.cdist(Q[:, 1:-1], C[:, 1:-1]).argmin(1)
                C = torch.stack([(Q[near == i] * v[near == i, None]).sum(0) / v[near == i].sum() if (near == i).any() else C[i] for i in range(len(C))])
            cost = float((torch.cdist(Q[:, 1:-1], C[:, 1:-1]).min(1).values ** 2 * v).sum())
            if best is None or cost < best[0]:
                best = cost, C, torch.stack([v[near == i].sum() for i in range(len(C))])
        _, C, use = best
        weight, length = np.zeros(len(WEIGHTS)), np.zeros(MOST)
        W = torch.tensor(WEIGHTS)
        for p, w in S:
            w = w[w.abs() > .1]
            length[min(len(w), MOST) - 1] += 1
            for i in range(len(w)):                                                          # any term may be the first
                for j in range(len(w)):
                    if i != j:
                        r = w[j] / w[i]
                        weight[int(((r.abs().log2() - W.abs().log2()).abs() + 9 * (torch.sign(r) != torch.sign(W))).argmin())] += 1 / (len(w) * (len(w) - 1))
        return cls(unit(C)[0], use.numpy(), weight, length)


def plain():
    """The form alone: columns as they are, everything equally usual"""
    return Language(unit(KNOTS[None] * 1.)[0])


def person():
    """Four scales a person would write down (inputs back in their range)"""
    x = (3 + 2 / 3 ** .5 * KNOTS).clamp(.5, 5.7)
    return Language(unit(torch.stack([torch.log(x), x, x ** 2, -1 / x]))[0])


def language(items):
    """What a memory {name: (computation, inputs)} says about scales; every computation is taken apart once"""
    out = []
    for f, m in items.values():
        if getattr(f, "apart", None) is None:
            f.apart = split(f, m)
        out.append(f.apart)
    return Language.learned(out)


class Sums:
    """Sums of terms (column, scale, weight), the first with weight 1; no column twice. Search: all sums of one term, then the best ``keep`` with every further term"""

    def __init__(self, lang, X, y, k, blur=None, keep=12, most=6):
        self.lang, self.X, self.heard, self.keep, self.most, self.d = lang, torch.as_tensor(X, dtype=torch.float32), RE.Heard(y, k, blur), keep, min(most, X.shape[1]), X.shape[1]

    def terms(self, X):
        """Every column on every scale [d, K, rows]"""
        return curve(self.lang.scales[None, :, :], torch.as_tensor(X, dtype=torch.float32).T[:, None].expand(-1, len(self.lang.scales), -1))

    def number(self, T, H):
        """T: ``terms`` of rows, H: sums -> [H, rows] with the spread of one term"""
        return torch.stack([sum(w * T[c, a] for c, a, w in h) / math.sqrt(sum(w * w for *_, w in h)) for h in H])

    def price(self, h):
        """Log chance of this sum before any label: length, columns, scales, weights; all orders that give the same sum are counted once each with their own first term"""
        L, t = self.lang, len(h)
        columns = -math.log(math.comb(self.d, t))
        ways = []
        for i in range(t):
            r = [h[j][2] / h[i][2] for j in range(t) if j != i]
            ways.append(sum(float(L.weight[WEIGHTS.index(q)]) if q in WEIGHTS else -math.inf for q in r))
        first = max(ways) + math.log(sum(math.exp(q - max(ways)) for q in ways)) - math.log(t) if max(ways) > -math.inf else -math.inf
        return float(L.length[t - 1]) + columns + sum(float(L.use[a]) for _, a, _ in h) + first

    def search(self, start=()):
        """-> [(log chance with the price, sum)], best first. ``start``: sums found with fewer labels"""
        T, K, got = self.terms(self.X), len(self.lang.scales), {}

        def look(B):
            B = [h for h in dict.fromkeys(B) if h not in got]
            if B:
                got.update({h: float(l) + self.price(h) for h, l in zip(B, self.heard.evidence(self.number(T, B)))})
        look([*start, *(((c, a, 1.),) for c in range(self.d) for a in range(K))])
        front = sorted(got, key=lambda h: -got[h])[:self.keep]
        for _ in range(1, self.most):
            new = []
            for h in front:
                if len(h) >= self.most:
                    continue
                used = {c for c, *_ in h}
                new += [tuple(sorted((*h, (c, a, w)))) for c in range(self.d) if c not in used for a in range(K) for w in WEIGHTS]
            if not new:
                break
            look(new)
            front = sorted((h for h in dict.fromkeys(new)), key=lambda h: -got[h])[:self.keep]
        return sorted(((v, h) for h, v in got.items() if v > -math.inf), key=lambda q: -q[0])

    def tell(self, H, A, most=24):
        """Sums [(log, sum)] -> weights, forecasts at rows A [H, rows, k]"""
        T, Q = self.terms(self.X), self.terms(A)
        H = H[:most]
        w = np.exp([v - H[0][0] for v, _ in H])
        P = [self.heard.tell(self.number(T, [h])[0], self.number(Q, [h])[0])[0].numpy() for _, h in H]
        return w / w.sum(), np.stack(P)
