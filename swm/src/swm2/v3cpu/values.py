"""Whole computations as memories (DESIGN_FORMULAS.md). From one problem with many labels the learner finds the one number the classes are cut from (``find``): a small net of the columns that matter, with a readout linear in that number, so the
number is known up to a monotone change and is stored by its rank. In later problems with few labels every stored computation is tried on the columns (``Memory.recall``): which one, on which columns, and how much of the answer a smooth remainder
of the same columns must add, all under one exact evidence. Nothing is said about where a problem comes from or whether anything returns"""
import itertools

import numpy as np
import torch

from . import exactread as XR, sharpen as SH

REST = (0., .1, .4)                                                                          # weight of the smooth remainder beside the recalled number
GRID = 2048


class Value(torch.nn.Module):
    """Columns [.., m] in units of the rows seen -> one number, by rank as a normal score"""

    def __init__(self, m, seed=0, width=48):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.m = m
        w = lambda a, b, s: torch.nn.Parameter(torch.randn(a, b, generator=g) * s)
        self.A, self.a, self.B, self.b, self.c = w(m, width, 1 / m ** .5), w(1, width, 1.), w(width, width, 1 / width ** .5), w(1, width, .5), w(width, 1, 1 / width ** .5)
        self.register_buffer("order", torch.zeros(0))

    def raw(self, x):
        return (torch.tanh(torch.tanh(x @ self.A + self.a) @ self.B + self.b) @ self.c)[..., 0]

    @torch.no_grad()
    def settle(self, X):
        """Its values on rows it was made from: later numbers are told by their rank among them"""
        v = self.raw(X)
        self.order = torch.quantile(v, torch.linspace(0, 1, 257)).contiguous()
        return self

    @torch.no_grad()
    def forward(self, x):
        v = self.raw(x)
        i = torch.searchsorted(self.order, v.contiguous()).clamp(1, 256)
        lo, hi = self.order[i - 1], self.order[i]
        u = (i - 1 + ((v - lo) / (hi - lo + 1e-9)).clamp(0, 1)) / 256
        return torch.special.ndtri(u.clamp(.004, .996))


def fit(X, y, k, seed=0, steps=1200, lr=.01, held=.2, check=50, decay=1e-3):
    """One number for the classes; the state with the least loss on held-out rows -> Value, that loss, its loss per held row"""
    X, y, r = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(np.asarray(y)).long(), np.random.default_rng(seed)
    o = torch.as_tensor(r.permutation(len(y)))
    t, v = o[int(held * len(y)):], o[:int(held * len(y))]
    net, g = Value(X.shape[1], seed), torch.Generator().manual_seed(seed + 1)
    s, b = torch.nn.Parameter(torch.randn(k, generator=g)), torch.nn.Parameter(torch.zeros(k))
    P = [net.A, net.a, net.B, net.b, net.c]
    opt = torch.optim.AdamW([{"params": P, "weight_decay": decay * 10}, {"params": [s, b], "weight_decay": 0.}], lr=lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    best, keep = float("inf"), None
    for i in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net.raw(X[t])[:, None] * s + b, y[t]).backward()
        opt.step()
        plan.step()
        if i % check == check - 1:
            with torch.no_grad():
                l = float(torch.nn.functional.cross_entropy(net.raw(X[v])[:, None] * s + b, y[v]))
            if l < best:
                best, keep = l, [p.detach().clone() for p in (*P, s, b)]
    with torch.no_grad():
        for p, q in zip((*P, s, b), keep):
            p.copy_(q)
        each = lambda Z: torch.nn.functional.cross_entropy(net.raw(Z)[:, None] * s + b, y[v], reduction="none")
        base, cost = each(X[v]), []
        for j in range(X.shape[1]):                                                          # what a column is worth: held-out loss when its rows are mixed up
            Z = X[v].repeat(4, 1)
            Z[:, j] = Z[torch.randperm(len(Z), generator=g), j]
            cost.append((torch.stack([each(z) for z in Z.split(len(v))]).mean(0) - base).numpy())
    net.settle(X)
    net.readout = (s.detach(), b.detach())
    return net, best, np.array(cost)


def find(X, y, k, seeds=2, least=.01):
    """One rich problem -> (Value, its columns in order, held-out loss) of the columns that matter"""
    net, l, cost = fit(X, y, k, 0)
    m, e = cost.mean(1), cost.std(1) / cost.shape[1] ** .5
    at = [j for j in np.argsort(-m) if m[j] > max(least, 2 * e[j])][:9] or [int(np.argmax(m))]
    tries = [fit(X[:, at], y, k, s) for s in range(1, seeds + 1)]
    net, l, cost = min(tries, key=lambda q: q[1])
    return net, at, l


def evidence(V, S, y, k, chunk=96):
    """V [H, n] recalled numbers, S [H, n, m] their columns -> log evidence [H, rests]; the remainder is a smooth function of the same columns"""
    n = len(y)
    y = torch.as_tensor(np.asarray(y)).long()
    base = (torch.bincount(y, minlength=k) + 1.) / (n + k)
    Y, out, I = torch.nn.functional.one_hot(y, k).float() - base, [], torch.tensor(XR.NOISES)[:, None, None] * torch.eye(n)
    for v, s in zip(V.split(chunk), S.split(chunk)):
        q, r = (v[:, :, None] - v[:, None]) ** 2, torch.exp(-torch.cdist(s, s) ** 2 / (2 * s.shape[-1]))
        l = []
        for t in REST:
            K = torch.stack([(1 - t) * torch.exp(-q / (2 * w * w)) + t * r for w in XR.WIDTHS], 1)[:, :, None] + I
            c = torch.linalg.cholesky(K)
            b = torch.linalg.solve_triangular(c, Y.expand(*c.shape[:3], -1, -1), upper=False)
            fit = (b ** 2).sum((-1, -2)).clamp(min=1e-6)
            l.append((-.5 * (k - 1) * (2 * c.diagonal(dim1=-1, dim2=-2).log().sum(-1) + n * (fit / (n * (k - 1))).log())).flatten(1).logsumexp(1))
        out.append(torch.stack(l, 1))
    return torch.cat(out)


def tell(v, s, t, y, k, a, b):
    """Classes of new rows (numbers a, columns b) from labelled ones, widths and noises weighed by their evidence -> [rows, k]"""
    n = len(y)
    y = torch.as_tensor(np.asarray(y)).long()
    base = (torch.bincount(y, minlength=k) + 1.) / (n + k)
    Y, L, P = torch.nn.functional.one_hot(y, k).float() - base, [], []
    kern = lambda p, x, q, z, w: (1 - t) * torch.exp(-(p[:, None] - q[None]) ** 2 / (2 * w * w)) + t * torch.exp(-torch.cdist(x, z) ** 2 / (2 * x.shape[-1]))
    for w in XR.WIDTHS:
        K, Q = kern(v, s, v, s, w), kern(a, b, v, s, w)
        for e in XR.NOISES:
            c = torch.linalg.cholesky(K + e * torch.eye(n))
            z = torch.cholesky_solve(Y, c)
            L.append(-.5 * (k - 1) * (2 * c.diagonal().log().sum() + n * ((z * Y).sum().clamp(min=1e-6) / (n * (k - 1))).log()))
            P.append(Q @ z + base)
    p = (torch.softmax(torch.stack(L), 0)[:, None, None] * torch.stack(P)).sum(0).clamp(min=.01)
    return (p / p.sum(1, keepdim=True)).numpy()


class Memory:
    """Stored computations; ``add`` one, ``recall`` them on a new problem"""

    def __init__(self, full=400, start=48, sweeps=3, keep=6):
        self.items, self.full, self.start, self.sweeps, self.keep = {}, full, start, sweeps, keep

    def add(self, name, f, m):
        """f: columns [.., m] in units of the rows seen -> number"""
        self.items[name] = (f, m)

    def places(self, f, m, X, y, k, r):
        """Columns for the inputs of f: all ways when few, else ascent from chance starts -> {columns: evidence by remainder}, number of ways"""
        d, X = X.shape[1], torch.as_tensor(X, dtype=torch.float32)

        def ev(A):
            S = X[:, torch.as_tensor(np.array(A))].transpose(0, 1)
            return dict(zip(A, evidence(torch.nan_to_num(f(S)), S, y, k).numpy()))
        ways = int(np.prod(np.arange(d, d - m, -1)))
        if ways <= self.full:
            return ev(list(itertools.permutations(range(d), m))), ways
        got = ev(list(dict.fromkeys(tuple(int(j) for j in r.permutation(d)[:m]) for _ in range(self.start))))
        for s in range(self.sweeps * m):
            new, j = [], s % m
            for a in sorted(got, key=lambda a: -got[a].max())[:self.keep]:
                for q in range(d):
                    b = list(a)
                    if q in a:
                        b[a.index(q)] = a[j]
                    b[j] = q
                    new.append(tuple(b))
            new = [b for b in dict.fromkeys(new) if b not in got]
            if new:
                got.update(ev(new))
        return got, ways

    def recall(self, X, y, k, seed=0, top=30, skip=()):
        """-> hypotheses [(log weight, item, columns, remainder)], best first; ``skip`` names not to be used"""
        r, H = np.random.default_rng(seed), []
        for name, (f, m) in self.items.items():
            if m > X.shape[1] or name in skip:
                continue
            got, ways = self.places(f, m, X, y, k, r)
            for a in sorted(got, key=lambda a: -got[a].max())[:top]:
                H += [(float(v) - np.log(ways), name, a, t) for t, v in zip(REST, got[a])]
        return sorted(H, key=lambda h: -h[0])[:top]

    def answer(self, H, X, y, k, A, most=8, least=.02):
        """Forecast at rows A of the hypotheses by weight"""
        l = np.array([h[0] for h in H])
        w, P = np.exp(l - l.max()), 0
        w = w / w.sum()
        X, A = (torch.as_tensor(q, dtype=torch.float32) for q in (X, A))
        for a, (_, name, c, t) in list(zip(w, H))[:most]:
            if a > least or a == w[0]:
                f, c = self.items[name][0], list(c)
                P = P + a * tell(torch.nan_to_num(f(X[:, c])), X[:, c], t, y, k, torch.nan_to_num(f(A[:, c])), A[:, c])
        return P / P.sum(1, keepdims=True)
