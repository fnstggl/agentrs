"""Paying for an observation of one's own design (DESIGN_INQUIRY.md): the learner may ask for the label of a row it puts together from two rows it has seen, some columns from the one and the rest from the other.
``Host`` answers any row by the law of a full problem (``lives.made``), at the price of a label, with fresh noise. ``Relevance`` is a belief about WHICH columns matter and nothing else: no operation, no readout, no experience;
every set of two to four columns is a hypothesis with a smooth function of those columns, weighed by the exact evidence of the labels (Gaussian regression on the classes), a few widths and noises summed out.
The next row is the one whose answer says most about the set (``ask``)"""
import itertools

import numpy as np
import torch

from ..investigation import episodes as E, sources as S
from . import lives as LI

WIDTHS, NOISES = (.5, 1., 2.), (.03, .2, 1.)


class Host:
    """A full problem whose law answers any row. Rows 0 .. n-1 natural and free to look at (inputs only); labels cost one each; ``asked`` for the judge only"""

    def __init__(self, key, op, fams, n=1536):
        name = "inquiry " + " ".join(map(str, key))
        LI.UNKNOWN[name] = op
        dom = LI.made(key, fams, 1, True, (name,))
        self.dom, self.k, self.op, r = dom, int(dom["k"]), op, S.rng("v3 inquiry", *key)
        self.places = [tuple(p[1:]) for p in dom["made"]]
        for _ in range(200):
            X = r.normal(0, 1, (n + E.REF, dom["d"]))
            Z = self.quantities(X)
            self.m, self.s = Z[n:].mean(0), Z[n:].std(0) + 1e-9
            self.state = r.bit_generator.state
            s = E._score(dom["fam"], r, (Z - self.m) / self.s)
            self.a, self.b, self.noise = s[n:].mean(), s[n:].std() + 1e-9, float(r.choice([0, .1, .3]))
            self.cuts, self.names = None, r.permutation(self.k)
            t = self.score(X)
            self.cuts = np.quantile(t[n:] + self.noise * r.normal(0, 1, E.REF), np.linspace(0, 1, self.k + 1)[1:-1])
            self.fresh = np.random.default_rng(r.integers(2 ** 31))
            y = self.label(t[:n], np.random.default_rng(r.integers(2 ** 31)))
            if np.bincount(y[:1024], minlength=self.k).max() <= .86 * 1024 and len(np.unique(y[:8])) >= 2:
                break
        else:
            raise RuntimeError(dom["fam"])
        del LI.UNKNOWN[name]
        self.raw, self.y, self.bill = (X[:n] + dom["zero"]) * dom["unit"], y, 0

    def quantities(self, X):
        return np.stack([self.op(X[:, a], X[:, b]) for a, b in self.places], 1)

    def score(self, X):
        r = np.random.Generator(type(np.random.default_rng().bit_generator)())
        r.bit_generator.state = self.state
        return (E._score(self.dom["fam"], r, (self.quantities(X) - self.m) / self.s) - self.a) / self.b

    def label(self, t, r):
        return self.names[np.searchsorted(self.cuts, t + self.noise * r.normal(0, 1, len(t)))]

    def answer(self, rows):
        """rows in the inputs' own units -> labels, each paid"""
        self.bill += len(rows)
        return self.label(self.score(np.asarray(rows) / self.dom["unit"] - self.dom["zero"]), self.fresh)

    def true(self):
        return frozenset(c for p in self.places for c in p)


def sets(d):
    """Every set of columns two pairs can touch, with the chance it has when both pairs are drawn at random -> [H, d] 0/1, log prior"""
    n = {}
    P = list(itertools.combinations(range(d), 2))
    for p, q in itertools.product(P, P):
        s = tuple(sorted(set(p) | set(q)))
        n[s] = n.get(s, 0) + 1
    A = np.zeros((len(n), d), np.float32)
    for i, s in enumerate(n):
        A[i, list(s)] = 1
    v = np.array(list(n.values()), float)
    return torch.tensor(A), torch.tensor(np.log(v / v.sum()), dtype=torch.float32)


class Relevance:
    def __init__(self, d, k, top=48):
        (self.A, self.prior), self.k, self.top = sets(d), k, top

    def gram(self, X, V, A):
        D = (X.T[:, :, None] - V.T[:, None]) ** 2                                            # [d, n, m]
        q = torch.einsum("hc,cnm->hnm", A, D)
        return torch.stack([torch.exp(-q / (2 * w * w)) for w in WIDTHS], 1)                  # [H, widths, n, m]

    def hear(self, X, y):
        """X [n, d] in units of the rows seen, y [n] -> log weight of every set; the parts the forecasts need"""
        X, n = torch.as_tensor(X, dtype=torch.float32), len(y)
        self.X, self.base = X, (torch.bincount(torch.as_tensor(y), minlength=self.k) + 1.) / (n + self.k)
        Y = torch.nn.functional.one_hot(torch.as_tensor(y).long(), self.k).float() - self.base
        l, L, B = [], [], []
        for A in self.A.split(200):
            K = self.gram(X, X, A)[:, :, None] + torch.tensor(NOISES)[None, None, :, None, None] * torch.eye(n)
            c = torch.linalg.cholesky(K)
            b = torch.cholesky_solve(Y.expand(*c.shape[:3], -1, -1), c)
            fit = (b * Y).sum((-1, -2)).clamp(min=1e-6)
            l.append(-.5 * (self.k - 1) * (2 * c.diagonal(dim1=-1, dim2=-2).log().sum(-1) + n * (fit / (n * (self.k - 1))).log()))
        self.l = torch.cat(l)                                                                # [H, widths, noises]
        self.w = torch.log_softmax((self.l + self.prior[:, None, None]).flatten(), 0).reshape(self.l.shape)
        self.Y = Y
        return self.w.flatten(1).logsumexp(1)

    def forecast(self, V, top=None):
        """Classes of the rows V under the likeliest hypotheses -> weights [T], probabilities [T, m, k]"""
        w, i = self.w.flatten().topk(min(top or self.top, self.w.numel()))
        h, a, b = i // (len(WIDTHS) * len(NOISES)), i // len(NOISES) % len(WIDTHS), i % len(NOISES)
        n, R, V = len(self.X), torch.arange(len(i)), torch.as_tensor(V, dtype=torch.float32)
        K = self.gram(self.X, self.X, self.A[h])[R, a] + torch.tensor(NOISES)[b][:, None, None] * torch.eye(n)
        q = self.gram(self.X, V, self.A[h])[R, a]                                            # [T, n, m]
        p = q.transpose(1, 2) @ torch.linalg.solve(K, self.Y.expand(len(i), -1, -1)) + self.base
        p = p.clamp(min=.01)
        return torch.softmax(w, 0), p / p.sum(-1, keepdim=True)

    def ask(self, V):
        """What the answer to each row would say about the hypotheses (bits of the belief, one step ahead) -> [m]"""
        w, p = self.forecast(V)
        H = lambda q: -(q * q.log()).sum(-1)
        return H(torch.einsum("t,tmc->mc", w, p)) - torch.einsum("t,tm->m", w, H(p))

    def columns(self):
        """Chance of every column to matter"""
        return self.w.flatten(1).logsumexp(1).exp() @ self.A


def designs(r, U, X, pool, m):
    """m rows, each from two rows seen: some columns (any number, at least one) of a natural row, the others of a labelled one"""
    d = X.shape[1]
    return np.where((np.argsort(r.random((m, d)), 1) < r.integers(1, d, m)[:, None]), U[r.integers(0, pool, m)], X[r.integers(0, len(X), m)])


def inquire(host, how, budgets, seed=0, first=8, pool=256, m=256, look=None):
    """Labels bought one at a time: ``natural`` by chance, ``chosen`` natural rows that say most about the relevant columns, ``designed`` rows that say most, ``scattered`` designed rows by chance -> {labels: (rows, labels, log weight of every set)}"""
    r, d = np.random.default_rng(seed), host.raw.shape[1]
    m0, s0 = host.raw[:pool].mean(0), host.raw[:pool].std(0) + 1e-9                          # inputs of natural rows are free to look at
    U = (host.raw - m0) / s0
    X, y, B, out, used = U[:first].copy(), host.y[:first].copy(), Relevance(d, host.k), {}, set(range(first))
    for n in range(first, max(budgets) + 1):
        if n in budgets:
            out[n] = X.copy(), y.copy(), B.hear(X, y).numpy()
        if n == max(budgets):
            break
        if how in ("natural", "chosen"):
            free = np.array([i for i in range(pool if how == "chosen" else n + 1) if i not in used])
            if how == "natural":
                i = free[0]
            else:
                B.hear(X, y)
                i = free[int(B.ask(U[free]).argmax())]
            used.add(int(i))
            x, c = U[i], host.y[i]
            host.bill += 1
        else:
            V = designs(r, U, X, pool, m)
            if how == "designed":
                B.hear(X, y)
                x = V[int(B.ask(V).argmax())]
            else:
                x = V[0]
            c = int(host.answer((x * s0 + m0)[None])[0])
        X, y = np.r_[X, x[None].astype(X.dtype)], np.r_[y, c]
    return out
