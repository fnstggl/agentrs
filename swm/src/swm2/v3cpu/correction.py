"""A theory and a learned correction of its own systematic error (results/swm3/v3cpu/DESIGN_CORRECTION.md). The number a class is read from is  a * theory + b * g , a^2 + b^2 = 1, g a smooth random function of the theory's columns (Gaussian process, no constant, spread one).
b = 0: the theory alone; a = 0: a smooth function alone. Which theory, how large its error is, how smooth, and g itself are drawn together: g by elliptical slice sampling, the discrete parts from their exact conditional chances, all with the exact chance of the labels
(``readers.Heard``: borders, names and blur summed out). That the error is smooth is built in; how large it is, is learned from the labels"""
import math

import numpy as np
import torch

from . import readers as RE

SIZES, LENGTHS = (.15, .3, .6, 1.2), (1., 2., 4.)


def modes(kind):
    """-> [(a, b, length)], log prior. "sum": theory alone, theory with an error of any size, function alone, a third each; "either": theory alone or function alone, a half each; "theory" """
    alone, free = [(1., 0., LENGTHS[0])], [(0., 1., l) for l in LENGTHS]
    both = [(1 / math.sqrt(1 + s * s), s / math.sqrt(1 + s * s), l) for s in SIZES for l in LENGTHS]
    G = {"theory": [alone], "either": [alone, free], "sum": [alone, both, free]}[kind]
    return [m for g in G for m in g], torch.tensor([-math.log(len(G) * len(g)) for g in G for _ in g], dtype=torch.float64)


def smooth(x, z, length, base):
    """Kernel of functions without a constant part, spread one, on rows ``base``"""
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * length ** 2))
    zb = k(z, base).mean(1)
    all_, bb = k(base, base).mean(), k(base, base).mean(1)
    scale = 1. + all_ - 2 * bb.mean()                                                        # mean variance over the base rows
    return (k(x, z) - k(x, base).mean(1)[:, None] - zb[None] + all_) / scale


class Corrected:
    """V [theories, n], W [theories, m]: values in units at labelled and asked rows; C: columns of every theory, or its own places (labelled rows, asked rows, rows to centre on) where the error lives on something else than columns; logp: their log chance before any label"""

    def __init__(self, V, W, C, logp, U, A, y, k, kind="sum", chains=16, seed=0, blur=None, resample=False):
        f = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64)
        self.V, self.W, self.logp, self.n, self.heard = f(V), f(W), f(logp), len(y), RE.Heard(y, k, blur)
        self.M, self.prior = modes(kind)
        self.a, self.b = (torch.tensor([m[i] for m in self.M], dtype=torch.float64) for i in (0, 1))
        self.at = [LENGTHS.index(m[2]) for m in self.M]
        self.g, self.chains, self.kind, self.resample = torch.Generator().manual_seed(seed), chains, kind, resample
        base = (torch.rand(256, U.shape[1], generator=torch.Generator().manual_seed(12), dtype=torch.float64) * 2 - 1) * 1.732
        U, A, seen = f(U), f(A), {}
        self.L, self.P, self.S = [], [], []
        for c in C:                                                                          # per theory and length: root of the kernel, weights and spread at the asked rows
            own = isinstance(c[0], np.ndarray)
            c, places = (c[3], [f(v) for v in c[:3]]) if own else (tuple(sorted(c)), None)
            if c not in seen:
                (u, a, b), out = places or (U[:, c], A[:, c], base[:, c]), []
                for l in LENGTHS if kind != "theory" else LENGTHS[:1]:
                    K = smooth(u, u, l, b) + 1e-4 * torch.eye(len(u), dtype=torch.float64)
                    R = torch.linalg.cholesky(K)
                    B = torch.linalg.solve_triangular(R, smooth(u, a, l, b), upper=False)     # [n, m]
                    out.append((R, B, (self._own(a, l, b) - (B ** 2).sum(0)).clamp(min=1e-6).sqrt()))
                seen[c] = out
            out = seen[c]
            self.L.append(torch.stack([o[0] for o in out])), self.P.append([o[1] for o in out]), self.S.append([o[2] for o in out])
        self.L = torch.stack(self.L)                                                         # [theories, lengths, n, n]

    @staticmethod
    def _own(a, l, b):
        """Diagonal of ``smooth(a, a)``"""
        k = lambda p, q: torch.exp(-torch.cdist(p, q) ** 2 / (2 * l ** 2))
        bb = k(b, b)
        return (1. - 2 * k(a, b).mean(1) + bb.mean()) / (1. + bb.mean() - 2 * bb.mean(1).mean())

    def like(self, h, m, x):
        """Theories h, modes m, white numbers x [q, n] -> log chance of the labels [q]"""
        l = torch.tensor([self.at[i] for i in m.tolist()])
        f = self.a[m][:, None] * self.V[h] + self.b[m][:, None] * (self.L[h, l] @ x[..., None])[..., 0]
        return torch.cat([self.heard.score(v).logsumexp(1) for v in f.split(64)])

    def step(self, h, m, x, now, heat):
        q, n = x.shape
        moving = self.b[m] > 0
        new = torch.randn(q, n, generator=self.g, dtype=torch.float64)
        x = torch.where(moving[:, None], x, new)                                             # where g plays no part it is drawn from its prior
        nu, line = torch.randn(q, n, generator=self.g, dtype=torch.float64), heat * now + torch.rand(q, generator=self.g, dtype=torch.float64).log()
        t = torch.rand(q, generator=self.g, dtype=torch.float64) * 2 * math.pi
        lo, hi, open_ = t - 2 * math.pi, t.clone(), moving.clone()
        while bool(open_.any()):                                                             # elliptical slice (Murray, Adams, MacKay 2010), all chains at once
            i = open_.nonzero()[:, 0]
            z = x[i] * t[i, None].cos() + nu[i] * t[i, None].sin()
            v = self.like(h[i], m[i], z)
            good = heat * v > line[i]
            x[i[good]], now[i[good]], open_[i[good]] = z[good], v[good], False
            r = i[~good]
            lo[r], hi[r] = torch.where(t[r] < 0, t[r], lo[r]), torch.where(t[r] >= 0, t[r], hi[r])
            t[r] = lo[r] + torch.rand(len(r), generator=self.g, dtype=torch.float64) * (hi[r] - lo[r])
        return x, now

    def choose(self, h, m, x, now, heat, what):
        """One discrete part of every chain from its exact conditional chance"""
        q = len(h)
        many = len(self.V) if what == "theory" else len(self.M)
        if many == 1:
            return h, m, now
        c, j = torch.arange(q).repeat_interleave(many), torch.arange(many).repeat(q)
        v = self.like(*((j, m[c]) if what == "theory" else (h[c], j)), x[c]).view(q, many)
        p = heat * v + (self.logp if what == "theory" else self.prior)
        pick = torch.multinomial(torch.softmax(p, 1), 1, generator=self.g)[:, 0]
        now = v[torch.arange(q), pick]
        return (pick, m, now) if what == "theory" else (h, pick, now)

    def sample(self, warm=30, steps=40):
        """-> list of (theories, modes, white numbers) after warming up from the prior, heat rising from 0 to 1"""
        q = self.chains
        h = torch.multinomial(torch.softmax(self.logp, 0), q, replacement=True, generator=self.g)
        m = torch.multinomial(self.prior.exp(), q, replacement=True, generator=self.g)
        x, out, last = torch.randn(q, self.n, generator=self.g, dtype=torch.float64), [], 0.
        now, w, total = self.like(h, m, x), torch.zeros(q, dtype=torch.float64), 0.
        for s in range(warm + steps):
            heat = min(1., (s + 1) / warm)
            w, last = w + (heat - last) * now, heat                                          # annealed importance (Neal 2001): the weights estimate the chance of all labels under this model
            if self.resample and s < warm and (s == warm - 1 or float(torch.softmax(w, 0).square().sum()) > 2 / q):      # sequential Monte Carlo (Del Moral, Doucet, Jasra 2006): what explains the labels badly gives way
                total, p = total + float(torch.logsumexp(w, 0)) - math.log(q), torch.softmax(w, 0)
                i = torch.searchsorted(p.cumsum(0), (torch.arange(q) + torch.rand(1, generator=self.g, dtype=torch.float64)) / q).clamp(max=q - 1)
                h, m, x, now, w = h[i], m[i], x[i].clone(), now[i].clone(), torch.zeros(q, dtype=torch.float64)
            x, now = self.step(h, m, x, now, heat)
            h, m, now = self.choose(h, m, x, now, heat, "theory" if s % 2 else "mode")
            if s >= warm:
                out.append((h.clone(), m.clone(), x.clone()))
        self.evidence, self.spread = total + float(torch.logsumexp(w, 0)) - math.log(q) + float(torch.logsumexp(self.logp, 0)), float(w.std())      # with what the theories kept here were worth before any label: they were chosen by the labels
        return out

    def forecasts(self, every=2, **kw):
        """-> chances at the asked rows [m, k], share of every mode, share of theories"""
        out, told, total, share, who = self.sample(**kw), {}, 0., torch.zeros(len(self.M)), torch.zeros(len(self.V))
        for s, (h, m, x) in enumerate(out):
            for i in range(len(h)):
                a, b, j = h[i], m[i], int(h[i])
                share[b] += 1
                who[a] += 1
                if s % every:
                    continue
                if self.b[b] == 0:
                    if j not in told:
                        told[j] = self.heard.tell(self.V[a], self.W[a])[0].double()
                    total = total + told[j]
                    continue
                l = self.at[int(b)]
                g = x[i] @ self.P[j][l] + self.S[j][l] * torch.randn(self.W.shape[1], generator=self.g, dtype=torch.float64)
                total = total + self.heard.tell(self.a[b] * self.V[a] + self.b[b] * (self.L[a, l] @ x[i]), self.a[b] * self.W[a] + self.b[b] * g)[0].double()
        return (total / total.sum(1, keepdim=True)).numpy(), (share / share.sum()).numpy(), (who / who.sum()).numpy()


def theories(M, H, U, A, most=12):
    """The best expressions of a ``chains.Chains`` search -> values in units at labelled and asked rows, columns, log chance before any label"""
    from . import chains as CH
    E = [e for _, e in H[:most]]
    return np.stack([M.number(e, U).numpy() for e in E]), np.stack([M.number(e, A).numpy() for e in E]), [CH.pattern(e)[1] for e in E], np.array([M.lang.price(e, M.d) for e in E])
