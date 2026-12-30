"""One belief about a whole problem: which inputs matter (places), what is done with them (a code of the maker of operations), how the two quantities become labels (a code of the reader of ``namer.py``), noise and names of the classes summed out.
Particles go from the prior to the labels in steps small enough to keep half of them (annealed), and after every step each one tries other inputs, another order, other codes. Nothing is fitted to the labels and then judged by them
(results/swm3/v3cpu/DESIGN_JOINT.md)"""
import numpy as np
import torch

from . import namer as NM


class Made:
    """Operations of the maker (``maker.py``): a code each"""

    def __init__(self, M):
        self.M, self.z = M, M.z

    def __call__(self, x, z):
        """x [P, n, 2], z [P, code] -> [P, n]"""
        return self.M(x, z[:, None])[:, 0]


class Known:
    """Operations that are given as functions: the code (one number) says which one"""

    def __init__(self, fs):
        self.fs, self.z = list(fs), 1

    def __call__(self, x, z):
        i = (torch.special.ndtr(z[:, 0]) * len(self.fs)).long().clamp(max=len(self.fs) - 1)
        out = torch.zeros(x.shape[:2])
        for j in i.unique().tolist():
            m = i == j
            out[m] = torch.as_tensor(np.asarray(self.fs[j](x[m, :, 0].numpy(), x[m, :, 1].numpy())), dtype=torch.float32)
        return out


class Belief:
    def __init__(self, op, reader, X, y, k, seed=0, particles=256, ref=48, places=None):
        """X [rows, inputs] in units of the rows heard, the first len(y) labelled; ``places``: ((a, b), (c, d)) if told"""
        self.op, self.R, self.k, self.P, self.g = op, reader, k, particles, torch.Generator().manual_seed(seed)
        self.n, self.X = len(y), torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.d, self.y = self.X.shape[1], torch.as_tensor(np.asarray(y)).long()[None]
        r = torch.randperm(len(self.X), generator=self.g)[:ref]
        self.rows, self.ref, self.told = torch.cat([torch.arange(self.n), r]), ref, places
        self.a = torch.stack([torch.randperm(self.d, generator=self.g)[:4] for _ in range(particles)]) if places is None else torch.tensor([*places[0], *places[1]]).repeat(particles, 1)
        self.z = torch.randn(particles, op.z + reader.z, generator=self.g)                   # code of the operation, code of the reader
        self.beta, self.evidence, self.log = 0., 0., []

    def score(self, a, z, rows):
        """-> scores of the reader [P, 1, rows, out]"""
        x = self.X[rows]
        U = torch.stack([self.op(torch.stack([x[:, a[:, i]].T, x[:, a[:, i + 1]].T], -1), z[:, :self.op.z]) for i in (0, 2)], -1)
        m = slice(0, self.n + self.ref)
        U = ((U - U[:, m].mean(1, keepdim=True)) / (U[:, m].std(1, keepdim=True) + 1e-4)).clamp(-6, 6)
        return self.R(U, z[:, None, self.op.z:])

    def like(self, a, z):
        l = NM.classes(self.R, self.score(a, z, self.rows), self.k, self.ref)
        return NM.heard(self.R, l, self.y.expand(len(a), -1), self.k).flatten(1).logsumexp(1)

    def moved(self, l):
        """One round: one input replaced, order or roles changed, codes along an ellipse, a code drawn anew"""
        g, P = self.g, self.P
        u = lambda: torch.rand(P, generator=g).log()
        if self.told is None:
            for _ in range(2):
                b, i = self.a.clone(), torch.randint(4, (P,), generator=g)
                b[torch.arange(P), i] = torch.randint(self.d, (P,), generator=g)
                l = self.take(b, self.z, l, u(), (b[:, 0] != b[:, 1]) & (b[:, 2] != b[:, 3]))
        t = torch.randint(3, (P,), generator=g)
        turn = torch.tensor([[1, 0, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3]])[t if self.told is None else t.clamp(max=1)]
        b = self.a.gather(1, turn)
        l = self.take(b, self.z, l, u(), (b[:, 0] != b[:, 1]) & (b[:, 2] != b[:, 3]))
        q = self.z.clone()                                                                   # the code of the operation or of the reader anew, a part of it kept
        w, s = torch.rand(P, generator=g) < .5, torch.rand(P, 1, generator=g)
        e = s * q + (1 - s ** 2) ** .5 * torch.randn(q.shape, generator=g)
        o = self.op.z
        q = torch.where(torch.cat([w[:, None].expand(-1, o), ~w[:, None].expand(-1, q.shape[1] - o)], 1), e, q)
        l = self.take(self.a, q, l, u())
        return self.slice(l, u())

    def take(self, a, z, l, u, ok=None):
        m = self.like(a, z)
        yes = self.beta * (m - l) > u
        if ok is not None:
            yes &= ok
        self.a, self.z = torch.where(yes[:, None], a, self.a), torch.where(yes[:, None], z, self.z)
        self.ok = float(yes.float().mean())
        return torch.where(yes, m, l)

    def slice(self, l, u, tries=6):
        g, P = self.g, self.P
        e, h = torch.randn(self.z.shape, generator=g), self.beta * l + u
        a = torch.rand(P, generator=g) * 2 * np.pi
        lo, hi, todo = a - 2 * np.pi, a.clone(), torch.ones(P, dtype=torch.bool)
        z0 = self.z
        for _ in range(tries):
            q = z0 * torch.cos(a)[:, None] + e * torch.sin(a)[:, None]
            m = self.like(self.a, q)
            ok = todo & (self.beta * m > h)
            self.z, l = torch.where(ok[:, None], q, self.z), torch.where(ok, m, l)
            todo = todo & ~ok
            if not todo.any():
                break
            lo, hi = torch.where(todo & (a < 0), a, lo), torch.where(todo & (a >= 0), a, hi)
            a = torch.where(todo, lo + torch.rand(P, generator=g) * (hi - lo), a)
        return l

    @torch.no_grad()
    def hear(self, rounds=3, after=6, keep=.5, most=60):
        l = self.like(self.a, self.z)
        while self.beta < 1 and len(self.log) < most:
            lo, hi = 0., 1 - self.beta
            size = lambda s: float(torch.exp(2 * torch.logsumexp(s * l, 0) - torch.logsumexp(2 * s * l, 0))) / self.P
            if size(hi) < keep:
                for _ in range(20):
                    m = (lo + hi) / 2
                    lo, hi = (m, hi) if size(m) > keep else (lo, m)
            step = max(hi, 1e-4)
            self.evidence += float(torch.logsumexp(step * l, 0) - np.log(self.P))
            w = torch.softmax(step * l, 0)
            at = torch.searchsorted(w.cumsum(0), (torch.arange(self.P) + torch.rand(1, generator=self.g)) / self.P).clamp(max=self.P - 1)
            self.a, self.z, l, self.beta = self.a[at], self.z[at], l[at], min(1., self.beta + step)
            for _ in range(rounds):
                l = self.moved(l)
            self.log.append((round(self.beta, 4), round(float(l.mean()), 2), round(self.ok, 2)))
        self.beta = 1.
        for _ in range(after):
            l = self.moved(l)
        self.l = l
        return self

    @torch.no_grad()
    def tell(self, ask):
        """Probabilities of the labels at rows ``ask`` -> [q, k]"""
        rows, q = torch.cat([self.rows, torch.as_tensor(ask)]), len(ask)
        m = self.n + self.ref
        s = self.score(self.a, self.z, rows)
        l = NM.classes(self.R, s[:, :, :m], self.k, self.ref)
        w = torch.softmax(NM.heard(self.R, l, self.y.expand(self.P, -1), self.k).flatten(1), 1).reshape(self.P, len(NM.NOISE), -1) / self.P
        p = NM.classes(self.R, torch.cat([s[:, :, m:], s[:, :, :m]], 2), self.k, m)[:, 0].exp()                                     # [P, noise, q, step]
        inv = NM.PERMS[self.k]
        return torch.stack([torch.einsum("sep,seqp->q", w, p[..., inv[:, c]]) for c in range(self.k)], 1).numpy()

    def where(self):
        """-> {places without order: share of the belief}"""
        out = {}
        for a in self.a.tolist():
            q = frozenset((frozenset(a[:2]), frozenset(a[2:])))
            out[q] = out.get(q, 0) + 1 / self.P
        return out
