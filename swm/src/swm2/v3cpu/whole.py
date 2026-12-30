"""A whole problem under one belief, heard label by label (DESIGN_INQUIRY.md): which inputs matter and how they pair (places), what is done with a pair (a code of a maker of operations), and any smooth readout of the two quantities, summed out
exactly (``exactread.py``). Particles are weighed by every label and moved when few of them carry the belief; places are also proposed from the exact belief about sets of columns (``inquiry.Relevance``), with the correction that keeps the belief right.
The next row can be asked for: the one whose answer the particles disagree about most, given what each of them is sure of"""
import numpy as np
import torch

from . import exactread as XR, inquiry as IQ


class Whole:
    def __init__(self, op, X, k, seed=0, particles=256, ref=128, places=None, rounds=3):
        """op(x [P, n, 2], z [P, code]) -> [P, n]; X [rows, d] natural rows without labels, in their units: what the inputs look like"""
        self.op, self.k, self.P, self.g, self.told, self.rounds = op, k, particles, torch.Generator().manual_seed(seed), places, rounds
        self.ref, self.d = torch.as_tensor(np.asarray(X[:ref]), dtype=torch.float32), X.shape[1]
        self.sets = IQ.Relevance(self.d, k)
        self.a = torch.stack([self.draw() for _ in range(particles)]) if places is None else torch.tensor([*places[0], *places[1]]).repeat(particles, 1)
        self.z = torch.randn(particles, op.z, generator=self.g)
        self.X, self.y, self.w, self.l, self.moves = torch.zeros(0, self.d), np.zeros(0, int), torch.zeros(particles), torch.zeros(particles), 0

    def draw(self):
        g = self.g
        return torch.cat([torch.randperm(self.d, generator=g)[:2], torch.randperm(self.d, generator=g)[:2]])

    def quantities(self, a, z, X):
        """-> [P, rows, 2] in units of what they are on natural rows"""
        V = torch.cat([self.ref, X])
        U = torch.stack([self.op(torch.stack([V[:, a[:, i]].T, V[:, a[:, i + 1]].T], -1), z) for i in (0, 2)], -1)
        return XR.standard(U, len(self.ref))[:, len(self.ref):]

    def like(self, a, z):
        return XR.evidence(self.quantities(a, z, self.X), self.y, self.k)

    def take(self, a, z, ok=None, more=0.):
        m = self.like(a, z)
        yes = m - self.l + more > torch.rand(self.P, generator=self.g).log()
        if ok is not None:
            yes &= ok
        self.a, self.z, self.l = torch.where(yes[:, None], a, self.a), torch.where(yes[:, None], z, self.z), torch.where(yes, m, self.l)

    def move(self):
        g, P, R = self.g, self.P, torch.arange(self.P)
        fair = lambda b: (b[:, 0] != b[:, 1]) & (b[:, 2] != b[:, 3])
        if self.told is None:
            s = torch.multinomial(self.belief.exp(), P, replacement=True, generator=g)       # a set from the exact belief about columns, places laid on it at random
            b = self.lay(self.sets.A[s])
            back = self.belief[self.code(self.a)] - self.ways[self.code(self.a)]
            self.take(b, self.z, None, back - (self.belief[s] - self.ways[s]))
            b = self.a.clone()
            b[R, torch.randint(4, (P,), generator=g)] = torch.randint(self.d, (P,), generator=g)
            self.take(b, self.z, fair(b))
            b = self.a.gather(1, torch.tensor([[1, 0, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 3, 2, 1]])[torch.randint(4, (P,), generator=g)])
            self.take(b, self.z, fair(b))
        s = torch.rand(P, 1, generator=g) ** .5
        self.take(self.a, s * self.z + (1 - s ** 2) ** .5 * torch.randn(self.z.shape, generator=g))
        s = 1 - .3 * torch.rand(P, 1, generator=g) ** 2
        self.take(self.a, s * self.z + (1 - s ** 2) ** .5 * torch.randn(self.z.shape, generator=g))
        self.moves += 5 if self.told is None else 2

    def code(self, a):
        m = torch.zeros(len(a), self.d)
        m.scatter_(1, a, 1.)
        return self.index[(m.long() * (2 ** torch.arange(self.d))).sum(1)]

    def lay(self, A):
        """Places on each set [P, d]: two ordered pairs that cover it, all ways alike"""
        out, g = torch.zeros(len(A), 4, dtype=torch.long), self.g
        for i, m in enumerate(A):
            c = m.nonzero()[:, 0]
            n = len(c)
            while True:
                p = torch.cat([torch.randperm(n, generator=g)[:2], torch.randperm(n, generator=g)[:2]])
                if len(p.unique()) == n:
                    break
            out[i] = c[p]
        return out

    @torch.no_grad()
    def hear(self, X, y, last=False):
        """All rows heard so far (X, y); weights follow the new evidence, particles move when under half of them carry it, or at the ``last`` label"""
        self.X, self.y = torch.as_tensor(np.asarray(X), dtype=torch.float32), np.asarray(y)
        if self.told is None:
            self.belief = self.sets.hear(X, y)
            if not hasattr(self, "index"):
                code = (self.sets.A.long() * (2 ** torch.arange(self.d))).sum(1)
                self.index = torch.zeros(2 ** self.d, dtype=torch.long)
                self.index[code] = torch.arange(len(code))
                self.ways = torch.tensor([{2: 4., 3: 24., 4: 24.}[int(n)] for n in self.sets.A.sum(1)]).log()       # ordered pairs that cover a set of so many columns
        l = self.like(self.a, self.z)
        self.w, self.l = self.w + l - self.l, l
        p = torch.softmax(self.w, 0)
        if last or 1 / float((p ** 2).sum()) < .5 * self.P:
            at = torch.searchsorted(p.cumsum(0), (torch.arange(self.P) + torch.rand(1, generator=self.g)) / self.P).clamp(max=self.P - 1)
            self.a, self.z, self.l, self.w = self.a[at], self.z[at], self.l[at], torch.zeros(self.P)
            for _ in range(self.rounds * (2 if last else 1)):
                self.move()
        return self

    @torch.no_grad()
    def worth(self, V, some=96):
        """What the answer to each row [m, d] would say about the particles -> [m]"""
        i = torch.multinomial(torch.softmax(self.w, 0), some, replacement=True, generator=self.g)
        V, n = torch.as_tensor(np.asarray(V), dtype=torch.float32), len(self.y)
        U = self.quantities(self.a[i], self.z[i], torch.cat([self.X, V]))
        y = torch.as_tensor(self.y).long()
        base = (torch.bincount(y, minlength=self.k) + 1.) / (n + self.k)
        Y = torch.nn.functional.one_hot(y, self.k).float() - base
        q = torch.cdist(U, U[:, :n]) ** 2
        best, E = None, []
        for w in XR.WIDTHS:
            for s in XR.NOISES:
                K = torch.exp(-q / (2 * w * w))
                c = torch.linalg.cholesky(K[:, :n] + s * torch.eye(n))
                b = torch.cholesky_solve(Y.expand(some, -1, -1), c)
                l = -.5 * (self.k - 1) * (2 * c.diagonal(dim1=-1, dim2=-2).log().sum(-1) + n * ((b * Y).sum((-1, -2)).clamp(min=1e-6) / (n * (self.k - 1))).log())
                E.append((l, K[:, n:] @ b + base))
        l = torch.softmax(torch.stack([e[0] for e in E]), 0)
        p = sum(l[j][:, None, None] * e[1] for j, e in enumerate(E)).clamp(min=.01)
        p = p / p.sum(-1, keepdim=True)
        H = lambda r: -(r * r.log()).sum(-1)
        return H(p.mean(0)) - H(p).mean(0)

    @torch.no_grad()
    def tell(self, V, voices=12):
        """Probabilities of the classes at rows V: some particles, each read by the ordinary reader"""
        i = torch.multinomial(torch.softmax(self.w, 0), voices, replacement=len(self.w) < voices, generator=self.g)
        V = torch.as_tensor(np.asarray(V), dtype=torch.float32)
        U, n = self.quantities(self.a[i], self.z[i], torch.cat([self.X, V])).numpy(), len(self.y)
        P = sum(XR.SH.readout(u[:n], self.y, self.k, u[n:]) for u in U)
        return P / P.sum(1, keepdims=True)

    def right(self, places):
        """Share of the belief on the true places (pairs without order), and on the true columns"""
        t, c, w = frozenset(map(frozenset, places)), {q for p in places for q in p}, torch.softmax(self.w, 0)
        A = self.a.tolist()
        return float(sum(v for a, v in zip(A, w) if frozenset((frozenset(a[:2]), frozenset(a[2:]))) == t)), float(sum(v for a, v in zip(A, w) if set(a) == c))


def study(host, op, how, budgets, seed=0, first=8, pool=256, m=192, told=None, some=None, **kw):
    """Labels bought one at a time: ``natural`` rows by chance, or ``designed`` rows (two seen rows mixed) whose answer says most -> {labels: Whole as it was heard to the end there, rows, labels}, unit of the inputs"""
    r = np.random.default_rng(seed)
    m0, s0 = host.raw[:pool].mean(0), host.raw[:pool].std(0) + 1e-9
    U, d = (host.raw - m0) / s0, host.raw.shape[1]
    X, y, B = U[:first].copy(), host.y[:first].copy(), Whole(op, U, host.k, seed, places=told, **kw)
    for n in range(first, max(budgets) + 1):
        if how != "natural" or n in budgets:
            B.hear(X, y, last=n in budgets)
        if n in budgets:
            yield n, B, U
        if n == max(budgets):
            return
        if how == "natural":
            x, c = U[n], host.y[n]
        else:
            V = IQ.designs(r, U, X, pool, m)
            x = V[int(B.worth(V).argmax())]
            c = int(host.answer((x * s0 + m0)[None])[0])
        X, y = np.r_[X, x[None]], np.r_[y, c]
