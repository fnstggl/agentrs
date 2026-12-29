"""What one unit of an input is, as a belief that every row corrects (results/swm3/v3cpu/DESIGN_UNITS.md)"""
import numpy as np
import torch

from . import sharpen as SH

CLIP = 8


def seen(X, n):
    """Mean and spread of the rows so far -> all rows in these units"""
    return np.clip((X - X[:n].mean(0)) / (X[:n].std(0, ddof=1) + 1e-6), -CLIP, CLIP).astype(np.float32)


class Table(torch.nn.Module):
    """A word given as a table, bilinear between its points, with a gradient for its inputs"""

    def __init__(self, t, grid):
        super().__init__()
        self.t, self.lo, self.step, self.n = torch.as_tensor(np.asarray(t), dtype=torch.float32), float(grid[0]), float(grid[1] - grid[0]), len(grid)

    def forward(self, x):
        u = ((x - self.lo) / self.step).clamp(0, self.n - 1.001)
        i = u.detach().long()
        f, i, j = u - i, i[..., 0], i[..., 1]
        a, b, t = f[..., 0], f[..., 1], self.t
        return (1 - a) * (1 - b) * t[i, j] + a * (1 - b) * t[i + 1, j] + (1 - a) * b * t[i, j + 1] + a * b * t[i + 1, j + 1]


@torch.enable_grad()
def moved(f, pairs, X, y, k, n, steps=60, lr=.03, rows=256):
    """From units of the rows so far: shift and log scale of the inputs in use, moved by the left-out loss of the labels so far and held back by their standard errors
    f: two differentiable words, pairs: their inputs, X in units of the rows so far -> {input: (shift, log scale)}"""
    at = sorted({i for p in pairs for i in p})
    s = torch.zeros(len(at), 2, requires_grad=True)
    x, t, g = torch.as_tensor(X[:n]), torch.as_tensor(np.asarray(y[:n])).long(), torch.Generator().manual_seed(0)
    see = [[at.index(i) for i in p] for p in pairs]
    x, o = x[:, at], torch.optim.Adam([s], lr=lr)
    for _ in range(steps):
        i = torch.randperm(n, generator=g)[:rows]
        z = (x[i] - s[:, 0]) * torch.exp(-s[:, 1])
        l = SH.left_out(torch.stack([w(z[:, q]) for w, q in zip(f, see)], -1), t[i], k) + (s[:, 0] ** 2 + 2 * s[:, 1] ** 2).sum() / 2          # the prior of a mean and a spread from n rows, a row's share
        o.zero_grad()
        l.backward()
        o.step()
    return {i: tuple(v) for i, v in zip(at, s.detach().numpy().tolist())}


def apply(X, move):
    Z = X.copy()
    for i, (a, b) in move.items():
        Z[:, i] = (Z[:, i] - a) * np.exp(-b)
    return Z


class Law:
    """What a donor's rows teach, solved once and asked as often as needed: a kernel classifier whose width, noise and sharpness are chosen by leaving one row out"""

    def __init__(self, V, y, k):
        V, y = np.asarray(V, float), np.asarray(y).astype(int)
        self.m, self.s, self.k = V.mean(0), V.std(0) + 1e-4, k
        self.V, Y = np.clip((V - self.m) / self.s, -8, 8), np.eye(k)[y] - 1 / k
        D, best, n = self._dist(self.V), None, len(y)
        for w in (.1, .2, .4, .8, 1.6):
            l, U = np.linalg.eigh(np.exp(-D / (2 * w * w)))
            for noise in (.03, .3):
                I = (U / (np.maximum(l, 0) + noise)) @ U.T
                B = I @ Y
                f = Y - B / np.diag(I)[:, None]
                for t in (2, 4, 8):
                    q = f * t
                    loss = float((np.logaddexp.reduce(q, 1) - q[np.arange(n), y]).mean())
                    if best is None or loss < best[0]:
                        best = (loss, w, B, t)
        self.loss, self.w, self.B, self.t = best

    def _dist(self, U):
        return np.maximum((U ** 2).sum(1)[:, None] + (self.V ** 2).sum(1)[None] - 2 * U @ self.V.T, 0) / self.V.shape[1]

    def __call__(self, U):
        """[.., quantities] -> log probabilities [.., k], never surer than .98"""
        U = np.asarray(U)
        c = 1 / (2 * self.w ** 2 * self.V.shape[1])                                          # single precision is enough for a forecast and three times as fast
        z = np.clip((U.reshape(-1, U.shape[-1]) - self.m) / self.s, -8, 8).astype(np.float32)
        V, B = self.V.astype(np.float32), (self.t * self.B).astype(np.float32)
        v = (V ** 2).sum(1) * c
        q = np.empty((len(z), self.k))
        for i in range(0, len(z), 2048):
            a = z[i:i + 2048]
            K = a @ (2 * c * V.T)
            K -= (a ** 2).sum(1, keepdims=True) * c
            K -= v
            q[i:i + 2048] = np.exp(K, out=K) @ B
        p = np.exp(q - np.logaddexp.reduce(q, -1, keepdims=True))
        return np.log(.98 * p + .02 / self.k).reshape(*U.shape[:-1], self.k)


def posterior(see, law, X, y, n, cols, draws=256, rounds=4, moves=2, seed=0):
    """What the units of these columns may be, given ``n`` visible rows that X is scaled by and the labels ``y`` of its first rows: draws from the prior a mean and a spread of ``n`` rows leave open, tempered step by step towards
    the labels, thinned and moved (sequential Monte Carlo). ``see(X)``: the quantities of the law. Without labels: the prior -> moves [draws, columns, 2], log evidence of the labels"""
    r, c = np.random.default_rng(seed), list(cols)
    wide = np.array([1 / np.sqrt(n), 1 / np.sqrt(2 * (n - 1))])
    s = r.normal(size=(draws, len(c), 2)) * wide
    y = np.asarray(y).astype(int)
    if not len(y):
        return s, 0.

    def fit(s):
        Z = np.repeat(X[None, :len(y)], len(s), 0).astype(float)
        Z[..., c] = (Z[..., c] - s[:, None, :, 0]) * np.exp(-s[:, None, :, 1])
        lp = law(see(Z.reshape(-1, X.shape[1])).reshape(len(s), len(y), -1))
        return np.take_along_axis(lp, np.broadcast_to(y[None, :, None], (len(s), len(y), 1)), 2)[..., 0].sum(1)
    prior = lambda s: -((s / wide) ** 2).sum((1, 2)) / 2
    l, e = fit(s), 0.
    for j in range(rounds):
        a, b = (j / rounds) ** 2, ((j + 1) / rounds) ** 2
        w = (b - a) * l
        e += np.logaddexp.reduce(w) - np.log(draws)
        i = r.choice(draws, draws, p=np.exp(w - np.logaddexp.reduce(w)))
        s, l = s[i], l[i]
        for m in range(moves):
            t = s + r.normal(size=s.shape) * np.minimum(s.std(0) + .02 * wide, wide) * (.6 if m % 2 else .25)
            u = fit(t)
            ok = np.log(r.random(draws)) < b * (u - l) + prior(t) - prior(s)
            s, l = np.where(ok[:, None, None], t, s), np.where(ok, u, l)
    return s, float(e)


def averaged(see, law, X, s, cols, most=64):
    """Forecasts for the rows X averaged over what the units may be -> probabilities [rows, k]"""
    out, c = 0., list(cols)
    s = s[np.linspace(0, len(s) - 1, min(most, len(s))).astype(int)]
    for a in s:
        Z = X.astype(float).copy()
        Z[:, c] = (Z[:, c] - a[:, 0]) * np.exp(-a[:, 1])
        out = out + np.exp(law(see(Z)))
    return out / len(s)
