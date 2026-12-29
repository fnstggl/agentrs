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
