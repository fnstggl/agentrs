"""Does having invented operations make the next, different one cheaper to invent? (results/swm3/v3cpu/DESIGN_HERITAGE.md)
A word is born as a function on a grid under a belief about functions. The belief is a covariance: what the learner's own earlier words (tables, no names, no true operations) say about how functions of two inputs usually look
  Prior      covariance on the grid = a sum of parts with shares: smooth in both inputs together, smooth in one input alone, products of rough and smooth, and what the words themselves vary like. Shares and widths are chosen by how well
             some values of a word foretell its other values when that word is left out
  Drawn      a word as values under such a belief; ``pull`` is its price in nats
  born       a word fitted to one problem at given places, by the left-out loss of all rows plus the price"""
import itertools
import math

import numpy as np
import torch

from . import roles as RO
from . import sharpen as SH

G = 33                                                                                       # every second point of the tables' grid
AXIS = np.asarray(RO.GRID)[::2]
A, B = (v.ravel() for v in np.meshgrid(AXIS, AXIS, indexing="ij"))
WEIGH = np.exp(-(A ** 2 + B ** 2) / 4)                                                       # where inputs lie


def standard(t):
    """A table [65, 65] -> values on the grid with mean 0 and spread 1 under normal inputs"""
    v = np.asarray(t, float)[::2, ::2].ravel()
    w = np.exp(-(A ** 2 + B ** 2) / 2)
    w = w / w.sum()
    v = v - w @ v
    return v / np.sqrt(w @ v ** 2 + 1e-12)


def rbf(w, a=A, b=A):
    return np.exp(-(a[:, None] - b[None]) ** 2 / (2 * w * w))


def parts(wide, narrow, words=None):
    """Covariances of the kinds of functions"""
    a, b, c, d = rbf(wide), rbf(wide, B, B), rbf(narrow), rbf(narrow, B, B)
    out = {"both smooth": a * b, "both rough": c * d, "one alone": (c + d) / 2, "rough in one": (a * d + c * b) / 2}
    if words is not None and len(words):
        V = np.concatenate([words, words.reshape(-1, G, G).transpose(0, 2, 1).reshape(len(words), -1)])
        out["like the words"] = V.T @ V / len(V)
    return out


SHARES = [s for s in itertools.product((0., .25, .5, 1.), repeat=4) if sum(s)]


def _foretold(K, words, seen, r, noise=.02):
    """Mean log density of a word's values at unseen points given ``seen`` points drawn where inputs lie"""
    p, out = WEIGH ** 2 / (WEIGH ** 2).sum(), []
    for v in words:
        i = r.choice(len(p), 2 * seen, replace=False, p=p)
        s, q = i[:seen], i[seen:]
        L = np.linalg.cholesky(K[np.ix_(s, s)] + noise * np.eye(seen))
        h = np.linalg.solve(L, K[np.ix_(s, q)])
        m, var = h.T @ np.linalg.solve(L, v[s]), np.maximum(np.diag(K)[q] + noise - (h ** 2).sum(0), 1e-6)
        out.append(float((-.5 * np.log(2 * np.pi * var) - (v[q] - m) ** 2 / (2 * var)).mean()))
    return float(np.mean(out))


class Prior:
    """``words`` [n, G G]: standardized values of earlier words. Without words: one smooth part of the given width (somebody's guess)"""

    def __init__(self, words=None, width=1., use_words=True, seen=60, seed=0):
        if words is None:
            K, self.told = rbf(width) * rbf(width, B, B), {"width": width}
        else:
            words, best = np.asarray(words), None
            for wide, narrow in ((2., .7), (1.5, .5), (1., .4), (1.4, .25), (3., 1.)):
                P = list(parts(wide, narrow).values())
                for s in SHARES:
                    K = sum(a * p for a, p in zip(s, P)) / sum(s)
                    if s != tuple(2 * v for v in s):
                        e = _foretold(K, words[::max(len(words) // 16, 1)], seen, np.random.default_rng(seed))
                        if best is None or e > best[0]:
                            best = (e, wide, narrow, s, K)
            e, wide, narrow, s, K = best
            self.told = dict(foretold=round(e, 3), wide=wide, narrow=narrow, shares=s, own=0.)
            if use_words:                                                                    # how much of the belief is what the words themselves vary like: every word foretold by the others
                for own in (.2, .4, .6, .8):
                    e = np.mean([_foretold((1 - own) * K + own * parts(1., 1., np.delete(words, j, 0))["like the words"], words[j:j + 1], seen, np.random.default_rng([seed, j])) for j in range(len(words))])
                    base = self.told.setdefault("each by the others", {0.: round(float(np.mean([_foretold(K, words[j:j + 1], seen, np.random.default_rng([seed, j])) for j in range(len(words))])), 3)})
                    base[own] = round(float(e), 3)
                own = max(base, key=base.get)
                self.told["own"] = own
                if own:
                    K = (1 - own) * K + own * parts(1., 1., words)["like the words"]
        l, U = np.linalg.eigh(K)
        keep = l > 1e-4 * l.max()
        self.root = torch.as_tensor((U * np.sqrt(np.maximum(l, 0)))[:, keep][:, ::-1][:, :300].copy(), dtype=torch.float32)


class Drawn(torch.nn.Module):
    """A word as values on the grid, linear between them"""

    def __init__(self, prior, seed=0, small=.3):
        super().__init__()
        self.root = prior.root
        self.e = torch.nn.Parameter(small * torch.randn(self.root.shape[1], generator=torch.Generator().manual_seed(seed)))

    def table(self):
        return (self.root @ self.e).view(G, G)

    def forward(self, x):
        t, u = self.table(), ((x + 4) * (G - 1) / 8).clamp(0, G - 1.001)
        i = u.detach().long()
        f, i, j = u - i, i[..., 0], i[..., 1]
        a, b = f[..., 0], f[..., 1]
        return (1 - a) * (1 - b) * t[i, j] + a * (1 - b) * t[i + 1, j] + (1 - a) * b * t[i, j + 1] + a * b * t[i + 1, j + 1]

    def pull(self):
        return .5 * (self.e ** 2).sum()


@torch.enable_grad()
def born(make, X, y, k, steps=480, lr=.05, rows=192, starts=2, cut=SH.ROWS - 128, trust=1., orders=(0, 1), seed=0):
    """X [rows, 4]: two pairs of inputs, the second pair in an unknown order; ``make(seed)`` -> a word; the best of all starts and orders by rows kept back -> (kept-back loss, word, order)"""
    x, t, best = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(np.asarray(y)).long(), None
    n = len(x)
    cut = min(cut, n - max(n // 8, 32)) if n < SH.ROWS else cut

    def see(w, i, o):
        z = x[i]
        return torch.stack([w(z[:, :2]), w(z[:, [3, 2]] if o else z[:, 2:])], -1)
    for o in orders:
        for s in range(starts):
            w, g = make(seed * 100 + s), torch.Generator().manual_seed(s)
            opt = torch.optim.Adam(w.parameters(), lr=lr)
            for i in range(steps):
                for q in opt.param_groups:
                    q["lr"] = lr * min(1, (i + 1) / 20) * (.52 + .48 * math.cos(math.pi * i / steps))
                at = torch.randperm(cut, generator=g)[:rows]
                l = SH.left_out(see(w, at, o), t[at], k)
                l = l + trust * w.pull() / cut if hasattr(w, "pull") else l
                opt.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(w.parameters(), 1.)
                opt.step()
            with torch.no_grad():
                m = min(cut, 512)
                e = float(SH._foretell(see(w, slice(0, m), o), t[:m], see(w, slice(cut, n), o), t[cut:n], k))
            if best is None or e < best[0]:
                best = (e, w.requires_grad_(False), o)
    return best


def likeness(word, op):
    """Share of the true operation's variance that a function of the word explains, normal inputs (a diagnosis of the host)"""
    from . import population as PO
    a, b = np.random.default_rng(11).normal(size=(2, 8000))
    with torch.no_grad():
        v = word(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).numpy()
    return PO.explained(np.asarray(op(a, b), float), v)
