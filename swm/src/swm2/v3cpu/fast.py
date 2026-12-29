"""Finding a word and its inputs some fifty times faster: a small set of bumps instead of a kernel over all rows, every label left out in closed form; the best few are judged by the exact score of ripen.losses
(results/swm3/v3cpu/DESIGN_POPULATION.md)"""
import itertools
import math

import numpy as np
import torch

from . import recognise as RC
from . import ripen as RI

ONE, TWO = torch.linspace(-2, 2, 9), torch.linspace(-1.6, 1.6, 5)
SHARP, NOISE = (2., 5., 10.), .3


def bumps(v, centres, w):
    return torch.exp(-(v[..., None] - centres) ** 2 / (2 * w * w))


def ridge(F, y, k):
    """Mean loss with every label left out, for many sets of features. F [sets, rows, features] -> [sets]"""
    n, Y = F.shape[1], torch.nn.functional.one_hot(y, k).float() - 1 / k
    A = F.transpose(1, 2) @ F + NOISE * torch.eye(F.shape[2])
    C = torch.linalg.cholesky(A)
    G = torch.linalg.solve_triangular(C, F.transpose(1, 2), upper=False)                     # [sets, features, rows]: F A^-1 F' = G' G
    h, fit = (G * G).sum(1), G.transpose(1, 2) @ (G @ Y)
    f = Y - (Y - fit) / (1 - h).clamp(min=1e-3)[..., None]
    L = torch.stack([torch.log_softmax(f * t, -1)[:, torch.arange(n), y].sum(1) for t in SHARP])
    return (math.log(len(SHARP)) - torch.logsumexp(L, 0)) / n


def single(V, y, k, chunk=1024):
    """V [quantities, rows]"""
    return torch.cat([ridge(torch.cat([bumps(v, ONE, .5), torch.ones(*v.shape, 1)], -1), y, k) for v in V.clamp(-4, 4).split(chunk)])


def double(v, V, y, k, chunk=512):
    """One quantity [rows] with each of many [quantities, rows], a grid of bumps over both"""
    a, out = bumps(v.clamp(-4, 4), TWO, .8), []
    for u in V.clamp(-4, 4).split(chunk):
        b = bumps(u, TWO, .8)
        out.append(ridge(torch.cat([(a[None, :, :, None] * b[:, :, None, :]).flatten(2), torch.ones(*u.shape, 1)], -1), y, k))
    return torch.cat(out)


def candidates(words, X, y, k, rows=256, best=32, keep=16, units=None):
    """The ``keep`` best pairs of quantities (each a word on an ordered pair of inputs, never the same two inputs), judged at the end by the exact score on ``rows`` labels -> [((word, pair), (word, pair))], losses"""
    X, t = X[:rows], torch.as_tensor(np.asarray(y[:rows])).long()
    pairs = list(itertools.permutations(range(X.shape[1]), 2))
    names = [(n, p) for n in words for p in pairs]
    V = torch.cat([RC.columns(w, X, pairs, units and units[n]) for n, w in words.items()])
    code = torch.tensor([min(p) * 64 + max(p) for _, p in names])
    found = {}
    for i in single(V, t, k).argsort()[:best].tolist():
        ok = torch.nonzero(code != code[i])[:, 0]
        l = double(V[i], V[ok], t, k)
        for j in l.argsort()[:keep].tolist():
            m = int(ok[j])
            found.setdefault((min(i, m), max(i, m)), float(l[j]))
    top = sorted(found, key=found.get)[:keep]
    l = RI.losses(torch.stack([torch.stack([V[i], V[j]], -1) for i, j in top]), t, k, chunk=8)
    o = l.argsort().tolist()
    return [(names[top[i][0]], names[top[i][1]]) for i in o], l[o].numpy()


def explain(words, X, y, k, rows=256, units=None):
    C, l = candidates(words, X, y, k, rows, units=units)
    return list(C[0]), float(l[0])


def free(X, y, k, rows=512, best=40, knots=5):
    """Which two pairs of inputs matter, asked without any word: a free surface over each pair (a grid of bumps), the two added; the best few are judged again with a kernel in which they may also act together
    -> [(pair, pair)], losses. Pairs without order; the two may share one input"""
    t = torch.as_tensor(np.asarray(y[:rows])).long()
    n = len(t)
    x = torch.as_tensor(np.asarray(X[:rows]), dtype=torch.float32)
    x = ((x - x.mean(0)) / (x.std(0) + 1e-6)).clamp(-3, 3)
    pairs = list(itertools.combinations(range(x.shape[1]), 2))
    c = torch.linspace(-1.8, 1.8, knots)
    b = bumps(x, c, .75)                                                                     # [rows, inputs, knots]
    F = torch.stack([(b[:, i, :, None] * b[:, j, None, :]).flatten(1) for i, j in pairs])
    two = [(i, j) for i in range(len(pairs)) for j in range(i + 1, len(pairs))]
    one = torch.ones(1, n, 1)
    l = torch.cat([ridge(torch.cat([F[[i for i, _ in q]], F[[j for _, j in q]], one.expand(len(q), -1, -1)], -1), t, k) for q in (two[a:a + 128] for a in range(0, len(two), 128))])
    top = [two[i] for i in l.argsort()[:best].tolist()]
    D = {i: ((x[:, None, list(pairs[i])] - x[None, :, list(pairs[i])]) ** 2).sum(-1) for q in top for i in q}
    out = []
    Y = torch.nn.functional.one_hot(t, k).float() - 1 / k
    for i, j in top:
        L = []
        for w in (.35, .7):
            a, c_ = torch.exp(-D[i] / (2 * w * w)), torch.exp(-D[j] / (2 * w * w))
            A = torch.linalg.inv((a + c_ + a * c_) / 3 + .1 * torch.eye(n))
            f = Y - (A @ Y) / torch.diagonal(A)[:, None]
            L += [torch.log_softmax(f * s, -1)[torch.arange(n), t].sum() for s in SHARP]
        out.append(float(math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n)
    o = np.argsort(out)
    return [(pairs[top[i][0]], pairs[top[i][1]]) for i in o], np.array(out)[o]
