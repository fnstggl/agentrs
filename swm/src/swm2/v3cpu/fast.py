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
