"""The readout as a smooth unknown surface over two quantities, summed out exactly: the evidence of labels for a hypothesis about the quantities is that of a Gaussian regression on the classes (a few widths and noises summed out), so nothing is
fitted to the labels before it is judged by them (F130, V99). Forecasts: every hypothesis is read by the ordinary reader, the belief mixes them"""
import numpy as np
import torch

from . import sharpen as SH

WIDTHS, NOISES = (.3, .7, 1.5), (.03, .2, 1.)


def evidence(U, y, k, chunk=128):
    """U [H, n, q] standardised, y [n] -> log evidence [H] (up to a constant common to all)"""
    n = len(y)
    if n == 0:
        return torch.zeros(len(U))
    y = torch.as_tensor(np.asarray(y)).long()
    base = (torch.bincount(y, minlength=k) + 1.) / (n + k)
    Y, out = torch.nn.functional.one_hot(y, k).float() - base, []
    I = torch.tensor(NOISES)[:, None, None] * torch.eye(n)
    for u in U.split(chunk):
        q = torch.cdist(u, u) ** 2
        K = torch.stack([torch.exp(-q / (2 * w * w)) for w in WIDTHS], 1)[:, :, None] + I
        c = torch.linalg.cholesky(K)
        s = torch.linalg.solve_triangular(c, Y.expand(*c.shape[:3], -1, -1), upper=False)
        fit = (s ** 2).sum((-1, -2)).clamp(min=1e-6)
        out.append((-.5 * (k - 1) * (2 * c.diagonal(dim1=-1, dim2=-2).log().sum(-1) + n * (fit / (n * (k - 1))).log())).flatten(1).logsumexp(1))
    return torch.cat(out)


def standard(U, m):
    """[H, rows, q], units of the first m rows"""
    return ((U - U[:, :m].mean(1, keepdim=True)) / (U[:, :m].std(1, keepdim=True) + 1e-6)).clamp(-6, 6)


def forecast(U, l, y, k, ask, most=10, least=.02):
    """Hypotheses U [H, rows, q] with log weights l, the first len(y) rows labelled -> probabilities at ``ask``"""
    w = torch.softmax(l, 0).numpy()
    o = np.argsort(-w)[:most]
    n, P = len(y), 0
    w = w[o] / w[o].sum()
    for i, (a, j) in enumerate(zip(w, o)):
        if a > least or not i:
            V = U[j].numpy()
            P = P + a * SH.readout(V[:n], np.asarray(y), k, V[ask])
    return P / P.sum(1, keepdims=True)
