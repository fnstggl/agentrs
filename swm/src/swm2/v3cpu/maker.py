"""A learned maker of operations: u(x) = net(x; z), z a short normal code, either sign. What the operations of a kind have in common is not where they vary around a mean (``manner.py``, a covariance) but how they are made; the maker is
learned from the labels of past problems alone, by the probability it gives to all labels of a problem together (many codes drawn from the prior, no code is ever told). A new operation: many codes, weighed by what they say of the labels"""
import copy

import numpy as np
import torch

from .kinds import BINS, C
from .manner import fits, heard, part


class Maker(torch.nn.Module):
    def __init__(self, z=6, width=48, layers=3, seed=0, start=1.):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        P = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g))
        self.z, self.width = z, width
        self.W = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2 if i == 0 else width, width, generator=g) * (start if i == 0 else width ** -.5)) for i in range(layers)])
        self.b = torch.nn.ParameterList([P(width) for _ in range(layers)])
        self.S = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(z, width, generator=g) * .3 / z ** .5) for _ in range(layers)])
        self.A = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(z, width, generator=g) / z ** .5) for _ in range(layers)])
        self.o, self.c = torch.nn.Parameter(torch.randn(width, generator=g) * width ** -.5), torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, z):
        """x [B, n, 2], z [B, S, z] (or [1, S, z]) -> [B, S, n]"""
        h = x[:, None]
        for W, b, S, A in zip(self.W, self.b, self.S, self.A):                               # the code turns the gains and the thresholds of every layer
            h = torch.sin((h @ W + b) * (1 + z @ S)[:, :, None] + (z @ A)[:, :, None])
        return h @ self.o + self.c


def said(M, x, cu, z):
    """Log probability of the labels' curves cu [B, n, BINS] under every code in either sign -> [B, 2 S, n], values [B, 2 S, n]"""
    u = M(x, z)
    u = torch.cat([u, -u], 1)
    return fits(u, cu).clamp(min=1e-5).log(), u


def forecast(M, D, labels, ask, seed=0, codes=4096, batch=8, best=512):
    """-> probabilities [B, q, C]: codes of the prior weighed by the labels heard"""
    g, x, cq, out = torch.Generator().manual_seed(seed), torch.as_tensor(D["x"]), torch.as_tensor(D["curves"]), []
    cu = heard(D, slice(0, labels)) if labels else None
    with torch.no_grad():
        for b in range(0, len(x), batch):
            i = slice(b, b + batch)
            z = torch.randn(1, codes, M.z, generator=g)
            if labels:
                l, _ = said(M, x[i, :labels], cu[i], z)
                l = l.sum(-1)
                w, at = l.topk(min(best, l.shape[1]), 1)
                w = torch.softmax(w, 1)
                n = z.shape[1]
                Z = z[0][at % n]                                                             # [b, best, z]
                u = M(x[i, ask], Z) * torch.where(at < n, 1., -1.)[..., None]
            else:
                u = M(x[i, ask], z[:, :best])
                u = torch.cat([u, -u], 1)
                w = torch.full(u.shape[:2], 1 / u.shape[1])
            out.append(torch.stack([(fits(u, cq[i, ask][:, :, c]) * w[..., None]).sum(1) for c in range(C)], 2))
    p = torch.cat(out)
    return (p / p.sum(-1, keepdim=True).clamp(min=1e-9)).numpy()


def losses(p, D, ask):
    y = D["y"][:, ask]
    return -np.log(np.maximum(np.take_along_axis(p, np.asarray(y)[..., None].astype(int), 2)[..., 0], 1e-6)).mean(1)


def schooled(D, steps=1500, codes=96, batch=48, lr=4e-3, seed=0, held=10, check=100, M=None, tell=None, decay=1e-4, **how):
    """Learn a maker from past problems. A tenth of them is only forecast (second half of the labels from the first) and says when to stop -> maker, book"""
    n, B = D["rows"], len(D["y"])
    own, off = np.array([i for i in range(B) if i % held]), np.array([i for i in range(B) if i % held == 0])
    O, M = part(D, off), copy.deepcopy(M) if M else Maker(seed=seed, **how)
    ex = lambda: float(losses(forecast(M, O, n // 2, slice(n // 2, n), seed=1, codes=2048), O, slice(n // 2, n)).mean())
    x, cu = torch.as_tensor(D["x"][:, :n]), heard(D, slice(0, n))
    o, g = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=decay), torch.Generator().manual_seed(seed)
    book, best, run = [(0, ex())], None, []
    for t in range(1, steps + 1):
        for q in o.param_groups:
            q["lr"] = lr * min(1, t / 50) * (.51 + .49 * np.cos(np.pi * t / steps))
        i = own[torch.randint(len(own), (batch,), generator=g).numpy()]
        with torch.enable_grad():
            l, _ = said(M, x[i], cu[i], torch.randn(batch, codes, M.z, generator=g))
            s = -(torch.logsumexp(l.sum(-1), 1) - np.log(l.shape[1])).mean() / n
            o.zero_grad()
            s.backward()
            torch.nn.utils.clip_grad_norm_(M.parameters(), 1.)
            o.step()
        run.append(float(s.detach()))
        if t % check == 0:
            book.append((t, ex(), round(float(np.mean(run[-check:])), 4)))
            if tell:
                tell(book[-1])
            if best is None or book[-1][1] < best[0]:
                best = (book[-1][1], copy.deepcopy(M))
    return best[1], book
