"""A learned maker of operations: u(x) = net(x; z), z a short normal code, either sign. What the operations of a kind have in common is not where they vary around a mean (``manner.py``, a covariance) but how they are made; the maker is
learned from the labels of past problems alone, by the probability it gives to all labels of a problem together (many codes drawn from the prior, no code is ever told). A new operation: many codes, weighed by what they say of the labels"""
import copy

import numpy as np
import torch

from .kinds import BINS, C
from .manner import blurred, fits, heard, part

ROUGH = (0., .3, .7, 1.4)                                                                    # how far an operation may lie from what the maker can make, in units of the operation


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
        self.rough = torch.nn.Parameter(torch.tensor([1., 1., 0., 0.]))
        self.o, self.c = torch.nn.Parameter(torch.randn(width, generator=g) * width ** -.5), torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, z):
        """x [B, n, 2], z [B, S, z] (or [1, S, z]) -> [B, S, n]"""
        h = x[:, None]
        for W, b, S, A in zip(self.W, self.b, self.S, self.A):                               # the code turns the gains and the thresholds of every layer
            h = torch.sin((h @ W + b) * (1 + z @ S)[:, :, None] + (z @ A)[:, :, None])
        return h @ self.o + self.c


def tongues(cu):
    """Curves [..., BINS] for an operation that is only roughly what the maker makes -> [4, ..., BINS]"""
    return torch.stack([blurred(cu.reshape(-1, 1, BINS), s).reshape(cu.shape) if s else cu for s in ROUGH])


def said(M, x, cu, z):
    """Log probability of all labels of a problem under every code, either sign, every roughness: x [B, n, 2], cu [4, B, n, BINS], z [B, S, z] -> [B, S, 2, 4] with their priors"""
    u = M(x, z)
    l = torch.stack([torch.stack([fits(v, c).clamp(min=1e-5).log().sum(-1) for c in cu], -1) for v in (u, -u)], 2)
    return l + torch.log_softmax(M.rough, 0) - np.log(2)


def moved(M, x, cu, z, l, steps, g):
    """Elliptical slices of the codes, sign and roughness summed out: z [B, K, z], l [B, K]. A code not placed after eight tries stays"""
    for _ in range(steps):
        e, h = torch.randn(z.shape, generator=g), l + torch.rand(l.shape, generator=g).log()
        a = torch.rand(l.shape, generator=g) * 2 * np.pi
        lo, hi, todo = a - 2 * np.pi, a.clone(), torch.ones(l.shape, dtype=torch.bool)
        for _ in range(8):
            q = z * torch.cos(a)[..., None] + e * torch.sin(a)[..., None]
            m = said(M, x, cu, q).flatten(2).logsumexp(-1)
            ok = todo & (m > h)
            z, l = torch.where(ok[..., None], q, z), torch.where(ok, m, l)
            todo = todo & ~ok
            if not todo.any():
                break
            lo, hi = torch.where(todo & (a < 0), a, lo), torch.where(todo & (a >= 0), a, hi)
            a = torch.where(todo, lo + torch.rand(l.shape, generator=g) * (hi - lo), a)
    return z, l


@torch.no_grad()
def forecast(M, D, labels, ask, seed=0, codes=4096, batch=8, keep=64, steps=12):
    """-> probabilities [B, q, C]: codes of the prior weighed by the labels heard, the likely ones moved on"""
    g, x, out = torch.Generator().manual_seed(seed), torch.as_tensor(D["x"]), []
    for b in range(0, len(x), batch):
        i = slice(b, b + batch)
        n = len(x[i])
        cq = tongues(torch.as_tensor(D["curves"][i][:, ask]))                                # [4, b, q, C, BINS]
        if labels:
            cu = tongues(heard({q: D[q][i] for q in ("y", "curves")}, slice(0, labels)))
            z = torch.randn(1, codes, M.z, generator=g)
            l = said(M, x[i, :labels], cu, z).flatten(2).logsumexp(-1)
            at = torch.multinomial(torch.softmax(l, 1), keep, replacement=True, generator=g)
            z, l = moved(M, x[i, :labels], cu, z[0][at], l.gather(1, at), steps, g)
            w = torch.softmax(said(M, x[i, :labels], cu, z).flatten(2), -1).reshape(n, keep, 2, len(ROUGH)) / keep
        else:
            z = torch.randn(1, 4 * keep, M.z, generator=g).expand(n, -1, -1)
            w = (torch.softmax(M.rough, 0) / 2 / z.shape[1]).expand(n, z.shape[1], 2, -1)
        u = M(x[i, ask], z)
        out.append(torch.stack([sum((fits(v, cq[j, :, :, c]) * w[:, :, s, j, None]).sum(1) for s, v in enumerate((u, -u)) for j in range(len(ROUGH))) for c in range(C)], 2))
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
    ex = lambda: float(losses(forecast(M, O, n // 2, slice(n // 2, n), seed=1, codes=2048, steps=6), O, slice(n // 2, n)).mean())
    x, cu = torch.as_tensor(D["x"][:, :n]), tongues(heard(D, slice(0, n)))
    o, g = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=decay), torch.Generator().manual_seed(seed)
    book, best, run = [(0, ex())], None, []
    for t in range(1, steps + 1):
        for q in o.param_groups:
            q["lr"] = lr * min(1, t / 50) * (.51 + .49 * np.cos(np.pi * t / steps))
        i = own[torch.randint(len(own), (batch,), generator=g).numpy()]
        with torch.enable_grad():
            l = said(M, x[i], cu[:, i], torch.randn(batch, codes, M.z, generator=g)).flatten(1)
            s = -(torch.logsumexp(l, 1) - np.log(codes)).mean() / n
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
