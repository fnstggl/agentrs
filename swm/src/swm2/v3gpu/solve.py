"""The other learning procedure of a child: nothing descends. A graph with ``E`` independent starts of its weights is a set of features; what follows from the rows is one linear solve, and the forecast of
every row by the others comes with it in closed form (AR31-01, found by both workers). No row has to be held back.

    features   last vectors of E starts, start = written mean + written spread x ordinary random weights; standardised by the rows that were bought
    likeness   half linear, half radial
    forecast   ridge, for every pair of ``LAM`` (ridge) and ``TAU`` (sharpness); the pairs are mixed by their own leave-one-out score, half the rows counted

``Fit.pull`` carries a derivative by the answers and the leave-one-out scores back to the written means and spreads, through the solve and the hand-written backward pass of ``Plan``."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import learn as LE

LAM, TAU, C, EPS, SURE = (0.03, 0.3, 3.0), (1.0, 2.0, 4.0, 8.0), 4, 1e-3, 0.5
SCALE = LE.FIELDS.index("scale")


def cost(flops, n, starts, q=0):
    """Floating point operations of one fit with n rows and of q answers. ``flops``: of the graph for one row."""
    n = n if torch.is_tensor(n) else torch.tensor(float(n), device=flops.device)
    n, D = n.float(), starts * G.H
    return starts * flops * (n + q) + 4 * D * n * (n + q) + len(LAM) * (n ** 3 + 4 * C * n * (n + q))


def starts(key, E, name, made=None, rule=None):
    """[G * E] weights: written mean + written spread x ordinary random weights. The last linear layer hands the features through."""
    M = len(key)
    P = G.fresh(KE.sub(key, E), C, name)
    up = lambda v: v.repeat_interleave(E, 0)
    out = {}
    for k, v in P.items():
        if k in ("O", "Ob"):
            continue
        if rule is not None:
            v = v * up(rule[k][..., SCALE]).reshape(*v.shape[:2], *(1,) * (v.dim() - 2))
        out[k] = v if made is None else v + up(made[k])
    out["O"] = torch.eye(G.H, device=key.device).expand(M * E, 1, G.H, G.H)
    out["Ob"] = torch.zeros(M * E, 1, G.H, device=key.device)
    return G.Params({k: out[k] for k in G.shapes(C)})


def solve(F, Q, y, on, classes):
    """F [G, n, D] features of the rows, of which ``on`` [G, n] are there; Q [G, q, D] features of questions; y [G, n]; classes [G, C].
    -> (leave-one-out log probabilities [G, n, C], answers [G, q, C], leave-one-out score of the truth [G])"""
    n = F.shape[1]
    m = on[..., None].to(F.dtype)
    many = m.sum(1, keepdim=True)
    mu = (F * m).sum(1, keepdim=True) / many
    var = ((F - mu) ** 2 * m).sum(1, keepdim=True) / many
    s = (var + 1e-4 * mu ** 2 + 1e-6).sqrt()
    size = (var / s ** 2).sum(2, keepdim=True).clamp(min=1e-3).sqrt()                        # one row is of size one on average, however many features say something
    f = lambda x: ((x - mu) / s).clamp(-6, 6) / size
    A, W = f(F) * m, f(Q)
    both, mm = torch.cat([A, W], 1), torch.cat([m, torch.ones_like(W[..., :1])], 1) @ m.transpose(1, 2)
    lin = both @ A.transpose(1, 2)
    d2 = ((both ** 2).sum(2)[:, :, None] + (A ** 2).sum(2)[:, None] - 2 * lin).clamp(min=0)
    K = 0.5 * (lin + torch.exp(-0.5 * d2)) * mm                                              # 32 bits are enough: the diagonal is about one and the smallest ridge .03
    k = classes.sum(1)[:, None, None].to(K.dtype)
    Y = (torch.nn.functional.one_hot(y, C).to(K.dtype) - classes[:, None] / k) * m
    I = torch.eye(n, device=F.device, dtype=K.dtype)
    say = lambda z: torch.log(torch.softmax(z.masked_fill(~classes[:, None], -1e9), -1) * (1 - EPS) + EPS * classes[:, None] / k + 1e-30)
    own, new = [], []
    for lam in LAM:
        V = torch.cholesky_inverse(torch.linalg.cholesky(K[:, :n] + lam * I))
        a = V @ Y
        z, q = Y - a / torch.diagonal(V, dim1=1, dim2=2)[..., None], K[:, n:] @ a
        for tau in TAU:
            own.append(say(z * tau))
            new.append(say(q * tau))
    own, new = torch.stack(own, 1), torch.stack(new, 1)                                       # [G, pairs, rows, C]
    t = (own.gather(3, y[:, None, :, None].expand(-1, own.shape[1], -1, -1))[..., 0] * m[:, None, :, 0]).sum(2)
    w = torch.log_softmax(SURE * t, 1)[..., None, None]
    own, new = torch.logsumexp(w + own, 1), torch.logsumexp(w + new, 1)
    return own.float(), new.float(), ((own.gather(2, y[..., None])[..., 0] * m[..., 0]).sum(1) / many[:, 0, 0]).float()


class Fit:
    """Graphs ``g`` of the problems ``prob``, fitted to the rows (X, y, on) [problems, n]; ``Q`` [problems, q]: rows to be answered. ``chunk``: graphs solved at once.
    own [G, n, C] forecasts of every row by the others; said [G, q, C] answers; score [G] mean log probability of the truth, left out; work [G]."""

    def __init__(self, g, prob, X, y, on, classes, key, name, Q, made=None, rule=None, E=4, plan=None, grad=False, chunk=512):
        self.E, self.G, self.chunk = E, len(g), chunk
        i = torch.arange(self.G, device=X.device).repeat_interleave(E)
        self.many = G.Plan(g.pick(i), prob[i], len(X), check=False)
        self.plan = plan or SimpleNamespace(flops=self.many.flops[::E], size=self.many.size[::E])     # every start is the same graph
        self.key, self.name, self.n, self.args = key, name, X.shape[1], (y[prob], on[prob], classes[prob])
        with torch.no_grad():
            self.P = starts(key, E, name, None if made is None else {k: v.detach() for k, v in made.items()}, None if rule is None else {k: v.detach() for k, v in rule.items()})
            z, heap, h = self.many.forward(self.P, torch.cat([X, Q], 1), keep=True)
            self.heap, self.h = (heap, h) if grad else (None, None)
            self.bad = ~torch.isfinite(z) | (z.abs() > 1e3)
            self.H = torch.nan_to_num(z, 0, 0, 0).clamp(-1e3, 1e3).view(self.G, E, -1, G.H).transpose(1, 2).flatten(2)      # [G, rows + questions, E * H]
            r = [self._solve(self.H, a) for a in range(0, self.G, chunk)]
        self.own, self.said, self.score = (torch.cat([x[j] for x in r]) for j in range(3))
        self.work = cost(self.plan.flops, on.sum(1)[prob], E)

    def _solve(self, H, a):
        b, n = slice(a, a + self.chunk), self.n
        return solve(H[b][:, :n], H[b][:, n:], *(v[b] for v in self.args))

    def pull(self, loss):
        """``loss``(said [G, q, C], score [G]) -> number. -> its value and the derivative by the weights of every start [G * E, ..]."""
        with torch.enable_grad():
            said, score = self.said.detach().requires_grad_(), self.score.detach().requires_grad_()
            L = loss(said, score)
            ds, dc = torch.autograd.grad(L, [said, score], allow_unused=True)
            ds, dc = (torch.zeros_like(v) if d is None else d for v, d in ((said, ds), (score, dc)))
            out = []
            for a in range(0, self.G, self.chunk):
                b = slice(a, a + self.chunk)
                x = self.H[b].detach().requires_grad_()
                n = self.n
                _, s, c = solve(x[:, :n], x[:, n:], *(v[b] for v in self.args))
                out.append(torch.autograd.grad((s * ds[b]).sum() + (c * dc[b]).sum(), x)[0])
        gz = torch.nan_to_num(torch.cat(out), 0, 0, 0).view(self.G, -1, self.E, G.H).transpose(1, 2).flatten(0, 1).masked_fill(self.bad, 0)
        return L.detach(), self.many.backward(self.P, self.heap, self.h, gz)

    def written(self, D, made, rule, clip=1.0):
        """A number whose derivative by the written means and spreads is ``D`` (from ``pull``), the derivative of every graph clipped to norm ``clip``."""
        part = [k for k in D if k not in ("O", "Ob")]
        R = G.fresh(KE.sub(self.key, self.E), C, self.name)
        up = lambda v: v.unflatten(0, (self.G, self.E)).sum(1)
        dm = {k: torch.nan_to_num(up(D[k]), 0, 0, 0) for k in part}
        ds = {k: torch.nan_to_num(up((D[k] * R[k]).flatten(2).sum(2)), 0, 0, 0) for k in part}
        n = (sum(v.flatten(1).square().sum(1) for v in dm.values()) + sum(v.square().sum(1) for v in ds.values())).sqrt()
        c = (clip / n.clamp(min=1e-12)).clamp(max=1)
        L = sum(((rule[k][..., SCALE] * ds[k]).sum(1) * c).sum() for k in part)
        if made is not None:
            L = L + sum(((made[k] * dm[k]).flatten(1).sum(1) * c).sum() for k in part)
        return L, n


def blend(said, score, n, belief=None, sure=SURE):
    """[B, K, q] log probabilities of the truth, [B, K] leave-one-out scores, [B] rows -> log weights of the K graphs. ``belief``: what the investigator adds (log)."""
    w = sure * n[:, None] * score
    return torch.log_softmax(w if belief is None else w + belief, 1)
