"""Directions of its own: a learner that finds out, from problem to problem of one origin, along which directions of the inputs anything ever happens, and thinks in these directions from then on.

  propose    after a problem: how do the forecasts of the believed explanations change with the inputs? The mean outer product of these changes [D, D] says which directions the explanation used
  retain     the products of all problems of the origin, each with weight one, in RAW units (every problem has scales of its own; the matrix is carried over exactly)
  retrieve   its eigenvectors become new coordinates of the next problem, its eigenvalues first expectations of how much each of them matters (a small trained function)
  validate   hypotheses in the new coordinates compete with the same hypotheses in the given ones, by leave-one-out forecasts of the first eight rows and every later forecast
  revise     in the new coordinates the scales go on being revised; the next outer product is taken from both populations as far as they are believed

Nothing says "rotation", names a number of directions, or prefers the given axes. Given by people: that a direction is a linear combination of inputs, and that the change of a forecast shows what it uses."""
import math

import numpy as np
import torch
import torch.nn as nn

from . import memory as ME
from . import relations as RE


def turned(ep, V):
    """The problem in the coordinates V [B, D, D] (columns are directions)"""
    return dict(ep, X=ep["X"] @ V, Xq=ep["Xq"] @ V)


def course(m, f, ep, cuts, tau, sharp, graph=False):
    """One population through one problem -> per cut (forecasts of the questions [B, K, q, C], evidence so far [B, K]), final state. No population influences another one."""
    out, old, e = [], 0, 0.0
    for c in cuts:
        if old:
            lp = m.forecast(f, R, ep["X"][:, old:c])
            e = e + tau * torch.gather(lp, 3, ep["y"][:, None, old:c, None].expand(-1, m.K, -1, 1))[..., 0].sum(2)
        R = m.rows(ep["X"][:, :c], ep["y"][:, :c], ep["k"])
        if not old:
            e = sharp * c * ME.score(m, f, R)
        for t in range(m.first if not old else m.again):
            f = m.revise(f, R, graph, None, t)
        out.append((m.forecast(f, R, ep["Xq"]), e))
        old = c
    return out, f, R


def used(m, f, R, w):
    """Mean outer product of the changes of the believed forecast with the inputs, at the known rows [B, D, D], trace one. In the coordinates of R"""
    X = R["X"].detach().clone().requires_grad_(True)
    f = {q: v.detach() for q, v in f.items()}
    with torch.enable_grad():
        S, A = m.solve(f, R)
        d = R["X"][:, :, None] - X[:, None]
        G = m.similar(f, (d.abs(), d * d), R["X"][:, :, None] * X[:, None])
        z = (A.detach() @ G).transpose(2, 3) @ R["Y"][:, None]         # scores [B, K, n, C]
        z = (z * w[:, :, None, None]).sum(1)
        out = 0
        for c in range(z.shape[-1]):
            g = torch.autograd.grad(z[..., c].sum(), X, retain_graph=True)[0]                # row i of the questions only feels its own inputs
            out = out + g.transpose(1, 2) @ g
    return out / out.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)[:, None, None]


class Factors(nn.Module):
    def __init__(self, K=6, M=3):
        super().__init__()
        self.cfg = dict(K=K, M=M)
        self.K, self.M = K, M
        self.start = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 2 * K * M + K))
        self.whole = nn.Linear(2, K * M + K)
        self.prior = nn.Parameter(torch.zeros(3))                                            # share of the new coordinates: constant, number of problems, how concentrated the directions are
        self.sharp = nn.Parameter(torch.zeros(()))
        for l in (self.start[-1], self.whole):
            nn.init.normal_(l.weight, 0, 0.01)
            nn.init.zeros_(l.bias)

    def coordinates(self, G, sd, t):
        """Mean product G [B, D, D] in raw units and the scales of the new problem -> directions [B, D, D], eigenvalues against their mean, largest first"""
        S = G * sd[:, :, None] * sd[:, None]
        S = S / S.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)[:, None, None]
        l, V = torch.linalg.eigh(S.double() + 1e-9 * torch.eye(S.shape[-1], dtype=torch.float64))
        return V.flip(-1).to(G.dtype), l.flip(-1).to(G.dtype).clamp(min=1e-6)

    def expect(self, m, l, d, t):
        """First expectations in the new coordinates"""
        B, D = l.shape
        s = m.start(B)
        n = torch.full((B, D), math.log(1 + t) / 2)
        x = torch.stack([(l * d[:, None]).log() / 5, l * 3, torch.arange(D)[None].expand(B, -1) / D, n], -1)
        o = self.start(x)
        a, b = o[..., :self.K * self.M].transpose(1, 2).view(B, self.K, self.M, D), o[..., self.K * self.M:2 * self.K * self.M].transpose(1, 2).view(B, self.K, self.M, D)
        few = 1 / (l ** 2).sum(1)                                                            # how many directions carry the changes
        g = self.whole(torch.stack([few.log() / 2, n[:, 0]], -1))
        c = lambda z: z.clamp(-9, 3)
        return dict(s, a=c(s["a"] + a), s=c(s["s"] + b), l=c(s["l"] + o[..., -self.K:].transpose(1, 2)), part=(s["part"] + g[:, :self.K * self.M].view(B, self.K, self.M)).clamp(-6, 3),
                    noise=(s["noise"] + g[:, self.K * self.M:]).clamp(-5, 3)), few


class Shared:
    """One linear map of the raw inputs for all problems of an origin, found at rest: after every problem some steps on the summed leave-one-out scores of the newest problem and a sample of earlier ones, each
    explained from the untouched first expectations. ``again``: the map starts from the given axes at every rest (what is kept is the raw rows); otherwise it is carried on, with or without its moments.
    A map that is carried on also carries the noise of its first problems: 0.57 of the true directions after 12 problems against 0.66 for a new start with the same work."""

    def __init__(self, B, D, steps=24, lr=0.03, chunk=6, seed=0, again=True, keep_moments=True):
        self.again = again
        self.W, self.size, self.n, self.past = torch.eye(D)[None].repeat(B, 1, 1), None, 0, []
        self.m1, self.m2 = torch.zeros(B, D, D), torch.zeros(B, D, D)
        self.steps, self.lr, self.chunk, self.keep, self.r = steps, lr, chunk, keep_moments, np.random.default_rng((8, seed))
        self.work = 0

    def rest(self, m, ep):
        self.past.append(ep)
        T, size = len(self.past), (sum(p["sd"] for p in self.past) / len(self.past)).clamp(min=1e-6)
        if self.again:
            self.W = torch.eye(size.shape[1])[None].repeat(len(size), 1, 1)
        elif self.size is not None:
            self.W = self.W * (size / self.size)[:, :, None]                                 # the same map of the raw inputs
        self.size, self.live = size, torch.stack([p["sd"] > 0 for p in self.past]).any(0).float()
        if self.again or not self.keep:
            self.m1, self.m2, self.n = torch.zeros_like(self.m1), torch.zeros_like(self.m2), 0
        f = {q: v.detach() for q, v in m.start(len(self.W)).items()}
        for _ in range(self.steps):
            use = [T - 1] + list(self.r.choice(T - 1, min(self.chunk, T) - 1, replace=False)) if T > 1 else [0]
            W = self.W.clone().requires_grad_(True)
            with torch.enable_grad():
                l = 0
                for i in use:
                    p = self.past[i]
                    l = l - ME.score(m, f, m.rows((p["X"] * (p["sd"] / size)[:, None]) @ (W * self.live[:, :, None] * self.live[:, None]), p["y"], p["k"])).sum() / len(use)
                g = torch.autograd.grad(l, W)[0]
            self.n, self.work = self.n + 1, self.work + len(use)
            self.m1, self.m2 = 0.9 * self.m1 + 0.1 * g, 0.999 * self.m2 + 0.001 * g * g
            self.W = self.W - self.lr * (self.m1 / (1 - 0.9 ** self.n)) / ((self.m2 / (1 - 0.999 ** self.n)).sqrt() + 1e-8)
        return self.metric(f)

    def metric(self, f):
        """What the map makes of the raw inputs, weighted by what the first expectations make of its outputs [B, D, D], trace one"""
        am = ((f["part"].exp()[..., None] * (f["a"].exp() + f["s"].exp())).sum(2) + f["l"].exp()).mean(1)
        Q = self.W * self.live[:, :, None] * self.live[:, None] / self.size[:, :, None]
        M = Q @ torch.diag_embed(am) @ Q.transpose(1, 2)
        return M / M.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)[:, None, None]


def rehearsed(m, past, steps=60, lr=(0.03, 0.1)):
    """The strong rival that keeps every raw row of every earlier problem: one linear map of the raw inputs and the forms of all hypotheses, fitted together by Adam on the summed leave-one-out scores"""
    B, D = past[0]["sd"].shape
    f = m.start(B)
    v = {q: f[q].detach().clone().requires_grad_(True) for q in RE.FORM}
    live = torch.stack([p["sd"] > 0 for p in past]).any(0).float()
    size = (sum(p["sd"] for p in past) / len(past)).clamp(min=1e-6)
    W = (torch.eye(D)[None].expand(B, D, D) * 1.0).clone().requires_grad_(True)
    o = torch.optim.Adam([dict(params=[W], lr=lr[0]), dict(params=list(v.values()), lr=lr[1])])
    with torch.enable_grad():
        for _ in range(steps):
            l = 0
            for p in past:
                Z = (p["X"] * (p["sd"] / size)[:, None]) @ (W * live[:, :, None] * live[:, None])
                l = l - ME.score(m, dict(f, **v), dict(m.rows(Z, p["y"], p["k"]))).sum()
            o.zero_grad()
            l.backward()
            o.step()
            with torch.no_grad():
                for q in "asl":
                    v[q].clamp_(-9, 3)
    return (W * live[:, :, None] * live[:, None]).detach(), size, dict({q: x.detach() for q, x in v.items()}, h=f["h"])


def live_through(m, fa, probs, cuts=(8, 16, 32), graph=False, arm="memory", truth=None):
    """``arm``: "none"; "memory"; "axes" (only the diagonal is kept: how much every given input matters); "shuffled" (the directions of another life); "once" (what the first problem showed, never revised);
    "turns" (the directions without their amounts); "rehearsed" (no directions kept: a map refitted on every raw row of all earlier problems); "told" (privileged: the true directions, ``truth`` [B, D, D] in raw units). -> losses [T][cuts] [B], shares of the new coordinates, mean products"""
    G, L, shares, seen = None, [], [], []
    w0 = torch.log_softmax(m.w0, 0)[None]
    for t, ep in enumerate(probs):
        B, D = ep["sd"].shape
        pops = [(ep, m.start(B), w0.expand(B, -1), None)]
        now = truth if arm == "told" else None if arm == "rehearsed" else G
        if arm == "rehearsed" and t:
            W, size, f = rehearsed(m, probs[:t])
            pops.append((dict(ep, X=(ep["X"] * (ep["sd"] / size)[:, None]) @ W, Xq=(ep["Xq"] * (ep["sd"] / size)[:, None]) @ W), f, w0.expand(B, -1), None))
        if now is not None and arm != "none":
            now = now.roll(1, 0) if arm == "shuffled" else torch.diag_embed(now.diagonal(dim1=1, dim2=2)) if arm == "axes" else now
            V, l = fa.coordinates(now, ep["sd"], t)
            if arm == "turns":
                l = torch.full_like(l, 1 / D)
            f, few = fa.expect(m, l, (ep["sd"] > 0).sum(1).float(), t if arm != "told" else 8)
            p = fa.prior[0] + fa.prior[1] * math.log(1 + t) + fa.prior[2] * few.log()
            pops.append((turned(ep, V), f, w0 + p[:, None], V))
        ran = [course(m, f, e, cuts, m.tau.exp(), fa.sharp.exp() if fa is not None else 1.0, graph) for e, f, _, _ in pops]
        row, sh = [], []
        for i in range(len(cuts)):
            lw = torch.log_softmax(torch.cat([w + r[0][i][1] for (_, _, w, _), r in zip(pops, ran)], 1), 1)
            row.append(-RE.right(torch.logsumexp(torch.cat([r[0][i][0] for r in ran], 1) + lw[:, :, None, None], 1), ep["yq"]).mean(1))
            sh.append(lw[:, m.K:].exp().sum(1))
        L.append(row)
        shares.append(sh)
        if arm in ("none", "told", "rehearsed") or (arm == "once" and G is not None):
            continue
        g = 0
        for j, ((_, _, _, V), (_, f, R)) in enumerate(zip(pops, ran)):
            w = lw[:, j * m.K:(j + 1) * m.K].exp().detach()
            u = used(m, f, R, w / w.sum(1, keepdim=True).clamp(min=1e-9))
            g = g + w.sum(1)[:, None, None] * (u if V is None else V @ u @ V.transpose(1, 2))
        inv = torch.where(ep["sd"] > 0, 1 / ep["sd"].clamp(min=1e-9), 0.0)
        g = g * inv[:, :, None] * inv[:, None]                                               # raw units
        g = (g / g.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)[:, None, None]).detach()
        G = g if G is None else (G * t + g) / (t + 1)
        seen.append(G)
    return L, shares, seen


def true_directions(doms, D):
    """For diagnosis: projection on the directions that matter, raw units"""
    out = torch.zeros(len(doms), D, D)
    for b, d in enumerate(doms):
        Q = torch.as_tensor(d["turn"])[d["active"]]                                          # hidden quantity i of a row x is x @ Q[i]
        P = Q.T @ Q
        out[b, :d["d"], :d["d"]] = (P / P.trace()).float()
    return out


def caught(G, doms):
    """Share of the leading directions of G (as many as truly matter) that lies in the true subspace [B]; chance is m / d"""
    out = []
    for g, d in zip(G, doms):
        n, k = d["d"], len(d["active"])
        V = torch.linalg.eigh(g[:n, :n].double())[1][:, -k:]
        out.append(float(((torch.as_tensor(d["turn"])[d["active"]] @ V) ** 2).sum() / k))
    return out
