"""Everything ordinary that can infer a missing operation from paid replies, with the decoder and the buyer's rule of the investigator (round 43, R000067/F115): inventor.decode, inventor.worth
  Lib        N operations of the experience (random waves); evidence = their probability of the labels bought
  buy        rows chosen by the list: ``lots`` as the investigator's, or (1,) * 48 = one label at a time
  listed     mixture over the whole list or its likeliest 512        process   Gaussian process on the unknown function, elliptical slices
  tie        equal point functions get equal scores on both paths"""
import math
from types import SimpleNamespace

import torch

from swm2.v3gpu import inventor as I
import absent as A


class Lib(A.Waves):
    def every(self, x, i):
        """Functions i (one list for all problems) at x [B, n, 2] -> [B, len(i), n]"""
        h = torch.sin(torch.einsum("bnd,kwd->bknw", x, self.W[i]) + self.p[i][None, :, None])
        return ((torch.einsum("bknw,kw->bkn", h, self.o[i]) - self.m[i][None, :, None]) / self.s[i][None, :, None]).clamp(-4, 4)

    def own(self, x, h):
        """Functions h [B, K] of every problem at x [B, n, 2] -> [B, K, n]"""
        v = torch.sin(torch.einsum("bnd,bkwd->bknw", x, self.W[h]) + self.p[h][:, :, None])
        return ((torch.einsum("bknw,bkw->bkn", v, self.o[h]) - self.m[h][..., None]) / self.s[h][..., None]).clamp(-4, 4)


def rows(D, at):
    """What was bought: points, curves, labels"""
    r = torch.arange(len(at), device=at.device)[:, None]
    return SimpleNamespace(x=D.x[r, at], curves=D.curves[r, at], y=D.y[r, at], k=D.k)


def true(p, y):
    return p.gather(3, y[:, None, :, None].expand(-1, p.shape[1], -1, 1))[..., 0]


def proof(lib, N, b, chunk=4096):
    """Log probability of every bought label under every listed function: [B, N, n]"""
    return torch.cat([true(I.decode(lib.every(b.x, i), b.curves, b.k), b.y) for i in torch.arange(N, device=b.y.device).split(chunk)], 1)


def gumbel(shape, g):
    return -torch.log(-torch.log(torch.rand(shape, device="cuda", generator=g).clamp(1e-20, 1 - 1e-7)))


def drawn(w, K, g):
    """K of the N hypotheses with log weights w [.., N], drawn without replacement by their weights, and log weights that make every mixture of them right on average (Gumbel keys, inclusion probabilities). The K LIKELIEST are no sample: with few
    labels thousands are about as likely, and the likeliest are a lucky tail"""
    if K >= w.shape[-1]:
        return torch.arange(w.shape[-1], device=w.device).expand(w.shape), w
    v, i = (w + gumbel(w.shape, g)).topk(K + 1, -1)
    a, cut = w.gather(-1, i[..., :K]), v[..., K:]
    return i[..., :K], a - torch.log(-torch.expm1(-torch.exp(a - cut)))


@torch.no_grad()
def buy(D, lib, N, trust, lots, top=512, seed=0, way="drawn"):
    B, M = D.y.shape
    g, w, free, out = torch.Generator("cuda").manual_seed(seed), torch.zeros(B, N, device="cuda"), torch.ones(B, M, dtype=torch.bool, device="cuda"), []
    for lot in lots:
        v, h = w.topk(top, 1) if way == "likeliest" else drawn(w, top, g)[::-1]
        j = I.worth(I.decode(lib.own(D.x, h), D.curves, D.k), v, I.decode(lib.own(D.z, h), D.asked, D.k), free, lot, g)
        free.scatter_(1, j, False), out.append(j)
        w = w + trust * proof(lib, N, rows(D, j)).sum(2)
    return torch.cat(out, 1)


@torch.no_grad()
def listed(D, b, lib, N, want, chunk=2048, top=512):
    """``want``: (labels m, trust, way); way "whole": the exact mixture over the WHOLE list, "likeliest": over its 512 likeliest only -> {want: log probabilities of the questions [B, Q, C]}"""
    E, out = proof(lib, N, b).cumsum(2), {}
    whole = [q for q in want if q[2] == "whole"]
    if whole:
        w = torch.stack([torch.softmax(E[..., m - 1] * t, 1) for m, t, _ in whole], 2)       # [B, N, J]
        tot = 0
        for i in torch.arange(N, device="cuda").split(chunk):
            tot = tot + torch.einsum("bnj,bnqc->bjqc", w[:, i], I.decode(lib.every(D.z, i), D.asked, D.k).exp())
        out.update({q: tot[:, j].clamp(min=1e-12).log() for j, q in enumerate(whole)})
    for m in {q[0] for q in want if q[2] == "likeliest"}:
        v, h = E[..., m - 1].topk(min(top, N), 1)
        l = I.decode(lib.own(D.z, h), D.asked, D.k)
        for q in want:
            if q[0] == m and q[2] == "likeliest":
                out[q] = torch.logsumexp(l + torch.log_softmax(v * q[1], 1)[..., None, None], 1)
    return out


@torch.no_grad()
def process(D, b, width, trust, AT, chains=24, steps=300, burn=150, inner=8, seed=0):
    """As absent.process, with the common decoder. All numbers of replies at once"""
    B, M, J, g = *b.y.shape, len(AT), torch.Generator("cuda").manual_seed(seed)
    x = torch.cat([b.x, D.z], 1)
    K = torch.exp(-torch.cdist(x, x).square() / (2 * width ** 2)).double()
    R = torch.linalg.cholesky(K[:, :M, :M] + 1e-3 * torch.eye(M, device="cuda"))
    W = torch.cholesky_solve(K[:, :M, M:], R)
    sd, W, R = (1 - (K[:, :M, M:] * W).sum(1)).clamp(min=1e-6).sqrt().float(), W.float(), R.float()
    seen = (torch.arange(M, device="cuda")[None] < torch.tensor(AT, device="cuda")[:, None]).float()[None, :, None]
    draw = lambda: (torch.randn(B, J * chains, M, device="cuda", generator=g) @ R.transpose(1, 2)).view(B, J, chains, M)
    like = lambda f: trust * (true(I.decode(f.flatten(1, 2), b.curves, b.k), b.y).view_as(f) * seen).sum(3)
    rand = lambda: torch.rand(B, J, chains, device="cuda", generator=g)
    f, tot, n = draw(), None, 0
    now = like(f)
    for t in range(steps):
        nu, bar, a = draw(), now + torch.log(rand()), rand() * 2 * math.pi
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), f, now
        for _ in range(inner):
            c = f * torch.cos(a)[..., None] + nu * torch.sin(a)[..., None]
            v = like(c)
            ok = todo & (v > bar)
            new, val, todo = torch.where(ok[..., None], c, new), torch.where(ok, v, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        f, now = new, val
        if t >= burn and t % 10 == 9:
            q = f.flatten(1, 2) @ W + sd[:, None] * torch.randn(B, J * chains, D.z.shape[1], device="cuda", generator=g)
            l = torch.logsumexp(I.decode(q, D.asked, D.k).view(B, J, chains, -1, I.C), 2)
            tot, n = l if tot is None else torch.logaddexp(tot, l), n + chains
    return {m: tot[:, j] - math.log(n) for j, m in enumerate(AT)}


def mixed(a, b, s):
    return a if s == 1 else b if s == 0 else torch.logaddexp(a + math.log(s), b + math.log(1 - s))


@torch.no_grad()
def tie(D, lib, N):
    """The same eight functions with the same weights through the list's path and through the investigator's scoring"""
    B = len(D.k)
    g = torch.Generator("cuda").manual_seed(1)
    h, w = torch.randint(N, (B, 8), device="cuda", generator=g), torch.log_softmax(torch.randn(B, 8, device="cuda", generator=g).double(), 1)
    d = SimpleNamespace(**{k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in vars(D).items()})
    u = lib.own(D.z, h).double()
    a = torch.logsumexp(I.decode(u, d.asked, d.k) + w[..., None, None], 1).gather(2, D.asked_y[..., None])[..., 0]
    f = torch.cat([u[..., None], torch.zeros(*u.shape, I.RANK, device="cuda", dtype=torch.float64)], 3)
    b = I.scores(f, w, d, I.draws(B, 8, 4, "cuda", g).double(), shared=True)
    return float((a - b).abs().max())
