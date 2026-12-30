"""A kind of operation held as a way of MAKING operations (idea and first trial: the CPU worker's maker.py and DESIGN_MAKER.md, 22:08 UTC 2026-12-29; this version is mine, for the card).
u(x) = net(x; z), z a short normal code that turns gains and thresholds of every sine layer, either sign. Learned from the labels of past problems alone, by the probability of ALL labels of a problem together. The gradient of that probability is the
mean gradient over codes drawn from what the labels say of them (Fisher), so thousands of codes are heard without a gradient and only ``K`` drawn ones are learned from.
  Maker     the net       practise  -> the maker with the best forecast of held-out past problems       read / forecast  a new problem: ladder of temperatures, elliptical slices on the code"""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn

from . import inventor as I
from .span import fits, heard

ROUGH = (0., .3, .7, 1.4)                                                                    # how far an operation may be from what the code makes, at every row by itself (the CPU worker's addition, 23:08 UTC); its shares are learned


class Maker(nn.Module):
    def __init__(self, z=8, wide=96, layers=3, deep=0, start=1., rest=0, small=.1):
        super().__init__()
        n, self.z, self.wide, self.layers, self.rest = torch.randn, z + rest, wide, layers, rest       # rest: the last numbers of a code weigh a small smooth field, for what no short code holds (kind 1.2 after 48 labels)
        if rest:
            self.size, self.scale = nn.Parameter(torch.full((rest,), math.log(small))), 1.
            self.register_buffer("far", n(2, rest) / torch.tensor([.5, 1., 2.])[torch.randint(3, (rest,))]), self.register_buffer("turned", torch.rand(rest) * 2 * math.pi)
        self.W = nn.ParameterList([nn.Parameter(n(2 if i == 0 else wide, wide) * (start if i == 0 else wide ** -.5)) for i in range(layers)])
        self.b = nn.ParameterList([nn.Parameter(n(wide)) for _ in range(layers)])
        self.S, self.A = nn.Parameter(n(z, layers * wide) * .3 / z ** .5), nn.Parameter(n(z, layers * wide) / z ** .5)
        self.rough = nn.Parameter(torch.tensor([2., 0., 0., 0.]))
        self.o, self.c = nn.Parameter(n(wide) * wide ** -.5), nn.Parameter(torch.zeros(1))
        self.turn = nn.Sequential(nn.Linear(z, deep), nn.SiLU(), nn.Linear(deep, 2 * layers * wide)) if deep else None      # the code's effect need not be linear
        if deep:
            nn.init.zeros_(self.turn[-1].weight), nn.init.zeros_(self.turn[-1].bias)

    def forward(self, z, x):
        """z [B, K, z + 1] (the last number's sign is the operation's sign), x [B, n, 2] or for every code its own [B, K, n, 2] -> [B, K, n]"""
        z, s = z[..., :-1], torch.sign(z[..., -1:])
        if self.rest:
            z, e = z[..., :-self.rest], z[..., -self.rest:]
            y = x[:, None] if x.ndim == 3 else x
            field = (torch.cos(y @ self.far + self.turned) @ (e * self.size.exp())[..., None])[..., 0] * math.sqrt(2 / self.rest)
        S, A = z @ self.S, z @ self.A
        if self.turn is not None:
            a, b = self.turn(z).chunk(2, -1)
            S, A = S + a, A + b
        S, A, h = S.unflatten(-1, (self.layers, self.wide)), A.unflatten(-1, (self.layers, self.wide)), x[:, None] if x.ndim == 3 else x
        for i in range(self.layers):
            h = torch.sin((h @ self.W[i] + self.b[i]) * (1 + S[:, :, None, i]) + A[:, :, None, i])
        return s * (h @ self.o + self.c) + (field if self.rest else 0.)


def blurred(cu):
    """Chances [B, n, BINS] of what came at every value, for every roughness: [4, B, n, BINS]"""
    u = I.GRID.to(cu.device)
    out = [cu]
    for r in ROUGH[1:]:
        k = torch.exp(-.5 * ((u[:, None] - u[None]) / r) ** 2)
        out.append(cu @ (k / k.sum(1, keepdim=True)).T)
    return torch.stack(out)


def lines(cu):
    """[4, B, n, BINS] -> value and slope of every interval of every row, all roughnesses side by side: one look-up instead of eight"""
    R, B, n, Q = cu.shape
    return torch.stack([cu[..., :-1], cu[..., 1:] - cu[..., :-1]], -1).permute(1, 2, 3, 0, 4).reshape(B * n * (Q - 1), 2 * R)


def score(u, T):
    """values u [B, K, n] -> log probability of all rows' labels for every roughness [B, K, 4]"""
    B, K, n = u.shape
    Q = T.shape[0] // (B * n)
    z = (u.clamp(-4, 4) + 4) * Q / 8
    i = z.long().clamp(max=Q - 1)
    v = T[torch.arange(B * n, device=u.device).view(B, 1, n) * Q + i].view(B, K, n, -1, 2)
    return (v[..., 0] + (z - i)[..., None] * v[..., 1]).clamp(min=1e-6).log().sum(2)


def quick(M):
    """The same net with its elementwise steps fused (four times as fast for thousands of codes); made once for a net"""
    if M.__dict__.get("fused") is None:
        M.__dict__["fused"] = torch.compile(M)
    return M.__dict__["fused"]


def proof(M, D, at=slice(None), points=1 << 20, split=False, fast=False, own=False):
    """codes [B, K, z + 1] -> log probability of the labels of rows ``at`` under each, the roughness summed out (``split``: [B, K, 4], one for each, with its share). ``fast``: for many calls of one shape without a gradient"""
    x, T = D.x[:, at], lines(blurred(heard(D.curves[:, at], D.k, D.y[:, at])))
    part = max(16, points // max(1, x.shape[0] * x.shape[1]))

    def like(v):
        l = torch.cat([score((quick(M) if fast else M)(q, x), T) for q in v.split(part, 1)], 1)
        if own:                                                                              # ``own``: the caller adds the shares of the roughnesses
            return l
        l = l + torch.log_softmax(M.rough, 0)
        return l if split else torch.logsumexp(l, 2)
    return like


@torch.no_grad()
def slices(z, like, steps, g, inner=8):
    """Elliptical slices on a normal code: z [B, K, d], like: z -> log proof [B, K]"""
    rand, now = lambda: torch.rand(z.shape[:2], device=z.device, generator=g), like(z)
    for t in range(steps):
        nu, bar, a = torch.randn(z.shape, device=z.device, generator=g), now + torch.log(rand()), rand() * 2 * math.pi
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), z, now
        if t % 2:                                                                            # every other step moves about half of the numbers
            on = torch.rand(z.shape, device=z.device, generator=g) < .5
        else:
            on = torch.ones_like(z, dtype=torch.bool)
        for _ in range(inner):
            c = torch.where(on, z * torch.cos(a)[..., None] + nu * torch.sin(a)[..., None], z)
            l = like(c)
            ok = todo & (l > bar)
            new, val, todo = torch.where(ok[..., None], c, new), torch.where(ok, l, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        z, now = new, val
    return z, now


@torch.no_grad()
def read(M, D, m, g, K=256, pool=16384, steps=16, trust=1., ladder=(.1, .3, .6, 1.), start=0):
    """Rows start .. start + m -> codes [B, K, z + 1] as the labels leave them, and the roughness drawn for each [B, K]"""
    B, at, last = len(D.k), slice(start, start + m), 0.
    z = torch.randn(B, pool if m else K, M.z + 1, device="cuda", generator=g)
    if not m:
        return z, torch.multinomial(torch.softmax(M.rough, 0), B * K, replacement=True, generator=g).view(B, K)
    like = proof(M, D, at)
    now = like(z)
    for t in ladder:
        i = torch.multinomial(torch.softmax((t - last) * trust * now, 1), K, replacement=True, generator=g)
        z, last = z.gather(1, i[..., None].expand(-1, -1, z.shape[2])), t
        z, now = slices(z, lambda v: t * trust * like(v), steps if t == 1. else steps // 4, g)
        now = now / (t * trust)
    p = torch.softmax(torch.cat([proof(M, D, at, split=True)(v) for v in z.split(256, 1)], 1), 2)
    return z, torch.multinomial(p.flatten(0, 1), 1, generator=g).view(B, K)


@torch.no_grad()
def forecast(M, e, x, curves, k, y, part=128):
    """Log probability of labels y [B, q] at x under the even mixture of the codes ``e`` = (codes, roughness)"""
    (z, r), cu, p = e, blurred(heard(curves, k, y)), 0.
    for i in range(0, z.shape[1], part):
        u, q = M(z[:, i:i + part], x), r[:, i:i + part, None]
        p = p + sum((fits(u, c) * (q == j)).sum(1) for j, c in enumerate(cu))
    return (p / z.shape[1]).clamp(min=1e-6).log()


@torch.no_grad()
def examined(M, D, at, cut, seed=0, part=64, **more):
    """-> {labels: loss of every problem}"""
    out = {m: [] for m in at}
    for i in torch.arange(len(D.k), device="cuda").split(part):
        d, g = cut(D, i), torch.Generator("cuda").manual_seed(seed + int(i[0]))
        for m in at:
            e = read(M, d, m, g, **{**more, **({} if m else dict(K=1024))})
            out[m].append(-forecast(M, e, d.z, d.asked, d.k, d.asked_y).mean(1))
    return {m: torch.cat(v) for m, v in out.items()}


def practise(M, D, cut, seed=0, its=3000, codes=2048, K=32, batch=64, lr=3e-3, check=250, log=None, decay=1e-4, held=None):
    """-> the maker that forecasts held-out past problems best (second half of their labels from the first), notes. No value of an operation, no name of a kind, no question of a judge"""
    g, H, n, t0 = torch.Generator("cuda").manual_seed(seed), len(D.k), D.y.shape[1], time.time()
    off = torch.arange(H, device="cuda") % 10 == 0 if held is None else held
    own, off = (~off).nonzero()[:, 0], off.nonzero()[:, 0][:256]
    o, book, best, run = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=decay, fused=True), [], None, []
    d_off = cut(D, off)

    def look(it):
        nonlocal best
        a = slice(n // 2, None)
        e = read(M, d_off, n // 2, torch.Generator("cuda").manual_seed(1), K=128, pool=4096, steps=6)
        l = -float(forecast(M, e, d_off.x[:, a], d_off.curves[:, a], d_off.k, d_off.y[:, a]).mean())
        book.append((it, round(l, 4), round(float(torch.stack(run).mean()), 4) if run else None, round(time.time() - t0)))
        run.clear()
        if best is None or l < best[0]:
            best = (l, it, copy.deepcopy(M.state_dict()))
        if log:
            log(book[-1])
    look(0)
    for it in range(1, its + 1):
        d = cut(D, own[torch.randint(len(own), (min(batch, len(own)),), device="cuda", generator=g)])
        z = torch.randn(len(d.k), codes, M.z + 1, device="cuda", generator=g)
        like = proof(M, d)
        with torch.no_grad():
            l = proof(M, d, fast=True, points=1 << 21)(z)
            i = torch.multinomial(torch.softmax(l, 1), K, replacement=True, generator=g)
            run.append(-(torch.logsumexp(l, 1) - math.log(codes)).mean() / n)
        for q in o.param_groups:
            q["lr"] = lr * min(1, it / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * it / its)))
        (-like(z.gather(1, i[..., None].expand(-1, -1, z.shape[2]))).mean() / n).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.)
        o.step(), o.zero_grad(set_to_none=True)
        if it % check == 0:
            look(it)
    M.load_state_dict(best[2])
    return M, dict(kept=best[1], held_out=round(best[0], 4), book=book, seconds=round(time.time() - t0))


@torch.no_grad()
def answered(makers, D, m, g, K=256, **more):
    """The first ``m`` labels heard by every maker -> a list of (codes, roughness) and the log weight [B, makers] each start has earned (its evidence for those labels, from as many codes as its reading starts with)"""
    es, ev = [], []
    for M in makers:
        if m:
            like, z = proof(M, D, slice(0, m)), torch.randn(len(D.k), more.get("pool", 8192), M.z + 1, device="cuda", generator=g)
            ev.append(torch.logsumexp(like(z), 1))
        else:
            ev.append(torch.zeros(len(D.k), device="cuda"))
        es.append(read(M, D, m, g, K=K if m else 1024, **more))
    return es, torch.log_softmax(torch.stack(ev, 1), 1)


@torch.no_grad()
def together(makers, D, at, cut, seed=0, part=64, before=None):
    """-> {labels: loss of every problem} of the starts averaged by what they have earned; ``before``: log weights they come with"""
    out, before = {m: [] for m in at}, torch.zeros(len(makers), device="cuda") if before is None else before
    for i in torch.arange(len(D.k), device="cuda").split(part):
        d, g = cut(D, i), torch.Generator("cuda").manual_seed(seed + int(i[0]))
        for m in at:
            es, w = answered(makers, d, m, g, K=max(64, 512 // len(makers)), pool=max(2048, 32768 // len(makers)))
            w = torch.log_softmax(w + before, 1)
            out[m].append(-torch.logsumexp(torch.stack([forecast(M, e, d.z, d.asked, d.k, d.asked_y) for M, e in zip(makers, es)], 1) + w[..., None], 1).mean(1))
    return {m: torch.cat(v) for m, v in out.items()}
