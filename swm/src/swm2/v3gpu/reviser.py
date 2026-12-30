"""A recurrent investigator that writes programs (formulae.py). It sees the rows (inputs, names of the classes), up to eight programs it holds now, and row by row how each of them fails: where the program puts the row, and between which
borders it would have had to put it. A grid of cells (rows x columns and programs) is read in both directions; 64 slots of width 384 then think in turns of four shared blocks; a decoder writes the next program symbol by symbol, naming
columns by pointing at them. Trained on problems the language makes up itself (``dreams``): what is hidden there is known, so the lesson is the hidden program itself."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as TF
from torch.utils.checkpoint import checkpoint

from . import formulae as FM

SYMBOLS, L, HELD, FAR = FM.X0, 23, 8, 3.5                                                    # 0 is the end


class Attend(nn.Module):
    def __init__(self, w, heads, memory=None):
        super().__init__()
        self.h, self.q, self.kv, self.o = heads, nn.Linear(w, w, bias=False), nn.Linear(memory or w, 2 * w, bias=False), nn.Linear(w, w, bias=False)
        self.n, self.m = nn.RMSNorm(w), nn.RMSNorm(memory or w)
        nn.init.zeros_(self.o.weight)

    def split(self, z):
        return z.unflatten(-1, (self.h, -1)).transpose(-2, -3)

    def keys(self, m):
        k, v = self.kv(self.m(m)).chunk(2, -1)
        return self.split(k), self.split(v)

    def forward(self, x, kv=None, mask=None, causal=False):
        k, v = kv or self.keys(x)
        return self.o(TF.scaled_dot_product_attention(self.split(self.q(self.n(x))), k, v, attn_mask=mask, is_causal=causal).transpose(-2, -3).flatten(-2))


class Mix(nn.Module):
    def __init__(self, w, times=4):
        super().__init__()
        self.n, self.a, self.b = nn.RMSNorm(w), nn.Linear(w, 2 * times * w * 2 // 3, bias=False), nn.Linear(times * w * 2 // 3, w, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        a, g = self.a(self.n(x)).chunk(2, -1)
        return self.b(a * TF.silu(g))


class Reviser(nn.Module):
    """turns: how often the four blocks are used; ``tied=False``: blocks of their own for every turn (the control of equal depth); ``failures=False``: it never hears how its programs fail (they are masked)"""

    def __init__(self, w=384, grid=192, slots=64, blocks=4, looks=2, writers=2, hand=192, turns=3, tied=True, failures=True):
        super().__init__()
        self.said = dict(w=w, grid=grid, slots=slots, blocks=blocks, looks=looks, writers=writers, hand=hand, turns=turns, tied=tied, failures=failures)
        self.light = True                                                                    # recompute instead of keeping, while training
        self.turns, self.tied, self.failures, H, h = turns, tied, failures, w // 64, grid // 32
        self.cell, self.fail, self.name = nn.Sequential(nn.Linear(8, grid), nn.SiLU(), nn.Linear(grid, grid)), nn.Sequential(nn.Linear(6, grid), nn.SiLU(), nn.Linear(grid, grid)), nn.Embedding(5, grid)
        self.many = nn.Linear(2, grid)
        self.look = nn.ModuleList(nn.ModuleList([Attend(grid, h), Attend(grid, h), Mix(grid)]) for _ in range(looks))
        self.ask, self.pool, self.up = nn.Parameter(torch.randn(4, grid) * .02), Attend(grid, h), nn.Linear(4 * grid, w)
        self.symbol, self.at, self.which = nn.Embedding(SYMBOLS + 1, w), nn.Embedding(L + 1, w), nn.Embedding(HELD + 1, w)      # the last symbol is "begin"
        self.slots = nn.Parameter(torch.randn(slots, w) * .02)
        self.think = nn.ModuleList(nn.ModuleList([Attend(w, H), Attend(w, H), Mix(w)]) for _ in range(blocks * (1 if tied else turns)))
        self.blocks = blocks
        self.lower = nn.Linear(w, hand, bias=False)                                          # thinking is done once, writing thousands of times: the writer is light
        self.write = nn.ModuleList(nn.ModuleList([Attend(hand, hand // 64), Attend(hand, hand // 64, w), Mix(hand)]) for _ in range(writers))
        self.last, self.out, self.point, self.key = nn.RMSNorm(hand), nn.Linear(hand, SYMBOLS), nn.Linear(hand, hand, bias=False), nn.Linear(w, w, bias=False)

    def grid(self, X, y, d, t, lo, hi, lp, on):
        """X [B, n, MOST], y [B, n], d [B] columns, programs' places t, borders lo and hi of the true class, log chance lp, all [B, HELD, n], on [B, HELD] -> one vector a column [B, MOST + HELD, w]"""
        B, n, C = X.shape
        x = X[..., None]
        u = (x - 3) / 1.2
        c = self.cell(torch.cat([u, u ** 2 - 1, x.log() - 1, 2 / x - 1, x.sin(), x.cos(), (2 * x).sin(), (2 * x).cos()], -1))
        t, lo, hi, lp = (q.transpose(1, 2)[..., None] for q in (t, lo, hi, lp))
        f = self.fail(torch.cat([t, lo.clamp(-FAR, FAR), hi.clamp(-FAR, FAR), (lo - t).clamp(min=0), (t - hi).clamp(min=0), lp.clamp(min=-5) + 1], -1))
        a = torch.cat([c, f], 2) + self.name(y)[:, :, None] + self.many(torch.stack([d.float() / 7 - 1, torch.full_like(d, n).float().log() - 4.5], 1).to(X.dtype))[:, None, None]      # [B, n, columns, grid]
        ok = torch.cat([torch.arange(C, device=X.device)[None] < d[:, None], on & self.failures], 1)
        across = ok[:, None, None, None].expand(B, n, 1, 1, -1).flatten(0, 1)
        for one, two, mix in self.look:
            def block(a, one=one, two=two, mix=mix):                                         # bound now: the backward pass calls this again after the loop has gone on (F148)
                a = a + one(a.flatten(0, 1), mask=across).view_as(a)
                b = a.transpose(1, 2)
                return a + two(b.flatten(0, 1)).view_as(b).transpose(1, 2) + mix(a)
            a = checkpoint(block, a, use_reentrant=False) if self.training and self.light else block(a)
        b = a.transpose(1, 2).flatten(0, 1)                                                  # [B * columns, n, grid]
        s = self.pool(self.ask.expand(len(b), -1, -1), self.pool.keys(b)) + b.mean(1, keepdim=True)
        return self.up(s.flatten(1)).view(B, C + HELD, -1), ok

    def words(self, p, columns):
        """p [B, .., L'] programs -> embeddings; a column is embedded by what was seen of it"""
        B = len(p)
        q = p.flatten(1)
        e = self.symbol(torch.where(q < SYMBOLS, q, 0))
        c = columns[:, :FM.MOST].gather(1, (q - SYMBOLS).clamp(min=0)[..., None].expand(-1, -1, columns.shape[-1]))
        return torch.where((q >= SYMBOLS)[..., None], self.key(c).to(e.dtype), e).view(*p.shape, -1)

    def forward(self, X, y, d, held, t, lo, hi, lp, on, turns=None):
        """-> what the writer reads: keys and values of every writing block, columns to point at"""
        c, ok = self.grid(X, y, d, t, lo, hi, lp, on)
        h = self.words(held, c) + self.at.weight[None, None, 1:] + (self.which.weight[:HELD] + 0)[None, :, None] + self.up_held(c)[:, :, None]
        mem = torch.cat([c + self.which.weight[HELD], h.flatten(1, 2)], 1)
        good = torch.cat([ok, ((held > 0) & (on & self.failures)[..., None]).flatten(1)], 1)[:, None, None]
        s, kept = self.slots.expand(len(X), -1, -1), None
        for r in range(turns or self.turns):
            for i in range(self.blocks):
                own, cross, mix = self.think[i + (0 if self.tied else r * self.blocks)]

                def block(s, own=own, cross=cross, mix=mix):
                    s = s + cross(s, cross.keys(mem), mask=good)
                    s = s + own(s)
                    return s + mix(s)
                s = checkpoint(block, s, use_reentrant=False) if self.training and self.light else block(s)
        M = torch.cat([s, mem], 1)
        G = torch.cat([torch.ones(len(X), 1, 1, s.shape[1], dtype=torch.bool, device=X.device), good], 3)
        return [b[1].keys(M) for b in self.write], G, c

    def up_held(self, c):
        return c[:, FM.MOST:]

    def logits(self, h, c, d):
        z = self.last(h)
        l = torch.cat([self.out(z), self.point(z) @ self.lower(self.key(c[:, :FM.MOST])).transpose(1, 2) / math.sqrt(z.shape[-1])], -1).float()
        return l.masked_fill((torch.arange(FM.WORDS, device=l.device) >= SYMBOLS + d[:, None])[:, None], -1e9)

    def lesson(self, state, p, d):
        """p [B, L] the hidden programs -> loss of every symbol (with the end) [B, L + 1], weight"""
        kv, G, c = state
        x = self.lower(torch.cat([self.symbol.weight[-1].expand(len(p), 1, -1), self.words(p, c)], 1) + self.at.weight[None])
        for (own, cross, mix), m in zip(self.write, kv):
            x = x + own(x, causal=True)
            x = x + cross(x, m, mask=G)
            x = x + mix(x)
        to = TF.pad(p, (0, 1))
        return TF.cross_entropy(self.logits(x, c, d).transpose(1, 2), to, reduction="none"), torch.cat([torch.ones_like(p[:, :1]), (p > 0)], 1).float()

    @torch.no_grad()
    def sample(self, state, d, S, g, heat=1.):
        """S programs a problem [B, S, L], every one whole and lawful, with their log chance"""
        kv, G, c = state
        B, dev = len(d), d.device
        w, H = self.said["hand"], self.write[0][0].h
        cache = [[torch.zeros(B * S, H, L + 1, w // H, device=dev, dtype=kv[0][0].dtype) for _ in range(2)] for _ in self.write]
        x, depth, open_ = self.symbol.weight[-1].expand(B, S, -1), torch.zeros(B, S, dtype=torch.long, device=dev), torch.ones(B, S, dtype=torch.bool, device=dev)
        p, lp = torch.zeros(B, S, L, dtype=torch.long, device=dev), torch.zeros(B, S, device=dev)
        ar = torch.tensor([FM.arity(torch.arange(FM.WORDS))[i] for i in range(FM.WORDS)], device=dev)
        names = torch.arange(FM.WORDS, device=dev)
        for i in range(L):
            x = self.lower(x + self.at.weight[i])
            for (own, cross, mix), m, (K, V) in zip(self.write, kv, cache):
                z = x.flatten(0, 1)[:, None]
                k, v = own.keys(z)
                K[:, :, i:i + 1], V[:, :, i:i + 1] = k.to(K.dtype), v.to(V.dtype)
                x = x + own(z, (K[:, :, :i + 1], V[:, :, :i + 1])).view_as(x)
                x = x + cross(x, m, mask=G)
                x = x + mix(x)
            l = self.logits(x, c, d) / heat
            left = L - i - 1                                                                 # places after this one
            D = depth[..., None]
            ok = torch.where(ar == 0, (D <= left) & (D < FM.DEEP - 1), torch.where(ar == 1, (D >= 1) & (D - 1 <= left), (D >= 2) & (D - 2 <= left)))
            ok = torch.where(names == 0, D == 1, ok)
            l = torch.log_softmax(l.masked_fill(~ok, -1e9), -1)
            u = -torch.log(-torch.log(torch.rand(l.shape, device=dev, generator=g).clamp(1e-20, 1 - 1e-7)))
            a = (l + u).argmax(-1)
            a = torch.where(open_, a, 0)
            lp = lp + torch.where(open_, l.gather(2, a[..., None])[..., 0], 0.)
            open_ = open_ & (a > 0)
            p[:, :, i], depth = a, torch.where(open_, depth + 1 - ar[a], depth)
            x = self.words(a, c)
        return p, lp


@torch.no_grad()
def distinct(net, state, d, S, g, heat=1.):
    """S DIFFERENT lawful programs a problem, drawn by their chance without putting any back (stochastic beam search, Kool, van Hoof and Welling 2019: every beginning carries the largest of its Gumbel numbers, its children share it out) ->
    [B, S, L], log chance; fewer than S are filled with zeros and -inf"""
    kv, G, c = state
    B, dev = len(d), d.device
    w, H = net.said["hand"], net.write[0][0].h
    ar, names, b = FM.held("arity", lambda: FM.arity(torch.arange(FM.WORDS))), FM.held("words", lambda: torch.arange(FM.WORDS)), torch.arange(B, device=dev)[:, None]
    n = 1                                                                                    # beginnings held now
    x, p = net.symbol.weight[-1].expand(B, 1, -1), torch.zeros(B, 1, L, dtype=torch.long, device=dev)
    lp, gum, depth, open_ = torch.zeros(B, 1, device=dev), torch.zeros(B, 1, device=dev), torch.zeros(B, 1, dtype=torch.long, device=dev), torch.ones(B, 1, dtype=torch.bool, device=dev)
    cache = [[None, None] for _ in net.write]
    for i in range(L):
        x = net.lower(x + net.at.weight[i])
        for (own, cross, mix), m, C in zip(net.write, kv, cache):
            z = x.flatten(0, 1)[:, None]
            new = own.keys(z)
            for j in (0, 1):
                C[j] = new[j] if C[j] is None else torch.cat([C[j], new[j].to(C[j].dtype)], 2)
            x = x + own(z, tuple(C)).view_as(x)
            x = x + cross(x, m, mask=G)
            x = x + mix(x)
        l, left, D = net.logits(x, c, d) / heat, L - i - 1, depth[..., None]
        ok = torch.where(ar == 0, (D <= left) & (D < FM.DEEP - 1), torch.where(ar == 1, (D >= 1) & (D - 1 <= left), (D >= 2) & (D - 2 <= left)))
        ok = torch.where(names == 0, D == 1, ok)
        l = torch.log_softmax(l.masked_fill(~ok, -1e9), -1).masked_fill(~ok, -torch.inf)
        l = torch.where(open_[..., None], l, torch.where(names == 0, 0., -torch.inf))         # a finished program has one child, itself
        phi = lp[..., None] + l
        u = phi - torch.log(-torch.log(torch.rand(l.shape, device=dev, generator=g).clamp(1e-20, 1 - 1e-7)))
        Z = u.amax(2, keepdim=True)
        v = gum[..., None] - u + torch.log1p(-torch.exp((u - Z).clamp(max=-1e-7)))
        u = torch.where(u == Z, gum[..., None].expand_as(u), gum[..., None] - v.clamp(min=0) - torch.nn.functional.softplus(-v.abs()))
        u = torch.where(torch.isfinite(phi), torch.where(open_[..., None], u, gum[..., None]), -torch.inf)
        k = min(S, n * FM.WORDS)
        gum, at = u.flatten(1).topk(k, 1)
        par, a = at // FM.WORDS, at % FM.WORDS
        lp, dead = phi.flatten(1).gather(1, at), ~torch.isfinite(gum)
        p = p[b, par].clone()
        p[:, :, i] = a
        was = open_[b, par]
        open_ = was & (a > 0) & ~dead
        depth = torch.where(open_, depth[b, par] + 1 - ar[a], torch.where(dead, 1, depth[b, par]))
        flat = (b * n + par).flatten()
        cache = [[q[flat] for q in C] for C in cache]
        gum, n = torch.where(dead, -1e30, gum), k
        x = net.words(torch.where(dead, 0, a), c)
    whole = torch.isfinite(lp) & (gum > -1e29)
    return torch.where(whole[..., None], p, 0), torch.where(whole, lp, -torch.inf)


def failings(read, v):
    """read: a formulae.Reading of the labels, v [B, H, n] values of programs -> how every program fails at its best reading: its place t of every row, the borders lo and hi of the row's true class there, log chance of the name; [B, H, n] each"""
    B, H, n = v.shape
    k, P = read.k, FM.held(("orders", read.k), lambda: FM.PERM[read.k])
    o = v.argsort(2)
    y = read.y[:, None].expand(-1, H, -1)
    Y = (y.gather(2, o)[:, :, None] == torch.arange(k, device=v.device)[None, None, :, None]).float()
    best = torch.bmm(Y.flatten(2), read.table).argmax(2)                                     # [B, H] order, noise and shift
    R = read.borders.shape[3] * read.borders.shape[4]
    order, rest = best // R, best % R
    b = torch.arange(B, device=v.device)[:, None]
    q = read.borders.permute(0, 1, 3, 4, 2).flatten(2, 3)[b, order, rest]                    # [B, H, k - 1]
    edges = TF.pad(TF.pad(q, (1, 0), value=-FAR), (0, 1), value=FAR)
    c = P.argsort(1)[order].gather(2, y)                                                     # class of every row's name by rank
    rank = torch.zeros_like(o).scatter(2, o, torch.arange(n, device=v.device).expand_as(o))
    t = torch.special.ndtri((rank + .5) / n)
    lp = read.table.view(B, k, n, -1)[b[..., None], y, rank, best[..., None]]
    return t, edges.gather(2, c), edges.gather(2, c + 1), lp


def renamed(p):
    """Columns named anew in the order they appear"""
    Q, n = p.shape
    r, out = torch.arange(Q, device=p.device), p.clone()
    name, k = torch.full((Q, FM.MOST), -1, device=p.device), torch.zeros(Q, dtype=torch.long, device=p.device)
    for t in range(n):
        c = p[:, t] - FM.X0
        x = c >= 0
        old = name[r, c.clamp(min=0)]
        new = x & (old < 0)
        now = torch.where(new, k, old)
        name[r, c.clamp(min=0)] = torch.where(x, now, name[r, c.clamp(min=0)])
        k = k + new
        out[:, t] = torch.where(x, now + FM.X0, p[:, t])
    return out, k


def tilted(table, by):
    t = table.exp().clone()
    t[:, FM.B0 - 1:FM.C0 - 1] *= by
    return (t / t.sum(1, keepdim=True)).log()


class Dreams:
    """Programs from a prior, equal functions (up to names of columns and turning round) kept once, in their likeliest writing; problems made of them"""

    def __init__(self, habit, g, many=2 ** 18, columns=9, tilt=1.4, short=0.):
        """habit: a formulae.Habit (without experience: the plain prior); ``tilt``: two-place operations this much likelier while dreaming, so that sizes spread over all that can be written (the prior itself makes mostly tiny ones)"""
        self.g, lots = g, []
        X = 1 + 4 * torch.rand(1, 64, FM.MOST, device="cuda", generator=torch.Generator("cuda").manual_seed(77))
        mult = torch.randint(-2 ** 62, 2 ** 62, (64,), device="cuda", generator=torch.Generator("cuda").manual_seed(78))
        table = tilted(habit.table(), tilt)
        for _ in range(max(1, many // 65536)):
            cols = torch.full((65536,), columns, device="cuda")
            p, whole = FM.grown(65536, L, cols, table, g)
            p, k = renamed(p)
            v, f = FM.run(p, X, torch.zeros_like(cols))
            o = v.argsort(1)
            rank = torch.zeros_like(o).scatter(1, o, torch.arange(64, device="cuda").expand_as(o))
            yes = whole & f & (k > 0)
            lots.append(tuple(q[yes] for q in (p, habit(p, cols), k, torch.minimum((rank * mult).sum(1), ((63 - rank) * mult).sum(1)))))
        p, s, k, key = (torch.cat(q) for q in zip(*lots))
        o = (-s).argsort()
        o = o[key[o].argsort(stable=True)]
        first = torch.cat([torch.ones(1, dtype=torch.bool, device="cuda"), key[o][1:] != key[o][:-1]])
        count = torch.bincount(first.cumsum(0) - 1)
        self.p, self.k, self.weight = p[o][first], k[o][first], count.float().sqrt()
        self.weight = torch.where(self.k == 1, self.weight * .25, self.weight)               # one column alone is an easy lesson
        self.weight = self.weight * torch.exp(-short * (self.p > 0).sum(1))                  # short laws first while the net is young
        self.cum = self.weight.double().cumsum(0)

    def some(self, n):
        return torch.searchsorted(self.cum, torch.rand(n, device="cuda", generator=self.g, dtype=torch.float64) * self.cum[-1]).clamp(max=len(self.p) - 1)

    def moved(self, i, d):
        """Programs i [Q] with their columns laid at random among d [Q]"""
        Q = len(i)
        to = torch.rand(Q, FM.MOST, device="cuda", generator=self.g).masked_fill(torch.arange(FM.MOST, device="cuda")[None] >= d[:, None], 2.).argsort(1)
        p = self.p[i]
        return torch.where(p >= FM.X0, to.gather(1, (p - FM.X0).clamp(min=0) % d[:, None]) + FM.X0, p)      # a program with more columns than the problem has uses some twice

    @torch.no_grad()
    def problems(self, B, n, k, strangers=1024, changed=512, rounds=2, near=128, part=64, far_off=.75):
        """B problems with n labels of k classes -> dict: X, y, d, hidden program, and eight programs somebody could hold now with their failings. Most problems (``far_off``): what a small honest search holds, the best of ``strangers`` drawn
        from the prior and of ``rounds`` generations of ``changed`` children of the best 64 so far; the others also have ``near`` changed copies of the hidden program (a search that has come close). Only the hidden law itself is taken out"""
        g, rand = self.g, lambda *s: torch.rand(*s, device="cuda", generator=self.g)
        i = self.some(B)
        d = (self.k[i] + 2 + (rand(B) * 4).long()).clamp(max=FM.MOST)
        p = self.moved(i, d)
        X = 1 + 4 * rand(B, n + 256, FM.MOST)
        X = torch.where(torch.arange(FM.MOST, device="cuda") < d[:, None, None], X, 1.)
        v, fine = FM.run(p, X, torch.arange(B, device="cuda"))
        z = FM.scores(v) + torch.tensor([0., .1, .3], device="cuda")[(rand(B) * 3).long()][:, None] * torch.randn(B, n + 256, device="cuda", generator=g)
        size = torch._standard_gamma(torch.full((B, k), 1.5, device="cuda"), generator=g)
        share = 1 / 12 + (1 - k / 12) * size / size.sum(1, keepdim=True)
        cut = z.sort(1).values.gather(1, (share.cumsum(1)[:, :-1] * (n + 256)).long().clamp(max=n + 255))
        c = (z[:, :n, None] > cut[:, None]).sum(2)
        y = rand(B, k).argsort(1).gather(1, c)
        X, out = X[:, :n], []
        part = max(4, min(part, 4_600_000 // (math.factorial(k) * n * k)))                   # the tables of the labels grow with the orders of the names
        for b in torch.arange(B, device="cuda").split(part):
            m, read = len(b), FM.Reading(y[b], k)
            hidden = FM.scores(v[b][:, :n])
            size_ = (hidden ** 2).mean(1)[:, None]

            def tried(q):                                                                    # programs [m, M, L] -> evidence with price, their values on the rows
                M = q.shape[1]
                w = torch.arange(m, device="cuda").repeat_interleave(M)
                u, f = FM.run(q.flatten(0, 1), X[b], w)
                u = u.view(m, M, n)
                e = torch.where(f, read(u).flatten() + FM.price(q.flatten(0, 1), d[b][w]), -1e9).view(m, M)
                same = (FM.scores(u.flatten(0, 1)).view(m, M, n) * hidden[:, None]).mean(2).abs() / size_
                return torch.where(same > .9995, -1e9, e), u                                 # the hidden law itself is not among them
            D = d[b].repeat_interleave(strangers)
            all_ = self.moved(self.some(m * strangers), D).view(m, strangers, L)
            e, u = tried(all_)
            for _ in range(rounds):
                top = e.topk(64, 1).indices[..., None].expand(-1, -1, L)
                best = all_.gather(1, top)
                pick = lambda: best.gather(1, (rand(m, changed) ** 2 * 64).long()[..., None].expand(-1, -1, L)).flatten(0, 1)      # rather the best
                c = FM.children(pick(), pick(), d[b].repeat_interleave(changed), g).view(m, changed, L)
                e2, u2 = tried(c)
                all_, e, u = torch.cat([all_, c], 1), torch.cat([e, e2], 1), torch.cat([u, u2], 1)
            q, mate = p[b].repeat_interleave(near, 0), all_[:, :near].flatten(0, 1)
            steps = 1 + (rand(m * near) * 5).long()
            for a in range(5):
                q = torch.where((steps > a)[:, None], FM.children(q, mate, d[b].repeat_interleave(near), g), q)
            e2, u2 = tried(q.view(m, near, L))
            e2 = torch.where((rand(m) < far_off)[:, None], -1e9, e2)                         # nobody has been near the law yet
            all_, e, u = torch.cat([all_, q.view(m, near, L)], 1), torch.cat([e, e2], 1), torch.cat([u, u2], 1)
            e = e + 3 * rand(*e.shape)
            e = e - ((rand(m) < .3) * rand(m) * 20)[:, None] * rand(*e.shape)                # sometimes far from the best
            top = e.topk(3 * HELD, 1).indices
            va = u.gather(1, top[..., None].expand(-1, -1, n))
            r = FM.scores(va.flatten(0, 1)).view(m, 3 * HELD, n)
            twin = ((r @ r.transpose(1, 2)).abs() / (r[:, :1] ** 2).sum(2, keepdim=True) > .9995).tril(-1).any(2)      # the same place for every row as one before it
            pick = (twin.float() * 100 + torch.arange(3 * HELD, device="cuda")).argsort(1)[:, :HELD]
            held = all_.gather(1, top.gather(1, pick)[..., None].expand(-1, -1, L))
            va = va.gather(1, pick[..., None].expand(-1, -1, n))
            many = torch.where(rand(m) < .15, 0, 1 + (rand(m) * HELD).long())
            out.append((held, *failings(read, va), torch.arange(HELD, device="cuda")[None] < many[:, None]))
        held, t, lo, hi, lp, on = (torch.cat(q) for q in zip(*out))
        return dict(X=X, y=y, d=d, p=p, fine=fine, held=held, t=t, lo=lo, hi=hi, lp=lp, on=on)


class Guided:
    """A formulae.Search whose population also takes programs an investigator writes after seeing where the best eight fail. ``ear``: "own" the true failings; "swapped" every program gets the failings of the next one, all else fixed; "exchanged" rows and failings of the next problem of the batch (the control of
    equal work); "none" no programs shown"""

    def __init__(self, S, net, g, ear="own", write=512, heat=1., turns=None):
        self.S, self.net, self.g, self.ear, self.many, self.heat, self.turns, self.written, self.taken = S, net, g, ear, write, heat, turns, 0, 0

    @torch.no_grad()
    def holds(self):
        """The best eight programs of every problem that put the rows differently -> programs, failings, on"""
        S = self.S
        p, s = S.best(S.p, S.s, 48)
        B, m, n = len(p), p.shape[1], S.X.shape[1]
        v, f = FM.run(p.flatten(0, 1), S.X, torch.arange(B, device="cuda").repeat_interleave(m))
        r = FM.scores(v).view(B, m, n)
        twin = ((r @ r.transpose(1, 2)).abs() / (r[:, :1] ** 2).sum(2, keepdim=True) > .9995).tril(-1).any(2) | ~(f.view(B, m) & (s > -1e8))
        pick = (twin.float() * 100 + torch.arange(m, device="cuda")).argsort(1)[:, :HELD]
        held = p.gather(1, pick[..., None].expand(-1, -1, L))
        return held, *failings(S.read, v.view(B, m, n).gather(1, pick[..., None].expand(-1, -1, n))), ~twin.gather(1, pick)

    @torch.no_grad()
    def revise(self):
        """One round: look at the failures, write, run what was written, let it take the place of worse members"""
        S = self.S
        held, t, lo, hi, lp, on = self.holds()
        X, y = S.X, S.y
        if self.ear == "exchanged":
            X, y, t, lo, hi, lp = (q.roll(1, 0) for q in (X, y, t, lo, hi, lp))
        if self.ear == "swapped":                                                            # the same rows, labels and programs; only what is said about their failures goes to the next program (F149)
            m = on.sum(1, keepdim=True).clamp(min=1)
            i = torch.arange(HELD, device="cuda").expand(len(on), -1)
            i = torch.where(on, (i + 1) % m, i)                                              # the shown programs stand first
            t, lo, hi, lp = (q.gather(1, i[..., None].expand_as(q)) for q in (t, lo, hi, lp))
        if self.ear == "none":
            on = torch.zeros_like(on)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st = self.net(X, y, S.columns, held, t, lo, hi, lp, on, turns=self.turns)
            q, _ = distinct(self.net, st, S.columns, self.many, self.g, self.heat)
        B, m = q.shape[:2]
        s = S.score(q.flatten(0, 1), which=torch.arange(B, device="cuda").repeat_interleave(m)).view(B, m)
        self.written += m
        M = S.I * S.K                                                                        # every written program meets one member, from the worst of its island up
        P, V = S.p.view(B, S.I, S.K, L), S.s.view(B, S.I, S.K)
        k = m // S.I
        s, q = s[:, :k * S.I].view(B, k, S.I).transpose(1, 2), q[:, :k * S.I].view(B, k, S.I, L).transpose(1, 2)
        low = V.topk(k, 2, largest=False)
        yes = s > low.values
        self.taken += float(yes.float().mean())
        V.scatter_(2, low.indices, torch.where(yes, s, low.values))
        b, i = torch.arange(B, device="cuda")[:, None, None], torch.arange(S.I, device="cuda")[None, :, None]
        P[b, i, low.indices] = torch.where(yes[..., None], q, P[b, i, low.indices])
        return self
