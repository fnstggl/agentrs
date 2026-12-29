"""What kind of operation occurs, learned from the investigator's own paid labels. An operation is D(e, x): 40 normal numbers e and a net shared by all operations. Before any experience D is exactly the generic family (ten waves,
refined.py), so the reader without experience is the near-exact ordinary one; experience changes the net only.
  Prior     D = waves(e + r(e))(x) + s(e, x); r and s start at zero.   thin: only the sizes of the three kinds of numbers are learned (conventional empirical Bayes)
  practise  Monte Carlo EM on past problems: every past problem keeps its particles e; they move by elliptical slices under the present net (the prior of e stays normal, so the moves stay exact), then the net is moved to make the labels
            likelier at them. A tenth of the past problems is held out: read half of their labels, forecast the others; the net with the best such forecast stays. No value of an operation, no question, no name of a family is used.
  read      a new problem: draws from the prior, tempered to the proof of the labels, moved by slices -> particles and log evidence"""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn

E = 40


class Prior(nn.Module):
    def __init__(self, waves, thin=False, wide=64):
        super().__init__()
        self.waves, self.thin = waves, thin
        self.size = nn.Parameter(torch.zeros(3))                                             # log sizes: directions, phases, weights
        if not thin:
            self.r = nn.Sequential(nn.Linear(E, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, E))
            self.into, self.film, self.mid, self.out = nn.Linear(2, wide), nn.Sequential(nn.Linear(E, 256), nn.SiLU(), nn.Linear(256, 6 * wide)), nn.ModuleList(nn.Linear(wide, wide) for _ in range(2)), nn.Linear(wide, 1)
            for m in (self.r[-1], self.out):
                nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, e, x):
        """e [B, K, 40], x [B, n, 2] -> [B, K, n]"""
        size = torch.cat([self.size[:1].expand(20), self.size[1:2].expand(10), self.size[2:].expand(10)]).exp()
        if self.thin:
            return self.waves(e * size, x)
        with torch.autocast("cuda", torch.bfloat16):
            v = self.r(e)
            f = self.film(e)[:, :, None].chunk(6, 3)
            h = self.into(x)[:, None]
            h = torch.nn.functional.silu(h * (1 + f[0]) + f[1])
            for i, m in enumerate(self.mid):
                h = h + torch.nn.functional.silu(m(h) * (1 + f[2 * i + 2]) + f[2 * i + 3])
        return (self.waves(e * size + v.float(), x) + self.out(h.float())[..., 0]).clamp(-4, 4)


def proof(prior, e, D, at, says):
    """log probabilities of the labels of rows ``at`` (a slice): [B, K, rows]"""
    return says(prior(e, D.x[:, at]), D.curves[:, at], D.k, D.y[:, at])


@torch.no_grad()
def read(prior, D, m, says, slices, g, K=64, pool=8192, steps=200, trust=.85, ladder=(.05, .15, .35, .65, 1.), start=0, keep=8, inner=6):
    """Rows start .. start + m of every problem -> particles [B, K * keep, 40], log evidence [B]"""
    B, at, last = len(D.k), slice(start, start + m), 0.
    e = torch.randn(B, pool, E, device="cuda", generator=g)
    now, ev, out = torch.cat([proof(prior, v, D, at, says).sum(2) for v in e.split(1024, 1)], 1), torch.zeros(B, device="cuda"), []
    for t in ladder:
        w = (t - last) * trust * now
        ev, last = ev + torch.logsumexp(w, 1) - math.log(w.shape[1]), t
        i = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)
        e = e.gather(1, i[..., None].expand(-1, -1, E))
        for q in range(keep if t == 1. else 1):
            e, now, _ = slices(e, lambda v: t * trust * proof(prior, v, D, at, says).sum(2), max(1, steps // (2 * keep) if t == 1. else steps // 8), g, inner)
            now = now / (t * trust)
            if t == 1.:
                out.append(e)
    return torch.cat(out, 1), ev


@torch.no_grad()
def forecast(prior, e, x, curves, k, y, says, part=128):
    """Mean loss of labels y [B, q] at x under the even mixture of the particles"""
    l = torch.cat([says(prior(v, x), curves, k, y) for v in e.split(part, 1)], 1)
    return -(torch.logsumexp(l, 1) - math.log(e.shape[1])).mean(1)


def practise(prior, D, says, slices, seed=0, its=3000, K=32, batch=192, lr=1e-3, trust=.85, moves=3, check=250, log=None, cut=lambda D, i: D):
    """-> the net with the best forecast on held-out past problems, a line for every check"""
    g, H, n, t0 = torch.Generator("cuda").manual_seed(seed), len(D.k), D.y.shape[1], time.time()
    held = torch.arange(H, device="cuda") % 10 == 0
    own, off = (~held).nonzero()[:, 0], held.nonzero()[:, 0][:256]
    e, book, best = torch.randn(H, K, E, device="cuda", generator=g), [], None
    opt = torch.optim.AdamW(prior.parameters(), lr=lr, weight_decay=1e-3)

    def examine(it):
        nonlocal best
        o = cut(D, off)
        v, _ = read(prior, o, n // 2, says, slices, torch.Generator("cuda").manual_seed(1), K=32, pool=4096, steps=60)
        a = slice(n // 2, None)
        l = float(forecast(prior, v, o.x[:, a], o.curves[:, a], o.k, o.y[:, a], says).mean())
        book.append((it, round(l, 4), round(time.time() - t0)))
        if best is None or l < best[0]:
            best = (l, it, copy.deepcopy(prior.state_dict()))
        if log:
            log(book[-1])
    examine(0)
    for it in range(1, its + 1):
        i = own[torch.randint(len(own), (min(batch, len(own)),), device="cuda", generator=g)].unique()
        d = cut(D, i)
        with torch.no_grad():
            e[i], _, _ = slices(e[i], lambda v: trust * proof(prior, v, d, slice(None), says).sum(2), moves + (10 if it <= 20 else 0), g, 6)
        v = e[i][:, torch.randint(K, (8,), device="cuda", generator=g)]
        for q in opt.param_groups:
            q["lr"] = lr * min(1, it / 100) * .5 * (1 + math.cos(math.pi * it / its))
        opt.zero_grad(set_to_none=True)
        (-proof(prior, v, d, slice(None), says).mean()).backward()
        nn.utils.clip_grad_norm_(prior.parameters(), 1.)
        opt.step()
        if it % check == 0:
            examine(it)
    prior.load_state_dict(best[2])
    return prior, dict(kept=best[1], held_out=best[0], book=book)


class Reader:
    """Policy for forge.episode: the near-exact reader with a (learned) prior. ``worth``: inventor.worth; ``ways``: forge.ways; ``grid``: forge.grid()"""

    def __init__(self, prior, says, slices, decode, worth, ways, grid, given=None, how="drawn", many=16, **more):
        self.prior, self.says, self.slices, self.decode, self.worth, self.ways, self.grid, self.given, self.how, self.many, self.more = prior, says, slices, decode, worth, ways, grid, given, how, many, more

    def begin(self, shop, rng):
        self.D, self.g, self.free, self.y = shop.view(), rng, ~shop.taken, torch.zeros(shop.B, 0, dtype=torch.long, device="cuda")
        self.j, self.e = self.y.clone(), None

    @torch.no_grad()
    def particles(self):
        if self.e is None:
            D, r = self.D, torch.arange(len(self.y), device="cuda")[:, None]
            if self.y.shape[1] == 0:
                self.e = torch.randn(len(self.y), 512, E, device="cuda", generator=self.g)
            else:
                from types import SimpleNamespace
                b = SimpleNamespace(x=D.x[r, self.j], curves=D.curves[r, self.j], y=self.y, k=D.k)
                self.e, _ = read(self.prior, b, self.y.shape[1], self.says, self.slices, self.g, **self.more)
        return self.e

    @torch.no_grad()
    def ask(self, lot):
        e, D, r = self.particles(), self.D, torch.arange(len(self.y), device="cuda")[:, None]
        v = e[:, torch.randperm(e.shape[1], device="cuda", generator=self.g)[:256]]
        P = self.decode(self.prior(v, D.x), D.curves, D.k)
        even = torch.zeros(v.shape[:2], device="cuda")
        j = self.worth(P, even, self.decode(self.prior(v, D.z), D.asked, D.k), self.free, lot, self.g) if self.given is None else self.given[:, self.j.shape[1]:self.j.shape[1] + lot]
        self.free = self.free.scatter(1, j, False)
        return j, torch.logsumexp(P[r, :, j], 2) - math.log(v.shape[1])

    def listen(self, j, y):
        self.j, self.y, self.e = torch.cat([self.j, j], 1), torch.cat([self.y, y], 1), None

    @torch.no_grad()
    def tables(self):
        e, G = self.particles(), self.grid
        f = torch.cat([self.prior(v, G.expand(len(e), -1, -1)) for v in e.split(64, 1)], 1)  # [B, particles, 65 * 65]
        i = torch.randperm(f.shape[1], device="cuda", generator=self.g)[:self.many]
        mean = f.mean(1)
        return self.ways(mean, f[torch.arange(len(f), device="cuda"), ((f - mean[:, None]) ** 2).sum(2).argmin(1)], f[:, i])      # "likeliest": the particle nearest to the mean
