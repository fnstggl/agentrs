"""The shared deployment test (R000085/F134, R000086/F135, R000087/F136) on the CPU worker's sealed twins NESTED2 (DESIGN_NESTED.md), and practice packets of my own in the same format.
twins.py make PREFIX [salt=1 histories=8 each=2 seed=9400]           -> PREFIX_past.npz, PREFIX_public.npz, PREFIX_replies.npz, PREFIX_private.npz (my kinds, my generator)
twins.py answer PAST.npz PUBLIC.npz REPLIES.npz OUT.npz [part=12 steps=100 rest=32 its=2000 stop=.02,.02,.02 blind=.02,.03,.04 gb=8]      resumable: OUT.part.pt
twins.py read PUBLIC.npz PRIVATE.npz OUT.npz                         my own reading of a practice packet; the sealed one is judged by the CPU worker

A history has a past of 1,024 problems (24 paid labels each, places known, no operation twice), as much of mixed kinds, and a bank of words found in 16 full problems. Beyond a border one of the donor's two quantities is g(f(a, b), c), places hidden
among 9 to 15 columns; g is new, f a word's operation (recurring), new (novel), or both of a kind nobody met (strange). Which is which is not told.
Labels are counted with the 8 of the prefix: 16, 24, 32 in all. All arms get the same rows (the first ones of the exchangeable lots). A graph is written down at 16 in all, fitted afresh there and, unchanged, at 24 and 32; donor's rows off.
"before": the graph is the one of 64 candidates that agrees best with the belief before any fit; "after": the same candidates and belief, but each candidate first gets its fresh readout from the labels heard, then is judged by its agreement.
"ranking crossed": panel and belief as they are, only the ranking fit hears the twin. "crossed": every reply that chooses is the twin's. "restored": truth again, the labels that only fit shuffled. The fits that are examined always have the true labels.
Sources of an operation nobody has met: maker or covariance learned from the own past or from the mixed one, or random waves. "blind": the maker without replies. "restart32": no word, no past, everything chosen at 32. "replay": blind, fitted on
the prefix three times. the prefix three times, "compute": blind after the same work, no replay. Every arm carries the rows the shop had released when its graph was written (``released``), those its fit has read (``fitted``), their union (``used``) and its work.
"live" (R000088/F137) really ends: before a lot it writes down rival forecasts and what the lot should be worth, goes on only if that is above ``stop`` (a number for each lot), and a problem that stops gets no further label and no further work
(stopping.py). "live, twin's signal": goes on by the twin's worth, its labels are its own. "live, blind rule": the horizon is set by what is known before any reply (``blind``: three numbers for the worth foreseen at the prefix). "stop at 8": forced.
"forced": the live path when nobody stops, equal to the fixed arm at 32; "forced, stale", "stale panel", "crossed panel", "repeated panel": see ``ends``. "restart32, same memory": the same reader, maker and bank
started cold from all 32 labels with all the work of the others.
"live, poisoned": the same episode with every label a problem has not bought replaced by a wrong one: must give the same to the last digit. "planted": a ninth released row while ``used`` says eight: a judge has to refuse it."""
import copy
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from swm2.v3gpu import bank as BK, compose as CO, contract, episode as E, forge as FO, inventor as I, kinds as KI, maker as MK, records as RD, span as SP, stopping as ST
import abstract as AB
import carried as CA
import evidence
import family as FA
import kinds1 as K1
import nested as NS
import ordinary as O
import parts as PA
import refined as F

WORD, PREFIX, LOTS, TOTALS = 1e6, 8, (8, 8, 8), (16, 24, 32)
WITH, WITHOUT = ((True, False), (False, False)), ((False, False),)


class Makers(nn.Module):
    """Makers of several histories side by side; problem b is served by maker ``of`` [b]"""

    def __init__(self, makers):
        super().__init__()
        m = makers[0]
        self.rest, self.z, self.layers, self.wide = m.rest, m.z, m.layers, m.wide
        assert m.turn is None and all(q.far.equal(m.far) and q.turned.equal(m.turned) for q in makers if m.rest), "other makers"
        st = lambda f: torch.stack([f(q).detach() for q in makers])
        self.S, self.A, self.o, self.c = st(lambda q: q.S), st(lambda q: q.A), st(lambda q: q.o), st(lambda q: q.c)
        self.W, self.b = [st(lambda q: q.W[i]) for i in range(m.layers)], [st(lambda q: q.b[i]) for i in range(m.layers)]
        if self.rest:
            self.far, self.turned, self.size = m.far, m.turned, st(lambda q: q.size)

    def serve(self, of):
        self.of = of
        return self

    def forward(self, z, x):
        """z [B, K, z + 1], x [B, K, n, 2] -> [B, K, n]"""
        (B, K, n, _), i = x.shape, self.of
        z, s = z[..., :-1], torch.sign(z[..., -1:])
        if self.rest:
            z, e = z[..., :-self.rest], z[..., -self.rest:]
            field = (torch.cos(x @ self.far + self.turned) @ (e * self.size[i][:, None].exp())[..., None])[..., 0] * math.sqrt(2 / self.rest)
        S, A = (torch.bmm(z, q[i]).view(B, K, self.layers, self.wide) for q in (self.S, self.A))
        h = x.reshape(B, K * n, 2)
        for j in range(self.layers):
            h = torch.bmm(h.reshape(B, K * n, -1), self.W[j][i]).view(B, K, n, -1) + self.b[j][i][:, None, None]
            h = torch.sin(h * (1 + S[:, :, None, j]) + A[:, :, None, j])
        return s * (torch.einsum("bknw,bw->bkn", h, self.o[i]) + self.c[i][:, None]) + (field if self.rest else 0.)


class Spans:
    def __init__(self, spans):
        self.W, self.b, self.D = spans[0].W, spans[0].b, spans[0].D
        assert all(q.W.equal(self.W) for q in spans)
        self.m, self.L = torch.stack([q.m for q in spans]), torch.stack([q.L for q in spans])

    def serve(self, of):
        self.of = of
        return self

    def __call__(self, z, x):
        w = torch.bmm(z, self.L[self.of].transpose(1, 2)) + self.m[self.of][:, None]
        return torch.einsum("bknd,bkd->bkn", torch.cos(x @ self.W + self.b), w) * math.sqrt(2 / self.D)


class Lanes(TorchFunctionMode):
    """Chance by pair: whatever is drawn for the problems present is drawn for ALL pairs of the set and the lanes of those present are taken. A problem meets the same chance whoever else is still there (R000089/F138), and both twins of a pair meet the same,
    so that nothing but a reply can part them (R000091/F140). A draw by weight is one uniform number and a look-up, so equal chance means equal chance for unequal weights"""

    def __init__(self, who, total):
        super().__init__()
        self.pair, self.pairs = who // 2, total // 2

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs, n = kwargs or {}, len(self.pair)
        if kwargs.get("generator") is None:
            return func(*args, **kwargs)
        if func is torch.multinomial:
            assert kwargs.get("replacement"), "drawn with replacement only"
            c = args[0].double().cumsum(1)
            u = torch.rand(self.pairs, args[1], device="cuda", dtype=torch.float64, generator=kwargs["generator"])[self.pair] * c[:, -1:]
            return torch.searchsorted(c, u, right=True).clamp(max=c.shape[1] - 1)
        assert func in (torch.randn, torch.rand, torch.randint), func
        head, size = (args[:-1], args[-1]) if func is torch.randint else ((), args if isinstance(args[0], int) else args[0])
        assert size[0] == n, (func, args)
        return func(*head, (self.pairs, *size[1:]), **kwargs)[self.pair]


class Reader(NS.Words):
    """f a word of the bank (read as its table) or an operation nobody has met; g always one nobody has met. ``source``: Makers, Spans or None (waves)"""

    def __init__(self, lib, source, memory, steps, given, kinds, pool=16384, wide=256):
        super().__init__(lib, memory, steps, given, kinds=kinds, pool=pool, wide=wide)
        self.source, self.size = source, 40 if source is None else source.D if isinstance(source, Spans) else source.z + 1
        self.meter, self.target = None, None                                                 # [all problems] values of operations computed; what a deaf reader has to spend as well
        self.spend, self.key, self.awake = None, None, None                                  # chance is keyed by this number, the labels heard and the step; [B] who still moves
        self.notes = None                                                                    # {labels heard: readings}: the same evidence is not read twice (the work is charged all the same); None: everything is computed

    def begin(self, shop, rng):
        super().begin(shop, rng)
        if self.meter is None:
            self.meter = torch.zeros(self.B, device="cuda")
        self.who = getattr(shop, "at", torch.arange(self.B, device="cuda"))
        self.key = rng.initial_seed() if self.key is None else self.key

    def believe(self):
        if self.now is None and not self.recalled():
            before = self.meter.clone()
            with Lanes(self.who, len(self.meter)):
                super().believe()
            if self.notes is not None:
                at = torch.full((len(self.meter),), -1, device="cuda")
                at[self.who] = torch.arange(self.B, device="cuda")
                self.notes.setdefault(self.y.shape[1], []).append((at, self.j, self.y, self.halves, (self.meter - before)[self.who]))
        return self.now

    def recalled(self):
        """The reading is a function of the pair, the rows and the replies heard (chance is keyed by them): one made before, by this problem or by its twin, is taken when all of these agree"""
        if self.notes is None:
            return False
        found, new, cost = torch.zeros(self.B, dtype=torch.bool, device="cuda"), None, torch.zeros(self.B, device="cuda")
        for at, j, y, halves, spent in self.notes.get(self.y.shape[1], ()):
            for lane in (at[self.who], at[self.who ^ 1]):
                l = lane.clamp(min=0)
                ok = ~found & (lane >= 0) & (j[l] == self.j).all(1) & (y[l] == self.y).all(1)
                if bool(ok.any()):
                    if new is None:
                        new = [([torch.zeros((self.B, *t.shape[1:]), dtype=t.dtype, device="cuda") for t in parts], torch.zeros(self.B, device="cuda")) for parts, _ in halves]
                    for (parts, ev), (old, was) in zip(new, halves):
                        for t, o in zip(parts, old):
                            t[ok] = o[l[ok]]
                        ev[ok] = was[l[ok]]
                    cost[ok], found = spent[l[ok]], found | ok
        if not bool(found.all()):
            return False
        self.halves = [(tuple(parts), ev) for parts, ev in new]
        self.meter.index_add_(0, self.who, cost)
        self.weigh()
        return True

    def chance(self, kind, again, t):
        """Chance is keyed by the set, the labels heard, the population and the step, from the first draw on, before any reply as well"""
        self.g.manual_seed((((self.key * 1009 + self.y.shape[1]) * 7 + self.kinds.index(kind)) * 101 + again) * 211 + t)

    def half(self, kind):
        self.chance(kind, 0, 0)
        return super().half(kind)

    def some(self, n):
        self.believe()
        with Lanes(self.who, len(self.meter)):
            return super().some(n)

    def proofs(self, p, f, h):
        l = super().proofs(p, f, h)
        return l if self.target is None else l * 0.                                          # a reader who hears the prefix again: its rows lie inside the border and tell nothing about any candidate

    def grown(self, kind):
        if self.spend is not None:                                                           # a restart with all the work the others have spent on their way: independent searches side by side, each counted by what the labels say of it
            some, t = [], 0
            while not some or float(self.meter.mean()) < self.spend * (self.kinds.index(kind) + 1) / len(self.kinds):
                some.append(self.once(kind, t))
                t += 1
            ev = torch.stack([e for _, e in some], 1)
            i = torch.distributions.Categorical(logits=ev).probs.cumsum(1)
            n, r = some[0][0][0].shape[1], torch.arange(self.B, device="cuda")[:, None]
            at = (torch.arange(n, device="cuda") + .5) / n                                   # every search keeps its share of the places, spread evenly
            which = (at[None, :, None] > i[:, None]).sum(2).clamp(max=len(some) - 1)
            return tuple(torch.stack([q[0][k] for q in some], 1)[r, which, torch.arange(n, device="cuda")[None].expand(self.B, -1)] for k in range(4)), torch.logsumexp(ev, 1) - math.log(len(some))
        out, more = self.once(kind, 0), 1
        while self.target is not None and float(self.meter.mean()) < self.target[self.y.shape[1]] * (self.kinds.index(kind) + 1) / len(self.kinds):
            out, more = self.once(kind, more), more + 1
        return out

    def once(self, kind, again):
        """As parts.Parts.grown (labels let in as fast as half of the particles stay effective, then ``steps`` moves), but every problem by itself: it sleeps when it has had its moves, whoever else is still busy, and its chance is keyed by the step"""
        B, K, r, new, g = self.B, self.wide, torch.arange(self.B, device="cuda")[:, None], [q for q in (0, 1) if not kind[q]], self.g
        keyed = lambda t: self.chance(kind, again, t)
        keyed(0)
        draw = lambda q, n: self.stored(n) if kind[q] else (self.lists(n), torch.full((B, n), -1, device="cuda"))
        p, fs, ids = self.somewhere(self.pool), *map(list, zip(draw(0, self.pool), draw(1, self.pool)))
        ev, step, had, rounds, stage = torch.zeros(B, device="cuda"), torch.zeros(B, device="cuda"), torch.zeros(B, dtype=torch.long, device="cuda"), self.steps // 10, 0
        assert rounds >= 4, "at least 40 steps"
        each, keep = torch.cat([self.proofs(*(t[:, i:i + 1024] for t in (p, *fs))) for i in range(0, p.shape[1], 1024)], 1).sum(2), None
        off = self.first(p)                                                                  # places drawn from elsewhere than evenly are weighed back at the first look
        eps, pick = torch.full((B,), .1, device="cuda"), lambda on, x, y: torch.where(on.view(-1, *(1,) * (x.ndim - 1)), x, y)
        while bool((had < rounds).any()):
            stage += 1
            keyed(stage)
            growing, awake = step < 1, had < rounds
            ess = lambda s: 1 / (torch.softmax((s - step)[:, None] * each + off, 1) ** 2).sum(1)
            lo, hi = step.clone(), torch.ones(B, device="cuda")
            for _ in range(20):                                                              # how far this problem may go
                mid = (lo + hi) / 2
                ok = ess(mid) >= .5 * K
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
            to = torch.where(ess(torch.ones_like(step)) >= .5 * K, 1., torch.maximum(lo, (step + .02).clamp(max=1.)))
            to = torch.where(growing, torch.ones_like(to) if stage >= 60 else to, step)
            w, off = (to - step)[:, None] * each + off, 0.
            i = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)
            if stage > 1:
                i = torch.where(growing[:, None], i, torch.arange(K, device="cuda"))          # who has all labels already is not drawn again
            ev = ev + torch.where(growing, torch.logsumexp(w, 1) - math.log(w.shape[1]), 0.)
            step = to
            p, fs, ids, was = p[r, i], [f[r, i] for f in fs], [d[r, i] for d in ids], None
            was, full, eps0 = (p, *fs, *ids), step == 1, eps
            self.awake = awake
            score = lambda p, *f: self.proofs(p, *f).sum(2) * step[:, None]
            now = score(p, *fs)
            if new:
                v, like = torch.stack([fs[q] for q in new], 2) if len(new) == 2 else fs[new[0]], lambda v: score(p, *(fs[q] if q not in new else (v[:, :, new.index(q)] if len(new) == 2 else v) for q in (0, 1)))
                v, now, eps = PA.flows(v, like, 4, g, eps)
                v, now = self.slid(v, like, 2)
                for q in new:
                    fs[q] = v[:, :, new.index(q)] if len(new) == 2 else v
            for _ in range(3 if new else 12):
                p, fs, ids, now = self.jump(kind, p, fs, ids, now, score)
            p, f0, f1, d0, d1 = (pick(awake, x, y) for x, y in zip((p, *fs, *ids), was))
            fs, ids, eps = [f0, f1], [d0, d1], torch.where(awake, eps, eps0)
            if keep is None:
                keep = [x[:, None].expand(-1, 4, *(-1,) * (x.ndim - 1)).clone() for x in (p, *fs, torch.stack(ids, 2))]
            slot = (had - (rounds - 4)).clamp(0, 3)                                            # the last four rounds are kept
            save = awake & full & (had >= rounds - 4)
            for k, x in zip(keep, (p, *fs, torch.stack(ids, 2))):
                k[torch.arange(B, device="cuda"), slot] = pick(save, x, k[torch.arange(B, device="cuda"), slot])
            had = had + (awake & full).long()
            each = self.proofs(p, *fs).sum(2) if bool((step < 1).any()) else each[:, :K]
        self.awake, self.stages = None, stage
        return tuple(k.flatten(1, 2) for k in keep), ev

    def first(self, p):
        return 0.

    def lists(self, n):
        return super().lists(n) if self.source is None else torch.randn(self.B, n, self.size, device="cuda", generator=self.g)

    def slid(self, v, like, steps):
        return super().slid(v, like, steps) if self.source is None else AB.turns(v, like, steps, self.g)

    def stored(self, n, like=None):
        T, on = self.memory
        i = torch.multinomial(on.float(), n, replacement=True, generator=self.g) if like is None else like
        v = torch.ones(self.B, n, self.size, device="cuda")                                  # a harmless function where the word stands
        v[..., 0], v[..., -1] = i.float(), WORD
        return v, i

    def at(self, v, a, b):
        return CA.at(v, a, b) if self.source is None else self.source(v, torch.stack([a, b], -1)).nan_to_num().clamp(-4, 4)      # a path of a move that has run away: its place in the tables must exist, the move itself is refused afterwards

    def value(self, X, p, f, h):
        r, Xt = torch.arange(self.B, device="cuda")[:, None], X.transpose(1, 2)
        a, b, c = (Xt[r, p[..., i]] for i in (1, 2, 3))
        self.meter.index_add_(0, self.who, float(p.shape[1] * X.shape[1]) * (torch.ones(self.B, device="cuda") if self.awake is None else self.awake.float()))
        word = f[..., -1] == WORD
        u = self.at(torch.where(word[..., None], 1., f), a, b)
        if self.memory is not None and bool(word.any()):
            w, T = (r * self.memory[0].shape[1] + torch.where(word, f[..., 0], 0.).long())[..., None], self.memory[0].flatten(0, 1).flatten(1)
            x, y = (a.clamp(-4, 4) + 4) * 8, (b.clamp(-4, 4) + 4) * 8
            i, j = x.long().clamp(max=63), y.long().clamp(max=63)
            s, t = x - i, y - j
            t_ = (1 - s) * (1 - t) * T[w, i * 65 + j] + s * (1 - t) * T[w, (i + 1) * 65 + j] + (1 - s) * t * T[w, i * 65 + j + 1] + s * t * T[w, (i + 1) * 65 + j + 1]
            u = torch.where(word[..., None], t_.clamp(-4, 4), u)
        return self.at(h, u, c)

    def written(self, q):
        """Particle fields of one candidate a problem -> a graph as data"""
        G, r = FO.grid()[0].view(-1, 2), torch.arange(self.B, device="cuda")
        table = lambda v: self.at(v[:, None], G[:, 0].expand(self.B, 1, -1), G[:, 1].expand(self.B, 1, -1)).view(-1, 65, 65)
        p, f, h, _ = q
        word = f[:, -1] == WORD
        t = table(torch.where(word[:, None], 1., f))
        if self.memory is not None:
            t = torch.where(word[:, None, None], self.memory[0][r, torch.where(word, f[:, 0], 0.).long()], t)
        return CO.Composed(t, table(h), p, self.shop.tables, self.shop.slots)

    def artifact(self, shop):
        self.sixty, r = self.some(64), torch.arange(self.B, device="cuda")
        P = self.forecast(shop.asked, self.D["asked"], self.sixty)
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        self.agrees = torch.einsum("bqc,bkqc->bk", self.said.exp(), P)
        self.first = self.agrees.argmax(1)
        self.both = {"one": self.written([t[r, self.first] for t in self.sixty]), "bundle": FO.Bundle(self.written([t[:, i] for t in self.sixty]) for i in range(16))}
        return self.both[self.how]

    @torch.no_grad()
    def gain(self, rows, asked=slice(None, None, 4), K=256, S=32):
        """Expected fall of the doubt about the questions, a question, if the labels of ``rows`` [B, lot] were heard: by the belief itself"""
        q, g, r = self.some(K), self.g, torch.arange(self.B, device="cuda")[:, None]
        P, Q = self.forecast(self.shop.open[r, rows], self.D["open"].transpose(1, 2)[r, rows].transpose(1, 2), q), self.forecast(self.shop.asked[:, asked], self.D["asked"][:, :, asked], q).exp()
        with Lanes(self.who, len(self.meter)):
            chance = torch.rand(P[:, :S].shape, device="cuda", generator=g)
        y = (P[:, :S] - chance.clamp(min=1e-9).log().neg().log()).argmax(-1)      # what the first S particles would reply
        w = torch.zeros(self.B, S, K, device="cuda")
        for i in range(rows.shape[1]):
            w = w + P[:, None, :, i].expand(-1, S, -1, -1).gather(3, y[:, :, None, i, None].expand(-1, -1, K, -1))[..., 0]
        H = lambda p: -(p.clamp(min=1e-9).log() * p).sum(-1).mean(-1)
        return H(Q.mean(1)) - H(torch.einsum("bsk,bkqc->bsqc", torch.softmax(w, 2), Q)).mean(1)


class Live(Reader):
    """Ends by itself. ``rule``: (lot, worth [B], numbers of the problems) -> goes on [B]"""

    def goes_on(self, rows, lot):
        self.believe()
        q = copy.copy(self)
        q.g = torch.Generator("cuda").manual_seed(self.key * 17 + PREFIX + self.j.shape[1])
        self.worth = q.gain(rows)
        return self.rule(lot, self.worth, self.shop.at)

    def only(self, i, shop):
        q = copy.copy(self)
        q.shop, q.D, q.B, q.who = shop, shop.view(), len(i), shop.at
        for k in ("j", "y", "given", "columns", "count"):
            setattr(q, k, getattr(self, k)[i])
        q.memory = tuple(t[i] for t in self.memory)
        if self.source is not None:
            q.source = copy.copy(self.source)
            q.source.of = self.source.of[i]
        q.halves = [(tuple(t[i] for t in parts), ev[i]) for parts, ev in self.halves]
        q.weigh()
        return q


@torch.no_grad()
def after_fit(p, shop, fit):
    """The candidates and the belief of ``artifact``; each candidate gets a fresh readout from the labels in ``fit`` (no donor's rows) and is judged by how far it then agrees with the belief. No question's label"""
    say = p.said.exp()
    A = torch.stack([(say * E.deploy(p.written([t[:, i] for t in p.sixty]), fit, None, None, None, donor=False).clamp(min=math.log(1e-4))).sum((1, 2)) for i in range(p.sixty[0].shape[1])], 1)
    best = A.argmax(1)
    return p.written([t[torch.arange(p.B, device="cuda"), best] for t in p.sixty]), best


def fields(g):
    """Every field of a graph, one row a problem"""
    return torch.cat([g.place.float(), g.inner.flatten(1), g.outer.flatten(1)], 1)


@torch.no_grad()
def answered(z, y, idx, sources, steps, seed, locks, lib, say, note, real=True):
    """One set of pairs -> {name: tensor [2 pairs, ...]}. ``real``: every reading of every arm is computed, and what must agree is compared; otherwise a reading of the same rows and replies by the same reader is taken from the first arm that made it"""
    t0 = time.time()

    def must(ok, text):
        """A check that has to hold; a broken one is written into the output, and lock, read and export refuse the file"""
        if not bool(ok):
            note["BROKEN: " + text] = note.get("BROKEN: " + text, 0) + 1
            say("    BROKEN:", text)
    W, columns, count, memory, _ = NS.problems(z, y, idx)
    B, b, out = 2 * len(idx), torch.arange(2 * len(idx), device="cuda")[:, None], {}
    every, rows = torch.arange(B, device="cuda"), torch.arange(sum(LOTS), device="cuda").expand(B, -1)
    twin, true_, bank = every ^ 1, W["labels"], memory["after 16"]
    other, none = true_[twin], torch.zeros(B, 64, dtype=torch.bool, device="cuda")
    notes = None if real else {}
    of = torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2)
    for s in sources.values():
        if s is not None:
            s.serve(of % (s.S if isinstance(s, Makers) else s.m).shape[0])

    def shop(labels=true_, heard=None, make=CO.Shop):
        s = make(**{**W, "labels": labels}, heard=heard)
        s.columns, s.count = columns, count
        return s
    host = shop()
    view = host.view()

    def fit(j, labels=true_):
        """A shop for a fit on the prefix and the rows j; it carries the rows it was really given"""
        s = host.fitted(host.open[b, j], labels[b, j], donor_rows=512)
        s.given = none.scatter(1, j.long(), True) if j.shape[1] else none
        return s

    def put(name, total, lp, released, read=none, work=None):
        """``released``: rows whose labels had left the shop when the forecast or its graph was written down; ``read``: rows of its fit. With the 8 of the prefix their union is the cost"""
        key, used = f"{name}@{total}" if total else name, released | read
        out["arm:" + key], out["released:" + key], out["fitted:" + key], out["used:" + key], out["cost:" + key] = lp.exp().half(), released, read, used, PREFIX + used.sum(1).float()
        if work is not None:
            out["work:" + key] = work.clone()
        assert total is None or bool((out["cost:" + key] <= total).all()), "a label too many"      # the ninth purchase of a graph of 16

    def send(name, g, released, totals=TOTALS, donor=False, full=False, work=None):
        """One frozen graph, fitted at every total"""
        for n in totals:
            f = fit(rows[:, :n - PREFIX])
            for on in (False, True)[:1 + donor]:
                put(name + ", donor's rows" * on, n, E.deploy(g, f, None, None, None, donor=on), released, f.given, work)
        if full and len(totals) == 1:                                                        # the reference of the live path: under the name of the arm as well, for whoever compares arms
            out[f"graph:{name}@{totals[0]}"] = fields(g)
        out["graph:" + name] = fields(g) if full else torch.cat([g.place.float(), g.inner[:, ::16, ::16].flatten(1), g.outer[:, ::16, ::16].flatten(1)], 1)

    def run(name, source, kinds, heard=true_, labels=true_, rank=True, full=False, stops=TOTALS, cold=False):
        """``stops``: the totals at which a graph is written down; nothing is bought after the last. ``cold``: all of it in one purchase"""
        t1, s, p0 = time.time(), shop(labels, heard), Reader(lib, sources[source], bank, steps, rows, kinds)
        s._view, lots = view, LOTS[:TOTALS.index(stops[-1]) + 1]
        lots = (sum(lots),) if cold else lots
        if source == "maker own" and kinds == WITH:
            p0.notes = notes

        def foresee(p, n):
            """Written down before the lot is paid: what each rival population says of its rows, how much each is believed, and what the lot should be worth"""
            q, lot = copy.copy(p), rows[:, n - PREFIX:n]
            q.g = torch.Generator("cuda").manual_seed(seed * 17 + n)
            q.who = every
            out[f"gain:{name}@{n}"] = q.gain(lot)
            cu, X = q.D["open"].transpose(1, 2)[b, lot].transpose(1, 2), s.open[b, lot]
            with Lanes(every, B):
                pick = torch.randint(q.halves[0][0][0].shape[1], (B, 256), device="cuda", generator=q.g)
            out[f"foreseen:{name}@{n}"] = torch.stack([torch.logsumexp(q.forecast(X, cu, tuple(t[b, pick] for t in h)), 1) - math.log(256) for h, _ in q.halves], 1).exp().half()
            out[f"weights:{name}@{n}"] = q.share

        def fork(bought, p):
            n = bought + PREFIX
            p.believe()
            out[f"done:{name}@{n}"] = p.meter.clone()
            if full and heard is true_ and labels is true_ and n < TOTALS[-1]:
                foresee(p, n)
            if n not in stops:
                return
            must(s.rows.shape[1] == bought and len(set(s.rows[0].tolist())) == bought, "a label too many")
            q, j, had, at, later = p.part(p.kinds, seed * 31 + n), s.rows, s.taken.clone(), "" if n == 16 else f" at {n}", [m for m in TOTALS if m >= n]
            q.artifact(s)
            work, f = p.meter, fit(j)
            put(f"{name}{at}, belief", n, q.said, had, work=work)
            put(f"{name}{at}, bundle", n, E.deploy(q.both["bundle"], f, None, None, None, donor=False), had, f.given, work)
            some = {"before": q.both["one"]}
            if rank:
                some["after"], best = after_fit(q, s, fit(j, heard))
                out[f"moved:{name}{at}"] = (best != q.first).float()
                if full and n == 16 and heard is true_ and labels is true_:
                    some["after, ranking crossed"] = after_fit(q, s, fit(j, other))[0]
            for how, g in some.items():
                send(f"{name}{at}, {how}", g, had, later, donor=full and n == 16, full=full, work=work)
                if full and n == 16:                                                         # diagnosis: eight rows chose, others fit; those never touched belief or panel
                    for m in TOTALS[1:]:
                        f = fit(rows[:, 8:m - PREFIX])
                        put(f"{name}, {how}, split", m, E.deploy(g, f, None, None, None, donor=False), had, f.given, work)
        art, trace, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed), fork, policy=p0)
        fork(sum(lots), p)
        note[name] = note.get(name, 0) + time.time() - t1

    def ends(name, rule, labels=true_, last=None):
        """The episode that really ends -> the labels every problem has bought [B]. ``last``, for problems that buy everything: "stale": candidates and the belief that ranks them come from before the last lot (the cheaper rule); "stale panel", "crossed panel", "repeated panel": the candidates alone are made from the belief before
        the last lot, with the twin's last replies, or with the eight rows before them heard twice at equal work; the belief that ranks them and all fits have the true labels (R000089/F138, R000090/F139)"""
        t1, s, p0 = time.time(), shop(labels, make=ST.Ledger), Live(lib, sources["maker own"], bank, steps, rows, WITH)
        s._view, p0.rule, p0.key, p0.meter, p0.notes = view, rule, seed, torch.zeros(B, device="cuda"), notes
        done, trace, _ = E.research_episode(None, s, FO.Budget(LOTS), torch.Generator("cuda").manual_seed(seed), policy=p0)
        lp, bought, G = torch.zeros(B, 256, I.C, device="cuda"), torch.zeros(B, dtype=torch.long, device="cuda"), torch.zeros(B, 4 + 2 * 65 * 65, device="cuda")
        said, best = torch.zeros_like(lp), torch.zeros_like(bought)
        for i, p, own in done:
            panel = None
            if p.now is None and last is not None:                                           # the last lot was heard after the last look
                v = copy.copy(p)
                if last == "crossed panel":
                    v.y = torch.cat([p.y[:, :-LOTS[-1]], other[i][:, rows[0, -LOTS[-1]:]]], 1)
                if last == "repeated panel":
                    v.j, v.y = (torch.cat([t[:, :-LOTS[-1]], t[:, -2 * LOTS[-1]:-LOTS[-1]]], 1) for t in (p.j, p.y))
                v.weigh() if last.startswith("stale") else v.believe()                       # part() below draws from the halves as they stand
                v = v.part(v.kinds, seed * 31 + PREFIX + p.j.shape[1])
                panel = v.some(64)
                if last == "stale":
                    p.weigh()
            p.believe()                                                                      # and the belief is made anew before anything is written down
            q = p.part(p.kinds, seed * 31 + PREFIX + p.j.shape[1])
            q.artifact(own)
            q.sixty = q.sixty if panel is None else panel
            f = own.paid(p.j)
            g, chosen = after_fit(q, own, f)
            said[i], best[i] = q.said, chosen
            lp[i], bought[i], G[i] = E.deploy(g, f, None, None, None, donor=False), p.j.shape[1], fields(g)
        put(name, None, lp, s.book.released > 0, s.book.read, p0.meter)
        put(f"{name}, belief", None, said, s.book.released > 0, work=p0.meter)
        out["choice:" + name] = best.float()
        out["graph:" + name], out["bought:" + name] = G, bought.float()
        must(bool(s.book.closed.all()) and bool(((s.book.released > 0).sum(1) == bought).all()), "the book and the stop differ")
        for t in trace:                                                                      # what was foreseen, by lot; problems that had stopped have none
            W_ = out.setdefault(f"worth:{name}", torch.full((B, len(LOTS)), torch.nan, device="cuda"))
            W_[t.problems, t.stage] = t.worth
        note[name] = note.get(name, 0) + time.time() - t1
        return bought

    run("maker own", "maker own", WITH, full=True)
    run("maker own, crossed", "maker own", WITH, heard=other, full=True, stops=(16,))
    run("maker own, restored", "maker own", WITH, heard=true_, labels=true_.roll(7, 1), full=True, stops=(16,))
    for q in ("before", "after"):
        must(torch.equal(out[f"graph:maker own, {q}"], out[f"graph:maker own, restored, {q}"]), "not restored")
    must(torch.equal(out["arm:maker own, belief@16"], out["arm:maker own, restored, belief@16"]), "belief not restored")
    must(not torch.equal(out["graph:maker own, before"], out["graph:maker own, crossed, before"]), "the twin's replies change nothing")
    must(torch.equal(out["graph:maker own, before"][twin], out["graph:maker own, crossed, before"]), "with the twin's replies a problem writes the twin's graph: the two differ in something else than replies")
    say("    own maker", round(time.time() - t0), "s")
    for name in ("maker mixed", "covariance own", "covariance mixed", "waves"):
        run(name, name, WITH, stops=(16,))
    run("no words, maker own", "maker own", WITHOUT, stops=(16,))
    run("restart32", "waves", WITHOUT, stops=(32,), cold=True)
    # the same reader, maker and bank, started cold from all 32 labels with all the work the fixed run has spent up to there (F139)
    s, q = shop(), Reader(lib, sources["maker own"], bank, steps, rows, WITH)
    s._view, q.spend = view, float(out["done:maker own@32"].mean())
    q.begin(s, torch.Generator("cuda").manual_seed(seed + 5))
    q.listen(rows, s.buy(rows))
    q.artifact(s)
    f, had = fit(rows), s.taken.clone()
    g, _ = after_fit(q, s, f)
    put("restart32, same memory, belief", 32, q.said, had, work=q.meter)
    send("restart32, same memory, before", q.both["one"], had, (32,), work=q.meter), send("restart32, same memory, after", g, had, (32,), work=q.meter)
    say("    rivals", round(time.time() - t0), "s")
    # the episode that ends by itself, and its controls
    G, bar, blind = torch.stack([out[f"gain:maker own@{n}"] for n in (8, 16, 24)], 1), torch.tensor(locks["stop"], device="cuda"), torch.tensor(locks["blind"], device="cuda")
    early = (G[:, 0] + G[twin, 0]) / 2                                                       # known before any reply, the same for both twins
    must(torch.equal(G[:, 0], G[twin, 0]), "before any reply the twins are foreseen differently")

    def same(x, y, graph=True):
        """Forecasts to the last digit and, unless told that these arms have no graph, every field of the graph; a graph that is not there is an error"""
        return torch.equal(out["arm:" + x], out["arm:" + y]) and (not graph or out["graph:" + x].shape[1] == 4 + 2 * 65 * 65 and torch.equal(out["graph:" + x], out["graph:" + y]))
    on = lambda t, w, i: torch.ones_like(w, dtype=torch.bool)
    ends("forced", on)                                                                       # through the live path, nobody stops: must be the fixed reference at 32
    must(same("forced", "maker own at 32, after@32") and same("forced, belief", "maker own at 32, belief@32", graph=False), "the live path is another path")
    out["arm:planted graph"], out["graph:planted graph"] = out["arm:forced"], out["graph:forced"].clone()
    for q in ("released:", "fitted:", "used:", "cost:"):
        out[q + "planted graph"] = out[q + "forced"]
    out["graph:planted graph"][0, 4321] += 1                                                 # one number of one graph, no forecast: whoever compares has to see it
    must(not same("planted graph", "forced"), "a changed graph is not seen")
    for how in ("stale", "stale panel", "crossed panel", "repeated panel"):
        ends(f"forced, {how}", on, last=how)
    ends("forced, restored", on)
    must(same("forced", "forced, restored"), "not restored")
    bought = ends("live", lambda t, w, i: w > bar[t])
    full_ = bought == TOTALS[-1] - PREFIX
    out["alike:live"] = ((out["choice:live"] == out["choice:forced"]) & (out["graph:live"][:, :4] == out["graph:forced"][:, :4]).all(1) & ((out["graph:live"] - out["graph:forced"]).abs().amax(1) <= 1e-5) & ((out["arm:live"] - out["arm:forced"]).abs().flatten(1).amax(1) <= 2e-3)).float()     # a problem that bought everything is as in the reference, whoever stopped beside it
    late = torch.arange(64, device="cuda")[None] >= bought[:, None]
    again = ends("live, poisoned", lambda t, w, i: w > bar[t], torch.where(late, (true_ + 1) % W["k"][:, None], true_))
    must(torch.equal(bought, again) and same("live", "live, poisoned"), "a label nobody bought has spoken")
    met = torch.isfinite(out["worth:live"])
    far = float((out["worth:live"] - G).abs()[met].max())                                    # a smaller batch may round the last digit of a mean differently; the decisions have to be the same
    must(torch.equal(out["worth:live"][:, 0], G[:, 0]) and far <= 1e-6 and torch.equal((out["worth:live"] > bar)[met], (G > bar)[met]), f"what the live path foresees is not what the fixed path foresaw ({far})")
    again = ends("live, own signal", lambda t, w, i: G[i, t] > bar[t])                        # the signal of the fixed run, before it is exchanged between twins
    must(torch.equal(bought, again) and same("live", "live, own signal"), "its own signal replayed gives another episode")
    must(bool(out["alike:live"][full_].all()), "a neighbour that stopped has changed a problem")
    say("    live as the reference where everything was bought:", int(full_.sum()), "; own signal replayed at", int(met.sum()), "decisions; computed" if real else "decisions; readings of the same evidence recalled")
    ends("live, twin's signal", lambda t, w, i: G[twin[i], t] > bar[t])
    ends("live, blind rule", lambda t, w, i: early[i] > blind[t])
    must(int(ends("stop at 8", lambda t, w, i: torch.zeros_like(w, dtype=torch.bool)).sum()) == 0 and not bool(out["released:stop at 8"].any()), "a forced stop has bought")
    out["arm:planted@16"], out["used:planted@16"], out["released:planted@16"] = out["arm:maker own, after@16"], out["used:maker own, after@16"], out["released:maker own, after@16"].clone()
    out["released:planted@16"][0, 8] = True
    must(torch.equal(out["graph:stop at 8"], out["graph:stop at 8"][twin]), "without a reply the twins write different graphs")
    say("    live", round(time.time() - t0), "s; labels bought", {n: int((bought == n).sum()) for n in (0, 8, 16, 24)})
    # nothing heard: chosen by the trained reader without a reply; after the same work as the reader that hears; and the prefix three times
    s, q = shop(), Reader(lib, sources["maker own"], bank, steps, rows, WITH)
    s._view = view
    q.begin(s, torch.Generator("cuda").manual_seed(seed))
    q.artifact(s)
    must(torch.equal(fields(q.both["one"]), fields(q.both["one"])[twin]), "a reader that heard nothing parts the twins")
    send("blind, before", q.both["one"], none, (PREFIX, *TOTALS), work=q.meter)
    for n in TOTALS:
        f = fit(rows[:, :n - PREFIX])
        put("blind, bundle", n, E.deploy(q.both["bundle"], f, None, None, None, donor=False), none, f.given)
    s, q = shop(), Reader(lib, sources["maker own"], bank, steps, rows, WITH)
    s._view, q.target = view, {0: 0., **{n - PREFIX: float(out[f"done:maker own@{n}"].mean()) for n in TOTALS}}
    q.begin(s, torch.Generator("cuda").manual_seed(seed))
    base = torch.Generator("cuda")
    for t in range(len(LOTS)):                                                               # the same state, chance and work as the reader that hears; each lot of labels is the prefix again
        q.g = base.manual_seed(seed * 1009 + 8 * t)
        q.believe()
        q.listen(rows[:, 8 * t:8 * t + 8], torch.zeros(B, 8, dtype=torch.long, device="cuda"))      # never read: ``target`` makes every proof the same for all candidates
    q.believe()
    deaf = q.part(q.kinds, seed * 31 + TOTALS[-1])
    deaf.artifact(s)
    thrice = host.fitted(torch.cat([host.first] * 3, 1), torch.cat([host.first_y] * 3, 1), donor_rows=512)
    f = fit(rows[:, :0])
    for name, w in (("compute", f), ("replay", thrice)):
        g, _ = after_fit(deaf, s, w)
        put(f"{name}, after", PREFIX, E.deploy(g, w, None, None, None, donor=False), none, work=q.meter)
    old = CO.Composed(deaf.both["one"].inner, deaf.both["one"].outer, deaf.both["one"].place * 0 - 1, W["tables"], W["slots"])
    send("keep", old, none, (PREFIX, *TOTALS))
    for n in TOTALS:
        f = fit(rows[:, :n - PREFIX])
        put("keep, donor's rows", n, E.deploy(old, f, None, None, None, donor=True), none, f.given)
    say("    all", round(time.time() - t0), "s")
    return {k: v.cpu() for k, v in out.items()}


@torch.no_grad()
def effort(z, y, prv, sources, lib, settings, part, say, each=2):
    """Practice packets only: how good the belief gets with more work (first guesses, moves, chains). Is the search short of labels or short of work? -> {setting: (loss [3 totals, pairs, 2], right places, work a problem)}"""
    out, ours = {}, np.where(~prv["strange"].astype(bool))[0]
    some = np.array([i for h in sorted(set(z["history"].tolist())) for i in ours[z["history"][ours] == h][:each]])      # the first pairs of every history whose operations are of its kind
    for i0 in range(0, len(some), part):
        idx = some[i0:i0 + part]
        W, columns, count, memory, _ = NS.problems(z, y, idx)
        B, of, view = 2 * len(idx), torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2), None
        rows, yq = torch.arange(sum(LOTS), device="cuda").expand(B, -1), torch.as_tensor(prv["yq"][idx]).cuda().long().flatten(0, 1)
        away = torch.as_tensor(prv["away"][idx]).cuda().repeat_interleave(2, 0).float()
        place = torch.cat([torch.as_tensor(prv["node"][idx])[:, None], torch.as_tensor(prv["place"][idx])], 1).cuda().repeat_interleave(2, 0)
        for name, (source, kinds, pool, wide, steps) in settings.items():
            s = CO.Shop(**W)
            s.columns, s.count, src = columns, count, sources[source]
            s._view = view
            if src is not None:
                src.serve(of % (src.S if isinstance(src, Makers) else src.m).shape[0])
            t0 = time.time()

            def look(bought, p):
                if bought == 0:
                    return
                (q, _, _, _), w = p.believe()
                said = torch.logsumexp(p.forecast(s.asked, p.D["asked"], p.some(1024)), 1) - math.log(1024)
                l = -(said.gather(2, yq[..., None])[..., 0] * away).sum(1) / away.sum(1)
                same = ((q == place[:, None]).all(2) | (q == place[:, None, [0, 2, 1, 3]]).all(2)).float()
                out.setdefault((name, bought + PREFIX), []).append((l.cpu(), (same * w.exp()).sum(1).cpu(), p.meter.clone().cpu()))
            _, _, p = E.research_episode(None, s, FO.Budget((LOTS[0], sum(LOTS[1:]))), torch.Generator("cuda").manual_seed(100 + i0), look, policy=Reader(lib, src, memory["after 16"], steps, rows, WITH if kinds else WITHOUT, pool, wide))
            look(sum(LOTS), p)
            view = s._view
            say("   ", name, "pairs from", i0, round(time.time() - t0), "s", {n: (round(float(out[name, n][-1][0].mean()), 4), round(float(out[name, n][-1][1].mean()), 3)) for n in (TOTALS[0], TOTALS[-1])})
    return {k: [torch.cat([q[j] for q in v]) for j in range(3)] for k, v in out.items()}, some


@torch.no_grad()
def panels(z, y, idx, sources, lib, sizes, seed, say):
    """R000092/F141, practice only: does a larger search write better CANDIDATES, and does a better belief choose better among the same ones? Four searches on the same rows (normal, another normal, two normal ones together, large), each with a panel of 64
    drawn by its own belief; every panel is ranked by every belief after the real fit (paid rows, no donor's rows). No label of a question is used here: the forecasts of all candidates go to whoever judges -> {name: tensor [2 pairs, ...]}"""
    out, view = {}, None
    W, columns, count, memory, _ = NS.problems(z, y, idx)
    B, src = 2 * len(idx), sources["maker own"].serve(torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2) % sources["maker own"].S.shape[0])
    rows, b, S = torch.arange(sum(LOTS), device="cuda").expand(B, -1), torch.arange(B, device="cuda")[:, None], {}
    for name, (size, key) in {"normal": (sizes["normal"], seed), "normal again": (sizes["normal"], seed + 50), "large": (sizes["large"], seed)}.items():
        s = CO.Shop(**W)
        s.columns, s.count, s._view = columns, count, view

        def look(bought, p):
            if bought == 0:
                return
            p.believe()
            q = p.part(p.kinds, key * 31 + bought)
            q.artifact(s)
            S[name, bought] = q, p.meter.clone()
        _, _, p = E.research_episode(None, s, FO.Budget((LOTS[0], sum(LOTS[1:]))), torch.Generator("cuda").manual_seed(key), look, policy=Reader(lib, src, memory["after 16"], size[2], rows, WITH, size[0], size[1]))
        look(sum(LOTS), p)
        view = s._view
    # which questions choose (R000093/F142): all 256; those beyond the border, where the new operation is at work and which are judged; as many drawn by chance. Told by the public rows alone
    out_, g = s.outside(s.asked), torch.Generator("cuda").manual_seed(seed + 9)
    r = torch.rand(out_.shape[0] // 2, out_.shape[1], device="cuda", generator=g).repeat_interleave(2, 0).argsort(1).argsort(1)
    masks = {"all": torch.ones_like(out_), "outside": out_, "as many by chance": r < out_.sum(1, keepdim=True)}
    for q, m in masks.items():
        out[f"mask:{q}"] = m
    for n in (LOTS[0], sum(LOTS)):
        f = s.fitted(s.open[b, rows[:, :n]], W["labels"][b, rows[:, :n]], donor_rows=512)
        A, C = S["normal", n][0], S["normal again", n][0]
        ev = torch.stack([torch.logsumexp(torch.stack([e for _, e in q.halves], 1), 1) for q in (A, C)], 1)      # two searches are weighed by what the labels say of each; places are kept in that share, no answer is looked at
        first = (torch.softmax(ev, 1)[:, :1] * 64).round().long()
        both = tuple(torch.where((torch.arange(64, device="cuda")[None] < first).view(B, 64, *(1,) * (t.ndim - 2)), t, u) for t, u in zip(A.sixty, C.sixty))
        P = {q: S[q, n][0].sixty for q in ("normal", "normal again", "large")} | {"two normal": both}
        say_ = {q: S[q, n][0].said for q in ("normal", "normal again", "large")}
        w = torch.log_softmax(ev, 1)[..., None, None]
        say_["two normal"] = torch.logsumexp(torch.stack([say_["normal"], say_["normal again"]], 1) + w, 1)
        t = n + PREFIX
        for q, cand in P.items():
            G = [A.written([v[:, i] for v in cand]) for i in range(64)]
            F_ = torch.stack([E.deploy(g, f, None, None, None, donor=False) for g in G], 1)  # [B, 64, questions, C], every candidate after its own fit
            out[f"candidates:{q}@{t}"], out[f"graphs:{q}@{t}"] = F_.exp() if q == "normal" else F_.exp().half(), torch.stack([fields(g)[:, ::7] for g in G], 1).half()
            for r, said in say_.items():
                each = (said.exp()[:, None] * F_.clamp(min=math.log(1e-4))).sum(3)           # [B, 64, questions]
                for k, m in masks.items():
                    score = (each * m[:, None]).sum(2)
                    out[f"choice:{q}, ranked by {r}, {k}@{t}"] = score.argmax(1)
                    if q == r == "normal":
                        out[f"score:{q}, ranked by {r}, {k}@{t}"] = score
                if q == r == "normal":                                                       # forecasts inside the border changed at will: a choice made outside may not move, one made on all may
                    upset = torch.where(out_[:, None], each, each.flip(1) * 3)
                    must_ = (upset * out_[:, None]).sum(2).argmax(1)
                    assert torch.equal(must_, out[f"choice:{q}, ranked by {r}, outside@{t}"]), "a question inside the border has moved a choice made outside"
        for q in say_:
            out[f"belief:{q}@{t}"] = say_[q].exp().half()
            out[f"work:{q}@{t}"] = sum(S[u, n][1] for u in (("normal", "normal again") if q == "two normal" else (q,)))
    return {k: v.cpu() for k, v in out.items()}


def panels_read(z, prv, some, say):
    """The judge's part (practice): losses of the chosen and of the best candidate of every panel, by history"""
    yq, away, h = prv["yq"][some].reshape(-1, 256).astype(int), np.repeat(prv["away"][some], 2, 0), np.repeat(z["history"], 2)
    H, L = sorted(set(z["history"].tolist())), {}


    def lost(p, on=away):
        w = lambda v, *more: v.reshape(len(yq), *(1,) * (p.ndim - 3), *more)
        return -(np.log(np.maximum(np.take_along_axis(p.astype(np.float64), w(yq, 256, 1), p.ndim - 1)[..., 0], 1e-4)) * w(on, 256)).sum(-1) / w(on.sum(1))
    for k in (q for q in z.files if q.startswith("candidates:")):
        each, name, t = lost(z[k]), *k[11:].split("@")
        L[f"best of {name}", t] = each.min(1)
        for c in (q for q in z.files if q.startswith(f"choice:{name}, ranked by") and q.endswith("@" + t)):
            L[f"{name}, ranked by {c.split('ranked by ')[1].split('@')[0]}", t] = np.take_along_axis(each, z[c][:, None], 1)[:, 0]
            if name == "normal" and "ranked by normal," in c:                                # what the choice costs inside the border, where nothing had to change
                L[f"inside: {name}, ranked by {c.split('ranked by ')[1].split('@')[0]}", t] = np.take_along_axis(lost(z[k], ~away.astype(bool)), z[c][:, None], 1)[:, 0]
        L[f"belief of {name}", t] = lost(z[f"belief:{name}@{t}"])
    by = {k: torch.tensor([v[h == q].mean() for q in H]) for k, v in L.items()}
    for (k, t), v in sorted(by.items(), key=lambda q: (q[0][1], q[0][0])):
        say(f"{t} labels  {k:44s} {float(v.mean()):.4f}")
    for t in sorted({t for _, t in by}):
        R = lambda p, r, m="all": f"{p}, ranked by {r}, {m}"
        for a, c in (("best of large", "best of normal"), ("best of large", "best of two normal"), ("best of normal again", "best of normal"), (R("large", "normal"), R("normal", "normal")), (R("large", "large"), R("normal", "large")),
                     (R("large", "large"), R("two normal", "two normal")), (R("normal", "large"), R("normal", "normal")), (R("large", "large"), R("normal", "normal")), (R("normal again", "normal"), R("normal", "normal")),
                     (R("normal", "normal", "outside"), R("normal", "normal")), (R("normal", "normal", "outside"), R("normal", "normal", "as many by chance")), (R("large", "large", "outside"), R("large", "large")),
                     ("inside: " + R("normal", "normal", "outside"), "inside: " + R("normal", "normal"))):
            say(f"{t} labels  {a}  better than  {c}:", evidence.pair(by[c, t], by[a, t], len(H)))


def packet(prefix, salt, H, each, seed, say, more=0):
    """Practice twins in the format of NESTED2: my kinds (kinds.py, ``salt``; strangers: salt + 50), my generator, readouts of the families held out from every training.
    ``more``: beside the 64 natural rows, as many more natural ones, and as many of the learner's own design: two of the 64 with some of their columns exchanged (half of them, a quarter, or one). The host's law answers them as it answers any row"""
    from swm2.investigation import episodes as EP
    r, g, own, odd = np.random.default_rng(seed), torch.Generator("cuda").manual_seed(seed), KI.draw(salt, H), KI.draw(salt + 50, H)
    P, Y, V, banks, T = [], [], [], np.zeros((H, 3, 4, 65, 65), np.float16), 256
    G = FO.grid()[0]
    for h in range(H):
        lived = own[h].operations(64, g)
        x = torch.randn(1, 4096, 2, device="cuda", generator=g).expand(64, -1, -1)
        like = torch.corrcoef(lived(x)).abs()
        two = [0, int(torch.where(lived.ok, like[0], 9.).argmin())] if bool(lived.ok[0]) else lived.ok.nonzero()[:2, 0].tolist()
        lib, few = I.Waves(4, g), lambda i: torch.tensor([i], device="cuda")
        table = lambda i: lived(G[None], few(two[i])).view(65, 65)
        for q in range(4):                                                                   # words as a learner finds them: the operation, not quite; the rest is noise
            t = BK.units((table(q % 2) if q < 3 else 0) + (.25 if q < 2 else .7 if q < 3 else 1.) * lib(G[None].expand(4, -1, -1))[q].view(65, 65))
            banks[h, 1, q], banks[h, 0, q] = t.cpu().numpy(), BK.units(t + .5 * lib(G[None].expand(4, -1, -1))[(q + 1) % 4].view(65, 65)).cpu().numpy() * (q < 2)
        for c, strange in [(c, 0) for c in range(2) for _ in range(each)] + [(0, 1)]:
            for t in range(200):
                kind, d, k = (odd if strange else own)[h], int(r.integers(8, 21)), int(r.integers(2, 5))
                n = 1024 + 2048 + 2048
                X, cols = r.normal(size=(n, d)), [int(i) for i in r.permutation(d)[:8]]
                O_ = kind.operations(3, g)
                if not bool(O_.ok.all()):
                    continue
                Xt = torch.as_tensor(X, device="cuda", dtype=torch.float32)
                do = lambda o, i, a, b: o(torch.stack([a, b], -1)[None], few(i))[0]
                unit = lambda v: (v - v[-2048:].mean()) / (v[-2048:].std() + 1e-9)
                node, side, e = int(r.integers(2)), int(r.choice([-1, 1])), cols[4:7]
                if more:
                    r2 = np.random.default_rng([seed, h, len(P), t])
                    base = X[1024:3072][side * X[1024:3072, cols[7]] >= 0][:64]
                    i, j, share = r2.integers(64, size=more), r2.integers(64, size=more), r2.choice([.5, .5, .25, 1.01 / d], size=more)
                    X = np.concatenate([X[:3072], np.where(r2.random((more, d)) < share[:, None], base[j], base[i]), X[3072:]])
                    n, Xt = len(X), torch.as_tensor(X, device="cuda", dtype=torch.float32)
                Q = [unit(do(lived, two[i], Xt[:, cols[2 * i]], Xt[:, cols[2 * i + 1]])) for i in (0, 1)]
                laws = [torch.stack(Q, 1)]
                for f in ((O_, 0) if strange else (lived, two[c]), (O_, 1)):
                    u = Q.copy()
                    u[node] = unit(do(O_, 2, unit(do(*f, Xt[:, e[0]], Xt[:, e[1]])), Xt[:, e[2]]))
                    laws.append(torch.stack(u, 1))
                s = EP._score(str(r.choice(list(EP.HELD_FAM))), r, torch.cat(laws).double().cpu().numpy()).reshape(3, n)
                edges = np.quantile(s[0][-2048:], np.arange(1, k) / k)
                L, inside, pool = [np.searchsorted(edges, v) for v in s], side * X[:, cols[7]] < 0, np.arange(1024, 3072)
                ins, off = pool[inside[pool]], pool[~inside[pool]]
                rate = [float((L[i][off] != L[j][off]).mean()) for i, j in ((0, 1), (0, 2), (1, 2))]
                if len(np.unique(L[0][ins[:8]])) < 2 or np.bincount(L[0][:1024], minlength=k).min() < 1024 / k / 3 or not all(.2 <= v <= .8 for v in rate[:2]) or not .12 <= rate[2] <= .8:
                    continue
                break
            else:
                raise SystemExit(f"no pair found for kind {h}")
            asked, turn, names = np.sort(np.r_[ins[200:328], off[200:328]]), r.permutation(2), r.permutation(k)
            zero, scale = r.normal(0, 3, (2, d)), np.exp(r.normal(0, 1, (2, d)))
            see = lambda i, x: np.concatenate([(x + zero[i]) * scale[i], np.zeros((len(x), 20 - d))], 1).astype(np.float32)
            true = [np.where(inside, L[0], L[1 + i]) for i in turn]
            sold = np.r_[off[:64], off[328:328 + more], 3072:3072 + more] if more else off[:64]
            assert len(off) >= 328 + more and not inside[sold].any(), "a row on the wrong side of the border"
            P.append(dict(lots=len(sold), d=d, k=k, history=h, donor_X=see(0, X[:1024]), donor_y=names[L[0][:1024]].astype(np.uint8), first_y=names[L[0][ins[:8]]].astype(np.uint8), here=see(1, X[np.r_[ins[:8], sold, asked]]), binding=np.array([cols[:2], cols[2:4]])))
            Y.append(np.stack([names[v[sold]] for v in true]).astype(np.uint8))
            V.append(dict(unseen=turn, node=node, place=np.array(e), strange=strange, inner=c, away=~inside[asked], yq=np.stack([names[v[asked]] for v in true]).astype(np.uint8), rate=np.array(rate)))
        say("  history", h, "tries of the last", t + 1)
    o, st = r.permutation(len(P)), lambda D: {q: np.stack([np.asarray(D[i][q]) for i in o]) for q in D[0]}
    pub = st(P)
    for q in ("donor_X", "here"):
        X = pub.pop(q)
        m, s = X.mean(1, keepdims=True), X.std(1, keepdims=True)
        s = np.where(s > 0, s, 1)
        pub |= {f"{q}_half": ((X - m) / s).astype(np.float16), f"{q}_zero": m, f"{q}_scale": s}
    banks[:, 2] = np.roll(banks[:, 1], -1, 0)
    np.savez_compressed(prefix + "_public.npz", **pub, banks=banks), np.savez_compressed(prefix + "_replies.npz", replies=np.stack([Y[i] for i in o])), np.savez_compressed(prefix + "_private.npz", **st(V))
    np.savez_compressed(prefix + "_past.npz", salt=salt, histories=H, seed=seed)             # my pasts are drawn by family.py when they are needed


def sources_of(past, H, kw, say, store):
    """What every history has learned of its kind, and what the mixed past teaches; kept on disk as soon as it is made"""
    z = dict(np.load(past, allow_pickle=False))
    have = torch.load(store, weights_only=False) if os.path.exists(store) else {}
    if "salt" in z:
        shelf = I.readouts(1024, int(z["seed"]) + 1)
        P = lambda h: FA.world(1024, f"{int(z['salt'])}.{h}", int(z["seed"]) + 700 + (99 if h == "mixed" else h), M=24, Q=1, donors=shelf)
    else:
        R = K1.readouts(z)
        P = lambda h: K1.past(z, R, h)
    for h in ["mixed", *range(H)]:
        if h in have:
            continue
        D, t = P(h), time.time()
        torch.manual_seed(0)
        M, note = MK.practise(MK.Maker(z=8, wide=96, layers=3, rest=int(kw.get("rest", 32))).cuda(), D, FA.cut, its=int(kw.get("its", 2000)), batch=int(kw.get("batch", 64)), codes=int(kw.get("codes", 2048)), K=int(kw.get("K", 32)))
        S, _ = SP.practise(SP.Span(D=192, lengths=(.5, 1., 2.)), D, FA.cut)
        have[h] = (M.cpu().state_dict(), S.m.cpu(), S.L.cpu(), {k: v for k, v in note.items() if k != "book"})
        torch.save(have, store + ".tmp"), os.replace(store + ".tmp", store)
        say("  past", h, note["kept"], note["held_out"], round(time.time() - t), "s")

    def maker(h):
        M = MK.Maker(z=8, wide=96, layers=3, rest=int(kw.get("rest", 32)))
        M.load_state_dict(have[h][0])
        return M.cuda().eval()

    def span(h):
        S = SP.Span(D=192, lengths=(.5, 1., 2.))
        S.m, S.L = have[h][1].cuda(), have[h][2].cuda()
        return S
    return {"maker own": Makers([maker(h) for h in range(H)]), "maker mixed": Makers([maker("mixed")]), "covariance own": Spans([span(h) for h in range(H)]), "covariance mixed": Spans([span("mixed")]), "waves": None}


def losses(prv, z):
    """{arm: loss beyond the border [pairs, 2]}"""
    broken = [q for q in z["seconds"].tolist() if q.startswith("BROKEN")]
    if broken:
        raise SystemExit(f"not read, checks are broken: {broken}")
    lost, away = {}, prv["away"]
    for a in (q for q in z.files if q.startswith("arm:")):
        p = np.maximum(np.take_along_axis(z[a].astype(np.float64), prv["yq"][..., None].astype(int), 3)[..., 0], 1e-4)
        lost[a[4:]] = -(np.log(p) * away[:, None]).sum(2) / away.sum(1)[:, None]
    return lost


def lock(pub, prv, z, say, price=None):
    """Practice only: the price of a label at which the best fixed horizons are nearest to each other (there a decision is worth most), and for that price the best fixed horizon, one threshold for the live rule and one for the rule that knows only the
    prefix. Every rule is judged by its own graph's loss at its horizon plus price x labels, all twins alike"""
    lost, N = losses(prv, z), np.array([8, 16, 24, 32])
    at = np.stack([lost["stop at 8"], lost["maker own, after@16"], lost["maker own at 24, after@24"], lost["maker own at 32, after@32"]], -1).reshape(-1, 4)      # [problems, horizons]
    G = np.stack([z[f"gain:maker own@{n}"] for n in (8, 16, 24)], -1)
    early, G = np.repeat(G[..., 0].mean(1), 2), G.reshape(-1, 3)
    say("loss at 8, 16, 24, 32 labels", at.mean(0).round(4).tolist(), "; foreseen worth of a lot, mean", G.mean(0).round(4).tolist(), "; its correlation with the real fall", [round(float(np.corrcoef(G[:, t], at[:, t] - at[:, t + 1])[0, 1]), 3) for t in range(3)])
    grid = np.arange(.0005, .02, .0005)
    if price is None:
        gap = [np.diff(np.sort((at + c * N).mean(0))[:3]).sum() for c in grid]               # three horizons nearly tie
        price = float(grid[int(np.argmin(gap))])
    net = at + price * N

    def horizon(on):
        """[problems, 3] goes on -> index of the horizon"""
        return np.where(~on[:, 0], 0, np.where(~on[:, 1], 1, np.where(~on[:, 2], 2, 3)))
    fixed = net.mean(0)
    cuts = np.quantile(G, np.linspace(0, 1, 41))
    live = [net[np.arange(len(net)), horizon(G > c)].mean() for c in cuts]
    e = np.quantile(early, np.linspace(0, 1, 21))
    blind = [(net[np.arange(len(net)), np.where(early > c, hi, lo)].mean(), c, lo, hi) for c in e for lo in range(4) for hi in range(lo, 4)]
    b = min(blind)
    say("price of a label", price, "; fixed", dict(zip(N.tolist(), fixed.round(4).tolist())), "; live", round(min(live), 4), "at", round(float(cuts[int(np.argmin(live))]), 4), "; prefix rule", round(b[0], 4), "threshold", round(float(b[1]), 4), "horizons", N[b[2]], N[b[3]],
        "; best horizon known", round(float(net.min(1).mean()), 4))
    c, big = float(cuts[int(np.argmin(live))]), 9.
    lo, hi = b[2], b[3]
    say(f"locks: stop={c:.4f},{c:.4f},{c:.4f} blind=" + ",".join(f"{-big if t < lo else float(b[1]) if t < hi else big:.4f}" for t in range(3)), f"price={price} fixed={N[int(fixed.argmin())]}")


def reading(pub, prv, z, say, price=0.):
    """Losses beyond the border, by history; intervals over histories"""
    H, lost = sorted(set(pub["history"].tolist())), losses(prv, z)
    odd = prv["strange"].astype(bool)[:, None]
    G = {"recurring": ~odd & (prv["unseen"] == 0), "novel": ~odd & (prv["unseen"] == 1), "strange": np.repeat(odd, 2, 1)}
    by = {(a, w): torch.tensor([v[pub["history"] == h][m[pub["history"] == h]].mean() for h in H]) for a, v in lost.items() for w, m in G.items()}
    for a in sorted(lost):
        say(f"{a:58s}", *(f"{w} {float(by[a, w].mean()):.4f}" for w in G))
    ask = [(f"maker own, after@{n}", b) for n in (16, 32) for b in (f"maker own, before@{n}", f"maker own, after, ranking crossed@{n}", f"covariance own, after@{n}", f"covariance mixed, after@{n}", f"maker mixed, after@{n}", f"waves, after@{n}", f"no words, maker own, after@{n}",
                                                                 f"blind, before@{n}", f"keep@{n}")]
    ask += [("maker own, after@32", "restart32 at 32, after@32"), ("maker own at 32, after@32", "restart32 at 32, after@32"), ("maker own at 32, belief@32", "restart32 at 32, belief@32"), ("maker own, belief@16", "covariance own, belief@16"), ("maker own, belief@16", "restart32 at 32, belief@32")]
    for a, b in ask:
        if a in lost and b in lost:
            say(f"{a} better than {b}:", *(f"{w} {evidence.pair(by[b, w], by[a, w], len(H))}" for w in G))
    F_ = "forced"
    for b in ("forced, stale", "forced, stale panel", "forced, crossed panel", "forced, repeated panel", "restart32, same memory, after@32", "restart32 at 32, after@32", "maker own, after@32"):
        if b in lost:
            say(f"last lot: {F_} better than {b}:", *(f"{w} {evidence.pair(by[b, w], by[F_, w], len(H))}" for w in G))
    if "arm:live" in z.files and price:
        paid = {a: v + price * (z["cost:" + a] if "cost:" + a in z.files else 0) for a, v in lost.items()}
        net = {(a, w): torch.tensor([v[pub["history"] == h][m[pub["history"] == h]].mean() for h in H]) for a, v in paid.items() for w, m in G.items()}
        for b in ("live, twin's signal", "live, blind rule", "stop at 8", "maker own, after@16", "maker own at 24, after@24", "maker own at 32, after@32"):
            say(f"at {price} a label: live better than {b}:", *(f"{w} {evidence.pair(net[b, w], net['live', w], len(H))}" for w in G))
        say("live, labels", {w: round(float(z["cost:live"][m].mean()), 1) for w, m in G.items()})
    return by


if __name__ == "__main__":
    contract.check()
    kw, a, t0 = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q), [q for q in sys.argv[1:] if "=" not in q], time.time()
    say = lambda *q: print(*q, flush=True)
    if a[0] == "lock":                                                                       # twins.py lock PUBLIC PRIVATE OUT [price=]
        lock(dict(np.load(a[1])), dict(np.load(a[2])), np.load(a[3]), say, float(kw["price"]) if "price" in kw else None)
        raise SystemExit
    if a[0] == "export":                                                                     # twins.py export OUT ANSWERS GRAPHS: what the judge gets; every field of the graphs that have to agree, in a file of its own
        z = np.load(a[1])
        assert not [q for q in z["seconds"].tolist() if q.startswith("BROKEN")], "checks are broken"
        whole = {k: z[k].astype(np.float16) for k in z.files if k.startswith("graph:") and z[k].shape[-1] == 4 + 2 * 65 * 65}
        asked = [k for k in whole if k[6:] in ("forced", "maker own at 32, after@32", "forced, restored", "planted graph", "live", "live, own signal", "live, poisoned", "live, twin's signal", "stop at 8")]
        thin = lambda v: v.astype(np.float16) if v.dtype == np.float32 and v.ndim > 2 else v
        np.savez_compressed(a[2], **{k: thin(z[k]) for k in z.files if k not in whole})
        np.savez_compressed(a[3], graph_of=z["graph_of"], **{k: whole[k] for k in asked})
        say({q: round(os.path.getsize(q) / 1e6, 1) for q in a[2:4]}, "MB;", len(asked), "arms with whole graphs")
        raise SystemExit
    if a[0] == "read":
        reading(dict(np.load(a[1])), dict(np.load(a[2])), np.load(a[3]), say, float(kw.get("price", 0)))
        raise SystemExit
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    if a[0] == "make":
        packet(a[1], int(kw.get("salt", 1)), int(kw.get("histories", 8)), int(kw.get("each", 2)), int(kw.get("seed", 9400)), say, int(kw.get("pool", 0)))
        raise SystemExit
    if a[0] == "learn":                                                                      # twins.py learn PAST OUT: only the past is opened, the makers and covariances of its histories are kept for ``answer``
        past = np.load(a[1], allow_pickle=False)
        sources_of(a[1], int(past["histories"]) if "histories" in past.files else int(kw["histories"]), kw, say, a[2].replace(".npz", "") + ".sources.pt")
        say("done", round(time.time() - t0), "s")
        raise SystemExit
    z, y = dict(np.load(a[2], allow_pickle=False)), np.load(a[3], allow_pickle=False)["replies"]
    H, store = len(z["banks"]), a[4].replace(".npz", "")
    src, lib = sources_of(a[1], H, kw, say, store + ".sources.pt"), O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300))
    say("sources", round(time.time() - t0), "s")
    if a[0] == "panels":                                                                     # twins.py panels PAST PUBLIC REPLIES OUT PRIVATE [pairs=32 part=8]
        prv, odd = dict(np.load(a[5])), np.load(a[5])["strange"].astype(bool)
        some = np.where(~odd)[0][:int(kw.get("pairs", 1000))]
        sizes = dict(normal=(4096, 64, 40), large=(32768, 512, 200)) if kw.get("small") else dict(normal=(16384, 256, 100), large=(32768, 512, 200))
        parts = [some[i:i + int(kw.get("part", 8))] for i in range(0, len(some), int(kw.get("part", 8)))]
        done = []
        for i, idx in enumerate(parts):
            done.append(panels(z, y, idx, src, lib, sizes, 500 + i, say))
            say("  pairs", (i + 1) * len(parts[0]), "of", len(some), round(time.time() - t0), "s")
        np.savez_compressed(a[4].replace(".npz", ".panels.npz"), history=z["history"][some], pairs=some, sizes=np.array([f"{k}={v}" for k, v in sizes.items()]), **{k: torch.cat([d[k] for d in done]).numpy() for k in done[0]})
        panels_read(np.load(a[4].replace(".npz", ".panels.npz")), prv, some, say)
        raise SystemExit
    if a[0] == "effort":                                                                     # twins.py effort PAST PUBLIC REPLIES OUT PRIVATE
        prv = dict(np.load(a[5]))
        settings = {f"guesses {q}, chains {w}, moves {m}": ("maker own", True, q, w, m) for q, w, m in ((4096, 64, 40), (16384, 256, 100), (32768, 512, 200))}
        R, some = effort(z, y, prv, src, lib, settings, int(kw.get("part", 16)), say, int(kw.get("each", 2)))
        names, h = list(settings), torch.as_tensor(z["history"][some]).repeat_interleave(2)
        by = {k: torch.tensor([float(v[0][h == g].mean()) for g in range(H)]) for k, v in R.items()}
        for n in (TOTALS[0], TOTALS[-1]):
            for q in names:
                say(f"{n} labels, {q}: loss {float(by[q, n].mean()):.4f} right places {float(R[q, n][1].mean()):.3f} work {float(R[q, n][2].mean()) / 1e6:.0f} million; better than the one before",
                    evidence.pair(by[names[names.index(q) - 1], n], by[q, n], H) if q != names[0] else "")
        torch.save(R, a[4].replace(".npz", ".effort.pt"))
        raise SystemExit
    three = lambda q, other: [float(v) for v in kw.get(q, other).split(",")]
    locks = dict(stop=three("stop", ".02,.02,.02"), blind=three("blind", ".02,.03,.04"))
    say("locks", locks)
    done, note = torch.load(store + ".part.pt", weights_only=False) if os.path.exists(store + ".part.pt") else ([], {})
    parts = np.array_split(np.arange(len(z["k"])), max(1, math.ceil(len(z["k"]) / int(kw.get("part", 12)))))[:int(kw.get("parts", 1000))]
    for i, idx in enumerate(parts):
        if i < len(done):
            continue
        done.append(answered(z, y, idx, src, int(kw.get("steps", 100)), 11 + i, locks, lib, say, note, real=i == 0 or "real" in kw))
        torch.save((done, note), store + ".part.tmp"), os.replace(store + ".part.tmp", store + ".part.pt")
        say("  pairs", int(idx[-1]) + 1, "of", len(z["k"]), round(time.time() - t0), "s")
    pairs = lambda v: v.view(-1, 2, *v.shape[1:]).numpy()
    arms = [k[4:] for k in done[0] if k.startswith("arm:")]
    named = np.array([(q, next((g for g in (q, q.split("@")[0]) if "graph:" + g in done[0]), "")) for q in arms])      # which graph belongs to which arm
    np.savez_compressed(a[4], graph_of=named, computed=np.array(["everything" if i == 0 or "real" in kw else "repeated readings recalled" for i in range(len(parts))]), **{k: pairs(torch.cat([d[k] for d in done])) for k in done[0]}, **{"budget:" + k[4:]: np.array(int(k.split("@")[1]) if "@" in k else TOTALS[-1]) for k in done[0] if k.startswith("arm:")}, seconds=np.array([f"{k}={v:.0f}" for k, v in note.items()]))
    say("done", round(time.time() - t0), "s", {k: round(v) for k, v in note.items()}, round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
