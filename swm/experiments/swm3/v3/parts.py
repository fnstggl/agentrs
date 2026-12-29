"""Round 48: what do parts found in earlier problems save, in labels to a fixed quality, when a NEW problem is put together from them?   python parts.py NAME seed=.. [streams=128 kinds=waves,named gb=7]       No learned part.
History as in carried.py: 12 problems, two operations nobody has, 16 paid labels each, grouped by the reader itself. Then twins with one prefix (donor, rows, questions, place): beyond the border one quantity is u = g(f(a, b), c).
"joined": f AND g are the two operations of the history, in a composition never met; "unseen": neither was ever met. Not said: quantity, columns, order, which ideas, whether any idea fits.
Labels are bought 8, 8, 16, 32 (after 8 free first rows) through episode.research_episode; after every purchase a copy of the policy writes ONE graph (and, apart, a bundle of 16), which is refitted by episode.deploy from exactly the labels paid so far
(with 512 of the donor's rows and without: both told, the same for every arm). So every arm gives a curve over labels, and the price of a fixed quality can be read off.
Belief: four populations (f old or new) x (g old or new), a quarter each, weighed by the proof of the labels.  Arms with their OWN rows: scratch (new, new); memory.  On memory's rows, from the same populations: scratch's reading; one part (round 46: g always new);
foreign (ideas of another stream, the new ones shared); crossed (the twin's replies). true: the true graph; keep: the donor's. Streams are the units, 16 blocks."""
import copy
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import absent as A
import carried as CA
import kept as KP
import ordinary as O
import refined as F

K, N, POOL, TRUST, LADDER, C = CA.K, CA.N, CA.POOL, CA.TRUST, CA.LADDER, I.C
LOTS, STOPS, ALL = (8, 8, 16, 32), (8, 16, 32, 64), ((True, True), (True, False), (False, True), (False, False))
from types import SimpleNamespace


def flows(v, like, steps, g, eps, leaps=8):
    """Moves along the slope of the proof (Hamiltonian, the normal prior turned exactly): v [B, K, ...], ``like`` [B, K], ``eps`` [B] the step size, learned on the way -> v, proof, eps"""
    B, K, tail = *v.shape[:2], (None,) * (v.ndim - 2)

    def slope(x):
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            l = like(x)
            return l.detach(), torch.autograd.grad(l.sum(), x)[0]
    now, d = slope(v)
    for _ in range(steps):
        m = torch.randn(v.shape, device=v.device, generator=g)
        e = (eps[:, None] * torch.exp(.4 * torch.randn(B, K, device=v.device, generator=g))).clamp(1e-4, 1.)[(...,) + tail]
        x, k, dx, l = v, m, d, now
        for _ in range(leaps):
            k = k + e / 2 * dx
            x, k = x * torch.cos(e) + k * torch.sin(e), k * torch.cos(e) - x * torch.sin(e)
            l, dx = slope(x)
            k = k + e / 2 * dx
        two = lambda t: (t ** 2).flatten(2).sum(2) / 2
        a = (l - two(x) - two(k)) - (now - two(v) - two(m))
        a = torch.where(torch.isfinite(a), a, -torch.inf)
        yes = torch.rand(B, K, device=v.device, generator=g).log() < a
        v, d, now = torch.where(yes[(...,) + tail], x, v), torch.where(yes[(...,) + tail], dx, d), torch.where(yes, l, now)
        eps = (eps * torch.exp(.3 * (a.clamp(max=0).exp().mean(1) - .7))).clamp(1e-3, 1.)
    return v, now, eps


class Parts(CA.Material):
    def __init__(self, lib, memory=None, steps=200, given=None, how="one", kinds=ALL, turns=False, pool=POOL, wide=256, trust=TRUST, grow=True, carry=False, slope=True):
        """``turns``: f and g are moved in turn, not together; ``wide``: chains; ``pool``: first guesses"""
        super().__init__(lib, memory, steps, given, how)
        self.turns, self.pool, self.wide, self.trust, self.grow, self.carry, self.slope = turns, pool, wide, trust, grow, carry, slope
        self.kinds = kinds if memory is not None else ((False, False),)

    def stored(self, n, like=None):
        """``like`` [B, n]: the same idea again, another of its functions"""
        V, m = self.memory
        idea = torch.multinomial(m.float(), n, replacement=True, generator=self.g) if like is None else like
        i = idea * V.shape[2] + torch.randint(V.shape[2], (self.B, n), device="cuda", generator=self.g)
        return V.flatten(1, 2).gather(1, i[..., None].expand(-1, -1, 40)), idea

    def half(self, kind):
        B, g, K, POOL, TRUST, r, new = self.B, self.g, self.wide, self.pool, self.trust, torch.arange(self.B, device="cuda")[:, None], [q for q in (0, 1) if not kind[q]]
        draw = lambda q, n: self.stored(n) if kind[q] else (self.lists(n), torch.full((B, n), -1, device="cuda"))
        p, fs, ids = self.somewhere(POOL), *map(list, zip(draw(0, POOL), draw(1, POOL)))
        ev, keep = torch.zeros(B, device="cuda"), []
        if self.y.shape[1] == 0:
            return (p[:, :4 * K], fs[0][:, :4 * K], fs[1][:, :4 * K], torch.stack(ids, 2)[:, :4 * K]), ev
        now, last = torch.cat([self.proof(*(t[:, i:i + 1024] for t in (p, *fs))) for i in range(0, POOL, 1024)], 1), 0.
        for step in LADDER:
            w = (step - last) * TRUST * now
            ev, last = ev + torch.logsumexp(w, 1) - math.log(w.shape[1]), step
            i = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)
            p, fs, ids, now = p[r, i], [f[r, i] for f in fs], [d[r, i] for d in ids], now[r, i]
            rounds = max(1, (self.steps // 2 if step == 1. else self.steps // 8) // 10)
            for t in range(rounds):
                for some in ([[q] for q in new] if self.turns else [new] if new else []):    # functions nobody has: moved by slices
                    v, now, _ = F.slices(torch.stack([fs[q] for q in some], 2) if len(some) == 2 else fs[some[0]], lambda v: step * TRUST * self.proof(p, *(fs[q] if q not in some else (v[:, :, some.index(q)] if len(some) == 2 else v) for q in (0, 1))), 10 // (1 + (self.turns and len(new) == 2)), g)
                    for q in some:
                        fs[q] = v[:, :, some.index(q)] if len(some) == 2 else v
                    now = now / (step * TRUST)
                for _ in range(3 if new else 12):                                            # another place, other stored functions (of any idea or of the same), or all of it
                    move = torch.randint(4, (B, K), device="cuda", generator=g)              # 0: place; 1, 2: a stored part; 3: everything stored and the place
                    p2 = torch.where(((move == 0) | (move == 3))[..., None], self.places[r, torch.randint(24, (B, K), device="cuda", generator=g)], p)
                    f2, d2 = list(fs), list(ids)
                    for q in (0, 1):
                        if kind[q]:
                            same = torch.rand(B, K, device="cuda", generator=g) < .5
                            (a, ia), (b, ib), on = self.stored(K), self.stored(K, ids[q]), (move == q + 1) | (move == 3)
                            f2[q], d2[q] = torch.where(on[..., None], torch.where(same[..., None], b, a), fs[q]), torch.where(on, torch.where(same, ib, ia), ids[q])
                    l = self.proof(p2, *f2)
                    yes = torch.rand(B, K, device="cuda", generator=g).log() < step * TRUST * (l - now)
                    p, now = torch.where(yes[..., None], p2, p), torch.where(yes, l, now)
                    fs, ids = [torch.where(yes[..., None], a, b) for a, b in zip(f2, fs)], [torch.where(yes, a, b) for a, b in zip(d2, ids)]
                if step == 1. and t >= rounds // 3:
                    keep.append((p, *fs, torch.stack(ids, 2)))
        keep = keep[-4:]
        return tuple(torch.cat([q[i] for q in keep], 1) for i in range(4)), ev

    def proofs(self, p, f, h):
        """[B, K, n]: log probability of every label"""
        return CA.says(self.value(self.X, p, f, h), self.cu, p[..., 0], self.shop.k).gather(3, self.y[:, None, :, None].expand(-1, p.shape[1], -1, 1))[..., 0]

    def grown(self, kind):
        """The same population, but the new labels are let in by small steps: each time as much of them as leaves half of the particles effective (every problem at its own pace), then moves. ``carry``: goes on from the particles
        of the labels before (their state stays between purchases); otherwise all labels are new. -> as half()"""
        B, g, K, r, new = self.B, self.g, self.wide, torch.arange(self.B, device="cuda")[:, None], [q for q in (0, 1) if not kind[q]]
        draw = lambda q, n: self.stored(n) if kind[q] else (self.lists(n), torch.full((B, n), -1, device="cuda"))
        n, was = self.y.shape[1], self.past.get(kind) if self.carry else None
        if was is None:
            p, fs, ids = self.somewhere(self.pool), *map(list, zip(draw(0, self.pool), draw(1, self.pool)))
            ev, m = torch.zeros(B, device="cuda"), 0
        else:
            p, fs, ids, ev, m = was
            fs, ids = list(fs), list(ids)
        old, step = torch.arange(n, device="cuda") < m, torch.zeros(B, device="cuda")
        weights = lambda step: torch.where(old[None], 1., step[:, None])[:, None] * self.trust
        each, keep, stage = torch.cat([self.proofs(*(t[:, i:i + 1024] for t in (p, *fs))) for i in range(0, p.shape[1], 1024)], 1), [], 0
        while True:
            fresh, lo, hi = self.trust * each[..., m:].sum(2), step.clone(), torch.ones(B, device="cuda")
            ess = lambda s: 1 / (torch.softmax((s - step)[:, None] * fresh, 1) ** 2).sum(1)
            for _ in range(20):                                                              # how far this problem may go
                mid = (lo + hi) / 2
                ok = ess(mid) >= .5 * K
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
            to = torch.where(ess(torch.ones_like(step)) >= .5 * K, 1., torch.maximum(lo, (step + .02).clamp(max=1.)))
            to = torch.ones_like(to) if stage >= 60 else to
            w = (to - step)[:, None] * fresh
            ev, step, stage = ev + torch.logsumexp(w, 1) - math.log(w.shape[1]), to, stage + 1
            i, done = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g), bool((step == 1).all())
            p, fs, ids = p[r, i], [f[r, i] for f in fs], [d[r, i] for d in ids]
            wt = weights(step)
            score = lambda p, *f: (self.proofs(p, *f) * wt).sum(2)
            now = score(p, *fs)
            for t in range(self.steps // 10 if done else 1):
                if new:
                    v, like = torch.stack([fs[q] for q in new], 2) if len(new) == 2 else fs[new[0]], lambda v: score(p, *(fs[q] if q not in new else (v[:, :, new.index(q)] if len(new) == 2 else v) for q in (0, 1)))
                    if self.slope:
                        v, now, self.eps[kind] = flows(v, like, 4, g, self.eps.get(kind, torch.full((B,), .1, device="cuda")))
                    v, now = self.slid(v, like, 2 if self.slope else 10)
                    for q in new:
                        fs[q] = v[:, :, new.index(q)] if len(new) == 2 else v
                for _ in range(3 if new else 12):
                    p, fs, ids, now = self.jump(kind, p, fs, ids, now, score)
                if done and t >= self.steps // 30:
                    keep.append((p, *fs, torch.stack(ids, 2)))
            if done:
                break
            each = self.proofs(p, *fs)
        self.stages, keep = stage, keep[-4:]
        if self.carry:
            self.past[kind] = (p, fs, ids, ev, n)
        return tuple(torch.cat([q[i] for q in keep], 1) for i in range(4)), ev

    def slid(self, v, like, steps):
        return F.slices(v, like, steps, self.g)[:2]

    def somewhere(self, n, now=None):
        """Places by chance [B, n, 4]; ``now``: where the particles stand (for readers with many places)"""
        return self.places[torch.arange(self.B, device="cuda")[:, None], torch.randint(24, (self.B, n), device="cuda", generator=self.g)]

    def jump(self, kind, p, fs, ids, now, score):
        """Another place, other stored functions (of any idea or of the same), or all of it"""
        B, K, g, r = *p.shape[:2], self.g, torch.arange(self.B, device="cuda")[:, None]
        move = torch.randint(4, (B, K), device="cuda", generator=g)
        p2, f2, d2 = torch.where(((move == 0) | (move == 3))[..., None], self.somewhere(K, p), p), list(fs), list(ids)
        for q in (0, 1):
            if kind[q]:
                same = torch.rand(B, K, device="cuda", generator=g) < .5
                (a, ia), (b, ib), on = self.stored(K), self.stored(K, ids[q]), (move == q + 1) | (move == 3)
                f2[q], d2[q] = torch.where(on[..., None], torch.where(same[..., None], b, a), fs[q]), torch.where(on, torch.where(same, ib, ia), ids[q])
        l = score(p2, *f2)
        yes = torch.rand(B, K, device="cuda", generator=g).log() < l - now
        return torch.where(yes[..., None], p2, p), [torch.where(yes[..., None], a, b) for a, b in zip(f2, fs)], [torch.where(yes, a, b) for a, b in zip(d2, ids)], torch.where(yes, l, now)

    def begin(self, shop, rng):
        super().begin(shop, rng)
        self.past, self.eps = {}, {}

    def believe(self):
        if self.now is None:
            r = torch.arange(self.B, device="cuda")[:, None]
            self.X, self.cu = self.shop.open[r, self.j], self.D["open"].transpose(1, 2)[r, self.j].transpose(1, 2)
            self.halves = [self.given_new if kind == (False, False) and getattr(self, "given_new", None) is not None else (self.grown if self.grow and self.y.shape[1] else self.half)(kind) for kind in self.kinds]
            self.weigh()
        return self.now

    def weigh(self):
            w = torch.log_softmax(torch.stack([ev for _, ev in self.halves], 1), 1)
            self.share, n = w.exp(), self.halves[0][0][0].shape[1]
            self.now = tuple(torch.cat([q[i] for q, _ in self.halves], 1) for i in range(4)), (w[..., None] - math.log(n)).expand(-1, -1, n).flatten(1)

    def part(self, kinds, seed):
        """The same reading with some of its populations only"""
        q = copy.copy(self)
        q.g, q.kinds, q.halves = torch.Generator("cuda").manual_seed(seed), kinds, [self.halves[self.kinds.index(k)] for k in kinds]
        q.weigh()
        return q


@torch.no_grad()
def recipients(S, op, kind, seed, tries=12, M=256, Q=256, rows=1024):
    """As carried.recipients, but in the first twin BOTH operations are the history's (two different ones), in the second both are new"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    n, P, L = lambda *s: torch.randn(*s, device="cuda", generator=g), S * tries, rows + 8 + M + Q
    s, far, r = torch.arange(S, device="cuda").repeat_interleave(tries), torch.arange(L, device="cuda") >= rows + 8, torch.arange(P, device="cuda")
    X, R = n(P, L, 7), dict(W=n(P, 12, 2) * 1.2, p=torch.rand(P, 12, device="cuda", generator=g) * 6.3, o=n(P, 12), k=torch.randint(2, C + 1, (P,), device="cuda", generator=g))
    X[..., 6] = X[..., 6].abs() * torch.where(far, 1., -1.)
    slots = torch.stack([torch.randperm(6, generator=c)[:4] for _ in range(P)]).cuda()
    col, old, G = (lambda j: X.gather(2, j[:, None, None].expand(-1, L, 1))[..., 0]), [I.Waves(P, g), I.Waves(P, g)], FO.grid()
    q = torch.stack([old[i](torch.stack([col(slots[:, 2 * i]), col(slots[:, 2 * i + 1])], 2)) for i in (0, 1)], 2)
    z = (torch.sin(q[:, :rows] @ R["W"].transpose(1, 2) + R["p"][:, None]) @ R["o"][..., None])[..., 0].sort(1).values
    j = torch.arange(1, C, device="cuda")[None]
    R["cuts"] = torch.where(j < R["k"][:, None], z.gather(1, (j * rows / R["k"][:, None]).long().clamp(max=rows - 1)), torch.inf)
    place = CO.places(slots, 6)[r, torch.randint(24, (P,), device="cuda", generator=g)]
    first = torch.randint(2, (P,), device="cuda", generator=g)                               # which of the two is inside
    if kind == "waves":
        fresh = [I.Waves(P, g), I.Waves(P, g)]
    else:                                                                                    # two names the history does not have
        met = [op.names(i) for i in s.tolist()]
        two = [[v for v in torch.randperm(len(A.ST.KNOWN), generator=c).tolist() if v not in met[i]][:2] for i in range(P)]
        fresh = [lambda x, e=e: torch.stack([A.named(two[i][e], x[i]) for i in range(len(x))]) for e in (0, 1)]
    pairs = [(lambda x: op(s * 2 + first, x), lambda x: op(s * 2 + 1 - first, x)), tuple(fresh)]
    inside, c3, shift = torch.stack([col(place[:, 1]), col(place[:, 2])], 2), col(place[:, 3]), torch.randperm(L - rows - 8, device="cuda", generator=g) + rows + 8

    def label(a, h):
        v = q.clone()
        v[r, :, place[:, 0]] = torch.where(far[None], h(torch.stack([a, c3], 2)), q[r, :, place[:, 0]])
        return I.truth(R, v)
    d, ok, ys = (lambda v, w: (v[:, rows + 8:] != w[:, rows + 8:]).float().mean(1)), torch.ones(P, dtype=torch.bool, device="cuda"), []
    for f, h in pairs:
        a = f(inside)
        b, y = a.clone(), label(a, h)
        b[:, rows + 8:] = a[:, shift]
        ok &= (d(y, I.truth(R, q)) > .15) & (d(y, label(b, h)) > .15)
        ys.append(y)
    ok = (ok & (d(*ys) > .15)).view(S, tries)
    assert bool(ok.any(1).all()), "a stream without a usable problem"
    w = torch.arange(S, device="cuda") * tries + ok.float().argmax(1)
    grid, two_, a_, b_ = (lambda f: f(G.expand(P, -1, -1)).view(P, 65, 65)[w]), lambda v: v.repeat_interleave(2, 0), rows + 8, rows + 8 + M
    T = torch.stack([grid(f) for f in old], 1)
    true = CO.Composed(*(torch.stack([grid(pairs[t][e]) for t in (0, 1)], 1).flatten(0, 1) for e in (0, 1)), two_(place[w]), two_(T), two_(slots[w]))
    Y = torch.stack([y[w] for y in ys], 1).flatten(0, 1)
    cut = lambda i, j: two_(X[w, i:j])
    return dict(first=cut(rows, a_), first_y=Y[:, rows:a_], open_=cut(a_, b_), asked=cut(b_, L), donor_X=cut(0, rows), donor_y=Y[:, :rows], k=two_(R["k"][w]), slots=two_(slots[w]), tables=two_(T),
                missing=torch.zeros(2 * S, dtype=torch.long, device="cuda"), labels=Y[:, a_:b_]), SimpleNamespace(y=Y[:, b_:], true=true, ideas=two_(torch.stack([first, 1 - first], 1)[w]))


@torch.no_grad()
def play(S, kind, seed, lib, steps, part=64, length=12, labels=16, lots=LOTS):
    """-> losses {(arm, what, labels bought, donor's rows): [2 S]}, notes"""
    L, note, t0, bank = {}, {}, time.time(), {}
    ps, which, op = KP.world(S, length, 2, kind, seed, give=True)
    W, H = recipients(S, op, kind, seed + 5)
    M, owner = KP.stream(ps, which, "kept", lib, m=labels, lots=(4, 4, 8), give=True)[3:]
    print("    history", kind, round(time.time() - t0), "s; ideas a stream", round(float((M.n > 0).sum(1).float().mean()), 2), flush=True)
    stops = [sum(lots[:t + 1]) for t in range(len(lots))]
    for i in torch.arange(2 * S, device="cuda").split(part):
        fields, st = {k: v[i] for k, v in W.items()}, i // 2
        y, true, view = H.y[i], CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots"))), None
        shop = lambda heard=None: CO.Shop(**fields, heard=heard)
        view, far = shop().view(), (st + 1) % S
        mine, theirs, b = (M.V[st], M.n[st]), (M.V[far], M.n[far]), torch.arange(len(i), device="cuda")[:, None]
        loss = lambda lp: -lp.gather(2, y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        def judged(name, what, n, art, s):
            q = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
            for donor in (True, False):
                L.setdefault((name, what, n, donor), []).append(loss(E.deploy(art, q, None, None, None, donor=donor)))

        def written(name, q, n, s):
            q.artifact(s)
            for what, a in q.both.items():
                judged(name, what, n, a, s)
            L.setdefault((name, "belief", n, True), []).append(loss(q.said))
            put = lambda k, v: note.setdefault(f"{name}, {n}: {k}", []).append(v.float())
            have = [(q.chosen[3][:, e] >= 0) & (owner[st].gather(1, q.chosen[3][:, e:e + 1].clamp(min=0))[:, 0] == H.ideas[i, e]) for e in (0, 1)]
            put("right place", (q.chosen[0] == true.place).all(1)), put("right idea inside", have[0]), put("right idea outside", have[1]), put("all three right", (q.chosen[0] == true.place).all(1) & have[0] & have[1])
            put("belief: both old", q.share[:, 0] if len(q.kinds) == 4 else torch.zeros(len(i))), put("belief: both new", q.share[:, -1])

        def run(name, memory, given=None, heard=None, new=None, also=()):
            s, kept = shop(heard), {}
            s._view = view

            def fork(n, p):                                                                  # before the next purchase the graph is written down; one reading serves it and the purchase
                if n == 0:
                    return
                p.given_new = None if new is None else new[n]
                p.believe()
                kept[n] = p.halves[-1]
                for word, kinds in ((name, p.kinds), *also):
                    written(word, p.part(kinds, seed * 31 + int(i[0]) + n), n, s)
            _, _, p = E.research_episode(None, s, FO.Budget(tuple(lots)), torch.Generator("cuda").manual_seed(seed + int(i[0])), fork, policy=Parts(lib, memory, steps, given))
            fork(stops[-1], p)
            return s, kept
        s, _ = run("scratch", None)
        own, new = run("memory", mine, also=(("one part", ((True, False), (False, False))), ("scratch, memory's rows", ((False, False),))))
        run("foreign", theirs, own.rows, new=new), run("memory, crossed", mine, own.rows, heard=W["labels"][i ^ 1])
        for n in stops:
            judged("true", "one", n, true, own), judged("keep", "one", n, CO.Composed(true.inner, true.outer, true.place * 0 - 1, true.tables, true.slots), own)
        print("    new problems", int(i[-1]) + 1, "of", 2 * S, round(time.time() - t0), "s", {a: [round(float(torch.cat(L[a, "one", n, True])[::2].mean()), 3) for n in stops] for a in ("scratch", "memory", "true")}, flush=True)
    return {k: torch.cat(v) for k, v in L.items()}, {k: torch.cat(v) for k, v in note.items()}


def table(L, note, stops):
    out, pair = {}, CA.pair
    for t, twin in enumerate(("joined", "unseen")):
        get, loss, over = lambda *k: L[k][t::2], {}, {}
        for a, x, n, d in L:
            loss.setdefault(f"{a}, {x}" + ", donor's rows" * d, {})[n] = round(float(L[a, x, n, d][t::2].mean()), 4)
        for x, d in (("one", True), ("one", False), ("bundle", True), ("bundle", False), ("belief", True)):
            word = x + ", donor's rows" * d
            for n in stops:
                for a, b in (("memory", "scratch"), ("memory", "one part"), ("memory", "foreign"), ("memory", "memory, crossed"), ("memory", "scratch, memory's rows"), ("one part", "scratch, memory's rows"), ("foreign", "scratch, memory's rows"), ("scratch, memory's rows", "scratch")):
                    over.setdefault(f"{word}: {a} over {b}", {})[n] = pair(get(b, x, n, d), get(a, x, n, d))
                if x != "belief":
                    over.setdefault(f"{word}: memory over keep", {})[n] = pair(get("keep", "one", n, d), get("memory", x, n, d))
                for m in stops:                                                              # the price of a quality: memory after n labels against scratch after m
                    if n < m:
                        over.setdefault(f"{word}: memory after {n} over scratch after", {})[m] = pair(get("scratch", x, m, d), get("memory", x, n, d))
        out[twin] = dict(loss=loss, over=over, notes={k: round(float(v[t::2].mean()), 3) for k, v in note.items()})
    return out


@torch.no_grad()
def rival(kw):
    """Practice: how strong does the reading from scratch get with more work? Rows by chance, the same for every setting"""
    contract.check()
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, S, seed = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("streams", 32)), int(kw.get("seed", 9950))
    _, _, op = KP.world(S, 2, 2, "waves", seed, give=True)
    W, H = recipients(S, op, "waves", seed + 5)
    s = CO.Shop(**W)
    rows = torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(i))[:64] for i in range(s.B)]).cuda()
    for q in kw["ways"].split(","):                                                          # steps:turns:chains:first guesses:trust
        a, base = q.split(":"), None
        for n in (int(m) for m in kw.get("labels", "16,64").split(",")):
            t0, p = time.time(), Parts(lib, None, int(a[0]), rows, turns=a[1] == "1", wide=int(a[2]), pool=int(a[3]), trust=float(a[4]), grow=a[1] in "gchs", carry=a[1] in "cs", slope=a[1] in "hs")
            p.begin(s, torch.Generator("cuda").manual_seed(1))
            for x, y in ((0, 8), (8, 16), (16, 32), (32, 64)) if p.carry else ((0, n),):
                if y <= n:
                    p.listen(rows[:, x:y], W["labels"].gather(1, rows[:, x:y])), p.believe()
            l = []
            for _ in range(4):
                p.artifact(s)
                l.append(-p.said.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1))
            fit, own = torch.stack(l).mean(0), p.forecast(s.open[:, :], p.D["open"], p.some(64)).gather(3, W["labels"][:, None, :, None].expand(-1, 64, -1, 1))[..., 0].gather(2, rows[:, None, :n].expand(-1, 64, -1)).mean()
            print("    ", q.ljust(24), n, "labels: loss", round(float(fit.mean()), 4), "+-", round(float(fit.std() / math.sqrt(len(fit))), 4), "on the bought rows", round(-float(own), 4), round(time.time() - t0), "s; stages", getattr(p, "stages", None), flush=True)


if __name__ == "__main__" and sys.argv[1] == "rival":
    rival(dict(a.split("=", 1) for a in sys.argv[2:]))
elif __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, steps, seed, S, res = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("steps", 200)), int(kw["seed"]), int(kw.get("streams", 128)), {}
    for kind in kw.get("kinds", "waves,named").split(","):
        L, note = play(S, kind, seed + 100 * (1 + (kind == "named")), lib, steps)
        R = table(L, note, STOPS)
        for twin, d in R.items():
            for k in ("loss", "over", "notes"):
                for q, v in d[k].items():
                    print("    ", kind, twin, k.ljust(5), q.ljust(60), v, flush=True)
        res[kind] = R | dict(by_problem={" / ".join(map(str, k)): [round(float(z), 5) for z in v] for k, v in L.items()})
    RD.save(f"v3_parts_{name}", dict(seed=seed, streams=S, steps=steps, lots=LOTS, results=res, seconds=round(time.time() - t0), complete=True,
                                     costs=dict(history_labels=192, first_labels=8, donor_rows_in_the_belief=1024, donor_rows_in_the_fit=[512, 0])))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
