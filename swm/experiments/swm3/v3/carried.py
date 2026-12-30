"""Round 46, linked: is an operation inferred in earlier problems MATERIAL for a new one, and is it left alone where it does not fit? python carried.py NAME [streams=128 tune=48 kinds=waves,named seed=.. gb=7]        No learned part.
1. A history (kept.stream): 12 problems, 2 operations that nobody has, 16 paid labels each; nobody says which problem needs which. What stays: ideas (128 functions each, inferred from the rows of the problems that were recognised as one).
2. New problems in TWINS (compose.Shop, R000076/F124): one donor's law over two known quantities; beyond the border ONE of them is u = g(f(a, b), c), g new. In the first twin f is one of the two operations of the history, in the second an
   operation never met; donor, rows, questions, place and g are the same, so nothing before the labels tells them apart. Not said: which quantity, which columns (its two and one of two columns nobody read so far), which order, whether an old
   idea fits and which. 16 labels are bought (8, 8) through episode.research_episode.
3. One explicit graph (or a bundle of 16) goes to episode.deploy: fresh readout from the 16 bought rows, unchanged again from 32 common ones (with 512 of the donor's rows or without: locked on practice for every arm by itself).
Belief: half of it says "an old idea is inside" (ideas by how often they were used), half says "all is new"; each half is a population of particles (place, f, g), tempered from the prior to the proof of the labels, which also says how
much each half counts.  scratch: the second half alone.  Arms on the SAME rows (bought by scratch): memory; memory, frequency odds (old to new 12 : 1, as kept.stream has it); memory, halves fixed (one half each whatever the labels say); memory, crossed (hears the twin's replies); restored; foreign
(the ideas of another stream); rebuilt (ideas inferred anew from the raw rows kept with them, same moves); triples (a flat wave function of three columns, list); no reply (memory before any label); keep (the donor's graph); true.
Then memory with its OWN purchases. Streams are the units; twins are read apart ("shared", "unseen")."""
import copy
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import bank as BK, compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import absent as A
import evidence
import kept as KP
import ordinary as O
import refined as F

K, N, TRUST, POOL, LADDER, C, BINS = 128, 65536, .85, 16384, (.08, .2, .4, .7, 1.), I.C, I.BINS
pair = lambda a, b: evidence.pair(a, b, 16)
GRIDS = FO.GRID


def at(v, a, b):
    """Functions v [B, K, 40] at points of their own a, b [B, K, n]"""
    W, p, o = F.unpack(v)
    m, s = F.level(W, p, o)
    z = a[..., None] * W[:, :, None, :, 0] + b[..., None] * W[:, :, None, :, 1] + p[:, :, None]
    return ((torch.einsum("bknw,bkw->bkn", torch.sin(z), o) - m) / s).clamp(-4, 4)


def says(u, curves, node, k):
    """Values u [B, K, n], curves [B, 2, n, C, BINS], node [B, K] -> log probabilities [B, K, n, C], the decoder of inventor.decode"""
    B, P, n = u.shape
    z = (u.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.long().clamp(max=BINS - 2)
    base = ((node[..., None] * n + torch.arange(n, device=u.device)) * C)[..., None] + torch.arange(C, device=u.device)                    # [B, K, n, C]
    f, at_ = curves.flatten(1), (base * BINS + i[..., None]).flatten(1)
    a, b, t = f.gather(1, at_).view(B, P, n, C), f.gather(1, at_ + 1).view(B, P, n, C), (z - i)[..., None]
    ok = (torch.arange(C, device=u.device)[None] < k[:, None])[:, None, None]
    p = torch.softmax(((1 - t) * a + t * b).float().masked_fill(~ok, -torch.inf), -1)
    return ((1 - I.DOUBT) * p + I.DOUBT * ok / k[:, None, None, None]).clamp(min=1e-12).log()


@torch.no_grad()
def recipients(S, op, pool, kind, seed, tries=8, M=256, Q=256, rows=1024, extra=32, fresh=None, need=.15):
    """Twins, one pair a stream: shop fields, host's sheet (answers of the questions, common rows, the true graph) [2 S]; even: f from the history, odd: f never met"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    n, P, L = lambda *s: torch.randn(*s, device="cuda", generator=g), S * tries, rows + 8 + M + Q + extra
    s, far = torch.arange(S, device="cuda").repeat_interleave(tries), torch.arange(L, device="cuda") >= rows + 8
    X, R = n(P, L, 7), dict(W=n(P, 12, 2) * 1.2, p=torch.rand(P, 12, device="cuda", generator=g) * 6.3, o=n(P, 12), k=torch.randint(2, C + 1, (P,), device="cuda", generator=g))
    X[..., 6] = X[..., 6].abs() * torch.where(far, 1., -1.)
    slots, r = torch.stack([torch.randperm(6, generator=c)[:4] for _ in range(P)]).cuda(), torch.arange(P, device="cuda")
    col, old, G = (lambda j: X.gather(2, j[:, None, None].expand(-1, L, 1))[..., 0]), [I.Waves(P, g), I.Waves(P, g)], FO.grid()
    q = torch.stack([old[i](torch.stack([col(slots[:, 2 * i]), col(slots[:, 2 * i + 1])], 2)) for i in (0, 1)], 2)
    z = (torch.sin(q[:, :rows] @ R["W"].transpose(1, 2) + R["p"][:, None]) @ R["o"][..., None])[..., 0].sort(1).values
    j = torch.arange(1, C, device="cuda")[None]
    R["cuts"] = torch.where(j < R["k"][:, None], z.gather(1, (j * rows / R["k"][:, None]).long().clamp(max=rows - 1)), torch.inf)
    place = CO.places(slots, 6)[r, torch.randint(24, (P,), device="cuda", generator=g)]
    which = s * pool + torch.randint(pool, (P,), device="cuda", generator=g)
    names = torch.randint(len(A.ST.KNOWN), (P,), generator=c).tolist()
    new = fresh[1](P, g) if fresh else I.Waves(P, g) if kind == "waves" else (lambda x: torch.stack([A.named(names[i], x[i]) for i in range(len(x))]))
    met = [op.names(i) for i in s.tolist()] if kind == "named" else None                      # names of the history's operations: the unseen one is none of them, nor the outer one
    odd = None if met is None else [next(v for v in torch.randperm(len(A.ST.KNOWN), generator=c).tolist() if v not in met[i] and v != names[i]) for i in range(P)]
    other = fresh[0](P, g) if fresh else I.Waves(P, g) if kind == "waves" else (lambda x: torch.stack([A.named(odd[i], x[i]) for i in range(len(x))]))
    inside = torch.stack([col(place[:, 1]), col(place[:, 2])], 2)
    a, a2 = op(which, inside), other(inside)
    shift = torch.randperm(L - rows - 8, device="cuda", generator=g) + rows + 8

    def label(a):
        v = q.clone()
        v[r, :, place[:, 0]] = torch.where(far[None], new(torch.stack([a, col(place[:, 3])], 2)), q[r, :, place[:, 0]])
        return I.truth(R, v)
    y, y2, ok = label(a), label(a2), torch.ones(P, dtype=torch.bool, device="cuda")
    d = lambda v, w: (v[:, rows + 8:] != w[:, rows + 8:]).float().mean(1)
    for v, l in ((a, y), (a2, y2)):
        b = v.clone()
        b[:, rows + 8:] = v[:, shift]
        ok &= (d(l, I.truth(R, q)) > .15) & (d(l, label(b)) > .15)                           # the change matters, and so does the inner operation
    ok = (ok & (d(y, y2) > need)).view(S, tries)
    assert bool(ok.any(1).all()), "a stream without a usable problem"
    w = torch.arange(S, device="cuda") * tries + ok.float().argmax(1)
    grid = lambda f, *k: f(*k, G.expand(P, -1, -1)).view(P, 65, 65)[w]
    T, a_, b_ = torch.stack([grid(f) for f in old], 1), rows + 8, rows + 8 + M
    two = lambda v: v.repeat_interleave(2, 0)
    true = CO.Composed(torch.stack([grid(op, which), grid(other)], 1).flatten(0, 1), two(grid(new)), two(place[w]), two(T), two(slots[w]))
    Y = torch.stack([y[w], y2[w]], 1).flatten(0, 1)
    cut = lambda v, i, j: Y[:, i:j] if v is y else two(v[w, i:j])
    return dict(first=cut(X, rows, a_), first_y=cut(y, rows, a_), open_=cut(X, a_, b_), asked=cut(X, b_, b_ + Q), donor_X=cut(X, 0, rows), donor_y=cut(y, 0, rows), k=two(R["k"][w]), slots=two(slots[w]), tables=two(T), missing=torch.zeros(2 * S, dtype=torch.long, device="cuda"),
                labels=cut(y, a_, b_)), SimpleNamespace(y=cut(y, b_, b_ + Q), common=(cut(X, b_ + Q, L), cut(y, b_ + Q, L)), true=true, idea=two(which[w] % pool))


class Material:
    """Policy for forge.episode. ``memory``: (functions [B, ideas, 128, 40], problems of each idea [B, ideas]) or None"""

    def __init__(self, lib, memory=None, steps=200, given=None, how="one", old=.5):
        self.lib, self.memory, self.steps, self.given, self.how, self.prior = lib, memory, steps, given, how, old

    def begin(self, shop, rng):
        self.shop, self.g, self.B, self.D, self.places = shop, rng, shop.B, shop.view(), CO.places(shop.slots, shop.open.shape[2] - 1)
        self.j, self.y, self.now = torch.zeros(self.B, 0, dtype=torch.long, device="cuda"), torch.zeros(self.B, 0, dtype=torch.long, device="cuda"), None

    def lists(self, n):
        return F.packed(self.lib, torch.randint(N, (self.B, n), device="cuda", generator=self.g))

    def stored(self, n):
        V, m = self.memory
        i = torch.multinomial(m.float(), n, replacement=True, generator=self.g) * V.shape[2] + torch.randint(V.shape[2], (self.B, n), device="cuda", generator=self.g)
        return V.flatten(1, 2).gather(1, i[..., None].expand(-1, -1, 40)), i // V.shape[2]

    def value(self, X, p, f, h):
        """Particles (places [B, K, 4], f, h [B, K, 40]) at rows X [B, n, d] -> [B, K, n]"""
        r, Xt = torch.arange(self.B, device="cuda")[:, None], X.transpose(1, 2)
        a, b, c = (Xt[r, p[..., i]] for i in (1, 2, 3))
        return at(h, at(f, a, b), c)

    def proof(self, p, f, h):
        if self.y.shape[1] == 0:
            return torch.zeros(p.shape[:2], device="cuda")
        l = says(self.value(self.X, p, f, h), self.cu, p[..., 0], self.shop.k)
        return l.gather(3, self.y[:, None, :, None].expand(-1, p.shape[1], -1, 1))[..., 0].sum(2)

    def half(self, old):
        """One population, tempered -> particles of the last moves (p, f, h, idea [B, K']) and the log evidence [B]"""
        B, g, r = self.B, self.g, torch.arange(self.B, device="cuda")[:, None]
        p = self.places[r, torch.randint(24, (B, POOL), device="cuda", generator=g)]
        f, idea = self.stored(POOL) if old else (self.lists(POOL), torch.full((B, POOL), -1, device="cuda"))
        h, ev, keep = self.lists(POOL), torch.zeros(B, device="cuda"), []
        if self.y.shape[1] == 0:
            return (p[:, :4 * K], f[:, :4 * K], h[:, :4 * K], idea[:, :4 * K]), ev
        now, last = torch.cat([self.proof(*(t[:, i:i + 1024] for t in (p, f, h))) for i in range(0, POOL, 1024)], 1), 0.
        for step in LADDER:
            w = (step - last) * TRUST * now
            ev, last = ev + torch.logsumexp(w, 1) - math.log(w.shape[1]), step
            i = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)
            p, f, h, idea = p[r, i], f[r, i], h[r, i], idea[r, i]
            rounds = (self.steps // 2 if step == 1. else self.steps // 8) // 10
            for t in range(max(1, rounds)):
                if old:
                    h, now, _ = F.slices(h, lambda v: step * TRUST * self.proof(p, f, v), 10, g)
                else:
                    v, now, _ = F.slices(torch.stack([f, h], 2), lambda v: step * TRUST * self.proof(p, v[:, :, 0], v[:, :, 1]), 10, g)
                    f, h = v[:, :, 0], v[:, :, 1]
                now = now / (step * TRUST)
                for _ in range(3):                                                           # another place, another stored function, or both
                    p2, move = self.places[r, torch.randint(24, (B, K), device="cuda", generator=g)], torch.randint(3, (B, K), device="cuda", generator=g)
                    p2 = torch.where((move != 1)[..., None], p2, p) if old else p2
                    f2, i2 = self.stored(K) if old else (f, idea)
                    f2, i2 = torch.where((move != 0)[..., None], f2, f), torch.where(move != 0, i2, idea)
                    l = self.proof(p2, f2, h)
                    yes = torch.rand(B, K, device="cuda", generator=g).log() < step * TRUST * (l - now)
                    p, f, idea, now = torch.where(yes[..., None], p2, p), torch.where(yes[..., None], f2, f), torch.where(yes, i2, idea), torch.where(yes, l, now)
                if step == 1. and t >= rounds // 3:
                    keep.append((p, f, h, idea))
        keep = keep[-4:]
        return tuple(torch.cat([q[i] for q in keep], 1) for i in range(4)), ev

    def believe(self):
        """-> particles [B, K''] of both halves with log weights"""
        if self.now is None:
            r = torch.arange(self.B, device="cuda")[:, None]
            self.X, self.cu = self.shop.open[r, self.j], self.D["open"].transpose(1, 2)[r, self.j].transpose(1, 2)
            self.halves = [self.half(old) for old in ((True, False) if self.memory is not None else (False,))]
            self.weigh()
        return self.now

    def weigh(self):
            halves, odds = self.halves, torch.tensor([self.prior, 1 - self.prior] if self.memory is not None else [1.], device="cuda").log()
            w = torch.log_softmax(torch.stack([ev for _, ev in halves], 1) + odds, 1)
            self.old = w[:, 0].exp() if self.memory is not None else torch.zeros(self.B, device="cuda")
            n = halves[0][0][0].shape[1]
            self.now = tuple(torch.cat([q[i] for q, _ in halves], 1) for i in range(4)), (w[..., None] - math.log(n)).expand(-1, -1, n).flatten(1)

    def forecast(self, X, curves, parts, chunk=64):
        p, f, h, _ = parts
        return torch.cat([says(self.value(X, p[:, i:i + chunk], f[:, i:i + chunk], h[:, i:i + chunk]), curves, p[:, i:i + chunk, 0], self.shop.k) for i in range(0, p.shape[1], chunk)], 1)

    def some(self, n):
        parts, w = self.believe()
        i, r = torch.multinomial(w.exp(), n, replacement=True, generator=self.g), torch.arange(self.B, device="cuda")[:, None]
        return tuple(t[r, i] for t in parts)

    def ask(self, lot):
        q = self.some(256)
        P, even = self.forecast(self.shop.open, self.D["open"], q), torch.zeros(self.B, 256, device="cuda")
        j = I.worth(P, even, self.forecast(self.shop.asked, self.D["asked"], q), ~self.shop.taken, lot, self.g) if self.given is None else self.given[:, self.j.shape[1]:self.j.shape[1] + lot]
        r = torch.arange(self.B, device="cuda")[:, None]
        return j, torch.logsumexp(P[r, :, j], 2) - math.log(256)

    def listen(self, j, y):
        self.j, self.y, self.now = torch.cat([self.j, j], 1), torch.cat([self.y, y], 1), None

    def artifact(self, shop):
        """``one``: of 64 graphs drawn by the belief the one whose forecasts of the questions the belief itself expects to do best; ``bundle``: 16 drawn"""
        many = self.some(64)
        P, G = self.forecast(shop.asked, self.D["asked"], many), FO.grid()
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        best = torch.einsum("bqc,bkqc->bk", self.said.exp(), P).argmax(1)
        table = lambda v: F.values(v[:, None], G.expand(self.B, -1, -1)).view(-1, 65, 65)
        r = torch.arange(self.B, device="cuda")
        make = lambda i: CO.Composed(table(many[1][r, i]), table(many[2][r, i]), many[0][r, i], shop.tables, shop.slots)
        self.chosen = tuple(t[r, best] for t in many)
        self.both = {"one": make(best), "bundle": FO.Bundle(make(torch.full_like(best, i)) for i in range(16))}
        return self.both[self.how]


@torch.no_grad()
def play(S, kind, seed, lib, steps, part=32, length=12, pool=2, labels=16, matched=None):
    """-> losses {(arm, artifact, fit, donor's rows): [S]}, notes. History, then the new problem"""
    L, note, t0 = {}, {}, time.time()
    ps, which, op = KP.world(S, length, pool, kind, seed, give=True)
    W, H = recipients(S, op, pool, kind, seed + 5)
    M, owner = KP.stream(ps, which, "kept", lib, m=labels, lots=(4, 4, 8), give=True)[3:]
    know = [(M.V, M.n)]
    # the same ideas inferred anew from the raw rows kept with them
    V, most = torch.zeros_like(M.V), int(M.on.sum(2).max())
    for i in range(length):
        on = M.on[:, i, :most]
        if bool(on.any()):
            D = SimpleNamespace(x=M.x[:, i, :most], curves=M.c[:, i, :most], y=M.y[:, i, :most], k=M.k[:, i, :most].clamp(min=2))
            first = F.packed(lib, torch.randint(N, (S, 8192), device="cuda", generator=torch.Generator("cuda").manual_seed(i)))
            w = torch.cat([(KP.score(F.values(v, D.x), D.curves, D.k, D.y) * on[:, None]).sum(2) for v in first.split(1024, 1)], 1)
            g = torch.Generator("cuda").manual_seed(100 + i)
            V[:, i] = KP.improve(first.gather(1, torch.multinomial(torch.softmax(.5 * TRUST * w, 1), K, replacement=True, generator=g)[..., None].expand(-1, -1, 40)), D.x, D.curves, D.k, D.y, on, steps, g)
    print("    history", kind, round(time.time() - t0), "s; ideas a stream", round(float((M.n > 0).sum(1).float().mean()), 2), flush=True)
    idea = H.idea[::2]
    note["purity"] = ((owner == idea[:, None]) * M.n).max(1).values / (which == idea[:, None]).sum(1)      # share of the problems with the needed operation that stand in its largest idea
    for i in torch.arange(2 * S, device="cuda").split(part):
        fields, st = {k: v[i] for k, v in W.items()}, i // 2
        shop = lambda heard=None: CO.Shop(**fields, heard=heard)
        far, y, true = (st + 1) % S, H.y[i], CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots")))
        view = shop().view()
        mine, theirs, anew = (M.V[st], M.n[st]), (M.V[far], M.n[far]), (V[st], M.n[st])

        def own(s):
            b = torch.arange(s.B, device="cuda")[:, None]
            return s.open[b, s.rows], s._true[b, s.rows]

        def judged(name, how, art, s):
            if matched is not None:                                                          # R000077/F126: the same evidence for every fit, never the donor's rows; labels of the recipient are counted with the eight first ones
                X, z = own(s)
                for fit, q in (("16 labels", s.fitted(X[:, :8], z[:, :8], donor_rows=512)), ("32 labels", s.fitted(torch.cat([X[:, :16], H.common[0][i][:, :8]], 1), torch.cat([z[:, :16], H.common[1][i][:, :8]], 1), donor_rows=512))):
                    for donor in (False, True):                                              # both locks, each the same for every arm
                        L.setdefault((name, how, fit + ", donor" * donor, False), []).append(-E.deploy(art, q, None, None, None, donor=donor).gather(2, y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1))
                return
            for fit, q in (("own 16", s.fitted(*own(s), donor_rows=512)), ("common 32", s.fitted(H.common[0][i], H.common[1][i], donor_rows=512))):
                for donor in (False, True):
                    lp = E.deploy(art, q, None, None, None, donor=donor)
                    L.setdefault((name, how, fit, donor), []).append(-lp.gather(2, y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1))

        def result(name, p, s):
            for how, a in p.both.items():
                judged(name, how, a, s)
            L.setdefault((name, "belief", "", False), []).append(-p.said.gather(2, y[..., None])[..., 0].mean(1))
            put = lambda k, v: note.setdefault(f"{name}: {k}", []).append(v.float())
            put("belief that an old idea is inside", p.old), put("right quantity", p.chosen[0][:, 0] == true.place[:, 0]), put("right place", (p.chosen[0] == true.place).all(1)), put("an old idea is in the graph", p.chosen[3] >= 0)
            put("the right old idea is in the graph", (p.chosen[3] >= 0) & (owner[st].gather(1, p.chosen[3].clamp(min=0)[:, None])[:, 0] == H.idea[i]))

        def run(name, memory, given=None, heard=None, fits=True):
            s = shop(heard)
            s._view = view
            early = []

            def fork(bought, p):
                if bought == 8 and matched is not None:                                      # a copy looks and writes its graph down with chance of its own; the path stays
                    q = copy.copy(p)
                    q.g, q.now = torch.Generator("cuda").manual_seed(seed * 31 + int(i[0])), None
                    q.artifact(s)
                    early.append(q)
            art, trace, p = E.research_episode(None, s, FO.Budget((8, 8)), torch.Generator("cuda").manual_seed(seed + int(i[0])), fork, policy=Material(lib, memory, steps, given))
            if matched is not None:
                if fits and name in ("memory", "scratch", "foreign", "memory, crossed"):
                    result(name + " (graph after 16 purchases)", p, s)
                p = early[0]                                                                 # judged is the graph after eight purchases (sixteen labels)
                if fits and name:
                    for how in ("one", "bundle"):
                        a = [p.both[how]] if how == "one" else p.both[how][:4]
                        matched.setdefault(name, []).append((how, i.cpu(), torch.stack([g.place for g in a], 1).cpu(), torch.stack([g.inner for g in a], 1).half().cpu(), torch.stack([g.outer for g in a], 1).half().cpu())) if how == "one" else None
            if fits:
                result(name, p, s)
            return s, p
        s, p = run("scratch", None)
        rows = s.rows
        _, a = run("memory", mine, rows)
        q = copy.copy(a)                                                                     # the same two populations, other odds before the labels
        q.prior = length / (length + 1)
        q.weigh(), q.artifact(s), result("memory, frequency odds", q, s)
        q = copy.copy(a)                                                                     # the labels move the particles, but have no say in how much each half counts
        q.halves = [(parts, torch.zeros_like(ev)) for parts, ev in a.halves]
        q.weigh(), q.artifact(s), result("memory, halves fixed", q, s)
        if int(i[0]) == 0:
            _, b = run("", mine, rows, fits=False)
            assert torch.equal(a.said, b.said) and torch.equal(a.both["one"].inner, b.both["one"].inner), "not restored"
        run("foreign", theirs, rows), run("rebuilt", anew, rows), run("memory, crossed", mine, rows, heard=W["labels"][i ^ 1])
        run("memory, own rows", mine)
        q = Material(lib, mine, steps)                                                       # before any label
        q.begin(s, torch.Generator("cuda").manual_seed(seed))
        q.artifact(s)
        for how, art in q.both.items():
            judged("no reply", how, art, s)
        judged("true", "one", true, s), judged("keep", "one", CO.Composed(true.inner, true.outer, true.place * 0 - 1, true.tables, true.slots), s)
        L.setdefault(("triples", "belief", "", False), []).append(triples(p, s, y))
        print("    new problems", int(i[-1]) + 1, "of", 2 * S, round(time.time() - t0), "s", flush=True)
    return {k: torch.cat(v) for k, v in L.items()}, {k: torch.cat(v) if isinstance(v, list) else v for k, v in note.items()}


@torch.no_grad()
def triples(p, s, y, n=N):
    """From scratch the conventional way: a flat wave function of the three columns (list), quantity and extra column unsaid; forecast of the belief"""
    g, B, r = torch.Generator("cuda").manual_seed(9), s.B, torch.arange(s.B, device="cuda")[:, None]
    W, ph, o = torch.randn(n, 10, 3, device="cuda", generator=g) * .9, torch.rand(n, 10, device="cuda", generator=g) * 6.3, torch.randn(n, 10, device="cuda", generator=g)
    z = (torch.sin(torch.einsum("md,nwd->nmw", torch.randn(1024, 3, device="cuda", generator=g), W[:, :, :]) + ph[:, None]) @ o[..., None])[..., 0] if n <= 4096 else torch.cat([(torch.sin(torch.einsum("md,nwd->nmw", torch.randn(512, 3, device="cuda", generator=g), W[c]) + ph[c][:, None]) @ o[c][..., None])[..., 0] for c in torch.arange(n, device="cuda").split(4096)])
    m, d = z.mean(1), z.std(1)
    spot = p.places[r, torch.randint(4, (B, n), device="cuda", generator=g) * 6]              # quantity x extra column; the function has no order of its own

    def value(X, c):
        x = torch.stack([X.transpose(1, 2)[r, spot[:, c, a]] for a in (1, 2, 3)], 3)
        return ((torch.einsum("bknw,kw->bkn", torch.sin(torch.einsum("bknd,kwd->bknw", x, W[c]) + ph[c][None, :, None]), o[c]) - m[c][None, :, None]) / d[c][None, :, None]).clamp(-4, 4)
    X, cu, w = s.open[r, s.rows], p.D["open"].transpose(1, 2)[r, s.rows].transpose(1, 2), []
    lab = s._heard[r, s.rows]
    for c in torch.arange(n, device="cuda").split(1024):
        w.append(says(value(X, c), cu, spot[:, c, 0], s.k).gather(3, lab[:, None, :, None].expand(-1, len(c), -1, 1))[..., 0].sum(2))
    w, tot = torch.log_softmax(TRUST * torch.cat(w, 1), 1), None
    h = torch.multinomial(w.exp(), 512, replacement=True, generator=g)
    out = []
    for i in range(0, 512, 64):
        k = h[:, i:i + 64]
        x = torch.stack([s.asked.transpose(1, 2)[r, spot.gather(1, k[..., None].expand(-1, -1, 4))[..., a]] for a in (1, 2, 3)], 3)
        u = ((torch.einsum("bknw,bkw->bkn", torch.sin(torch.einsum("bknd,bkwd->bknw", x, W[k]) + ph[k][:, :, None]), o[k]) - m[k][..., None]) / d[k][..., None]).clamp(-4, 4)
        out.append(says(u, p.D["asked"], spot.gather(1, k[..., None].expand(-1, -1, 4))[..., 0], s.k).gather(3, y[:, None, :, None].expand(-1, 64, -1, 1))[..., 0])
    return -(torch.logsumexp(torch.cat(out, 1), 1) - math.log(512)).mean(1)


CONTROLS = ("scratch", "memory, frequency odds", "memory, halves fixed", "foreign", "rebuilt", "memory, crossed", "no reply", "keep")


def table(L, note, how):
    """Losses, differences and facts for either twin"""
    out = {}
    for t, twin in enumerate(("shared", "unseen")):
        get = lambda a, x, fit: L[a, x, fit, how.get((a, x), False)][t::2]
        loss = {f"{a}, {x}, {fit}".strip(", "): round(float(get(a, x, fit).mean()), 4) for a, x, fit, d in L if not d}
        over, only = {}, lambda a, x: "one" if a in ("keep", "true") else x
        for x, fit in [(x, fit) for x in ("one", "bundle") for fit in ("own 16", "common 32")]:
            for a, b in [("memory", c) for c in CONTROLS] + [("memory, frequency odds", "scratch"), ("foreign", "scratch"), ("true", "memory"), ("memory, own rows", "scratch"), ("memory, own rows", "memory")]:
                over[f"{x}, {fit}: {a} over {b}"] = pair(get(b, only(b, x), fit), get(a, only(a, x), fit))
        for a, b in [("memory", c) for c in CONTROLS[:6]] + [("memory", "triples"), ("scratch", "triples"), ("memory, frequency odds", "scratch"), ("foreign", "scratch"), ("memory, own rows", "scratch")]:
            over[f"belief: {a} over {b}"] = pair(get(b, "belief", ""), get(a, "belief", ""))
        out[twin] = dict(loss=loss, over=over, notes={k: round(float(v[t::2].mean()), 3) for k, v in note.items() if k != "purity"})
    return out


def main_matched(name, kw):
    """The replay with locked evidence on fresh streams, and the packet for the independent reader"""
    t0, res, seed, steps = time.time(), {}, int(kw["seed"]), int(kw.get("steps", 200))
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, S = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("streams", 160))
    for kind in kw.get("kinds", "waves,named").split(","):
        graphs, at_ = {}, time.time()
        L, note = play(S, kind, seed + 100 * (1 + (kind == "named")), lib, steps, matched=graphs)
        res[kind] = dict(seconds=round(time.time() - at_), purity=round(float(note["purity"].mean()), 3))
        for t, twin in enumerate(("shared", "unseen")):
            get, over = lambda a, x, fit: L[a, x, fit, False][t::2], {}
            for x in ("one", "bundle"):
                for fit in ("16 labels", "32 labels", "16 labels, donor", "32 labels, donor"):
                    late = lambda q: q + " (graph after 16 purchases)"
                    for a, b in [(late("memory"), late(c)) for c in ("scratch", "foreign", "memory, crossed")] * fit.startswith("32") + [("memory", c) for c in CONTROLS] + [("foreign", "scratch"), ("memory, halves fixed", "scratch"), ("true", "memory")]:
                        over[f"{x}, {fit}: {a} over {b}"] = pair(get(b, "one" if b in ("keep", "true") else x, fit), get(a, "one" if a in ("keep", "true") else x, fit))
            over |= {f"belief: {a} over {b}": pair(get(b, "belief", ""), get(a, "belief", "")) for a, b in [("memory", c) for c in CONTROLS[:6]]}
            res[kind][twin] = dict(loss={", ".join(q for q in k[:3] if q): round(float(v[t::2].mean()), 4) for k, v in L.items()}, over=over, notes={k: round(float(v[t::2].mean()), 3) for k, v in note.items() if k != "purity"})
            for k in ("loss", "over", "notes"):
                for q, v in res[kind][twin][k].items():
                    print("    ", kind, twin, k.ljust(5), q.ljust(64), v, flush=True)
        res[kind]["by_problem"] = {" / ".join(map(str, k[:3])): [round(float(z), 5) for z in v] for k, v in L.items()}
        torch.save(graphs, f"{RD.RUNS}/v3_carried_{name}_{kind}_graphs.pt")
    RD.save(f"v3_carried_{name}", dict(what="matched evidence (F126)", seed=seed, streams=S, steps=steps, results=res, seconds=round(time.time() - t0), complete=True,
                                       costs=dict(history_labels=192, first_labels=8, purchases_before_the_graph=8, further_labels_of_the_second_fit=16, donor_rows_in_the_belief=1024, donor_rows_in_the_fit=0)))
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__" and sys.argv[1] == "matched":
    contract.check()
    main_matched(sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
elif __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, steps, seed, res = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("steps", 200)), int(kw["seed"]), {}

    def show(kind, R):
        for twin, d in R.items():
            for k in ("loss", "over", "notes"):
                for q, v in d[k].items():
                    print("    ", kind, twin, k.ljust(5), q.ljust(64), v, flush=True)
    T, note = play(int(kw.get("tune", 48)), "waves", seed + 1, lib, steps)
    how = {(a, x): min((False, True), key=lambda d: sum(float(T[a, x, fit, d].mean()) for fit in ("own 16", "common 32"))) for a, x in dict.fromkeys(k[:2] for k in T) if x != "belief"}      # the donor's rows in the fit or not
    show("practice", R := table(T, note, how))
    res["practice"] = R
    for kind in [k for k in kw.get("kinds", "waves,named").split(",") if k]:
        L, note = play(int(kw.get("streams", 128)), kind, seed + 100 * (1 + (kind == "named")), lib, steps)
        res[kind] = table(L, note, how) | dict(purity=round(float(note["purity"].mean()), 3), by_problem={" / ".join(map(str, k)): [round(float(z), 5) for z in v] for k, v in L.items() if k[1] == "belief" or k[3] == how[k[:2]]})
        show(kind, {k: res[kind][k] for k in ("shared", "unseen")})
    RD.save(f"v3_carried_{name}", dict(seed=seed, streams=int(kw.get("streams", 128)), tune=int(kw.get("tune", 48)), steps=steps, how={" / ".join(k): v for k, v in how.items()}, results=res, seconds=round(time.time() - t0), complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
