"""Round 48: what do parts found in earlier problems save, in labels to a fixed quality, when a NEW problem is put together from them?   python parts.py NAME seed=.. [streams=128 kinds=waves,named gb=7]       No learned part.
History as in carried.py: 12 problems, two operations nobody has, 16 paid labels each, grouped by the reader itself. Then twins with one prefix (donor, rows, questions, place): beyond the border one quantity is u = g(f(a, b), c).
"joined": f AND g are the two operations of the history, in a composition never met; "unseen": neither was ever met. Not said: quantity, columns, order, which ideas, whether any idea fits.
Labels are bought 4, 4, 8, 16, 32 (after 8 free first rows) through episode.research_episode; after every purchase a copy of the policy writes ONE graph (and, apart, a bundle of 16), which is refitted by episode.deploy from exactly the labels paid so far
(with 512 of the donor's rows and without: both told, the same for every arm). So every arm gives a curve over labels, and the price of a fixed quality can be read off.
Belief: four populations (f old or new) x (g old or new), a quarter each, weighed by the proof of the labels.  Arms, each buying its own rows: scratch (new, new); memory; one part (round 46: g always new); foreign (ideas of another stream);
on memory's rows: memory hears the twin's replies (crossed); on scratch's rows: memory (reading alone). true: the true graph; keep: the donor's. Streams are the units, 16 blocks."""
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
LOTS, STOPS, ALL = (4, 4, 8, 16, 32), (4, 8, 16, 32, 64), ((True, True), (True, False), (False, True), (False, False))
from types import SimpleNamespace


class Parts(CA.Material):
    def __init__(self, lib, memory=None, steps=200, given=None, how="one", kinds=ALL):
        super().__init__(lib, memory, steps, given, how)
        self.kinds = kinds if memory is not None else ((False, False),)

    def stored(self, n, like=None):
        """``like`` [B, n]: the same idea again, another of its functions"""
        V, m = self.memory
        idea = torch.multinomial(m.float(), n, replacement=True, generator=self.g) if like is None else like
        i = idea * V.shape[2] + torch.randint(V.shape[2], (self.B, n), device="cuda", generator=self.g)
        return V.flatten(1, 2).gather(1, i[..., None].expand(-1, -1, 40)), idea

    def half(self, kind):
        B, g, r, new = self.B, self.g, torch.arange(self.B, device="cuda")[:, None], [q for q in (0, 1) if not kind[q]]
        draw = lambda q, n: self.stored(n) if kind[q] else (self.lists(n), torch.full((B, n), -1, device="cuda"))
        p, fs, ids = self.places[r, torch.randint(24, (B, POOL), device="cuda", generator=g)], *map(list, zip(draw(0, POOL), draw(1, POOL)))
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
                if new:                                                                      # functions nobody has: moved by slices
                    v, now, _ = F.slices(torch.stack([fs[q] for q in new], 2) if len(new) == 2 else fs[new[0]], lambda v: step * TRUST * self.proof(p, *(fs[q] if q not in new else (v[:, :, new.index(q)] if len(new) == 2 else v) for q in (0, 1))), 10, g)
                    for q in new:
                        fs[q] = v[:, :, new.index(q)] if len(new) == 2 else v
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

    def believe(self):
        if self.now is None:
            r = torch.arange(self.B, device="cuda")[:, None]
            self.X, self.cu = self.shop.open[r, self.j], self.D["open"].transpose(1, 2)[r, self.j].transpose(1, 2)
            self.halves = [self.half(kind) for kind in self.kinds]
            w = torch.log_softmax(torch.stack([ev for _, ev in self.halves], 1), 1)
            self.share, n = w.exp(), self.halves[0][0][0].shape[1]
            self.now = tuple(torch.cat([q[i] for q, _ in self.halves], 1) for i in range(4)), (w[..., None] - math.log(n)).expand(-1, -1, n).flatten(1)
        return self.now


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
def play(S, kind, seed, lib, steps, part=32, length=12, labels=16, lots=LOTS):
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

        def run(name, memory, given=None, heard=None, kinds=ALL):
            s = shop(heard)
            s._view = view

            def fork(bought, p):                                                             # a copy writes its graph down with chance of its own; the path stays
                if bought == 0:
                    return
                q = copy.copy(p)
                q.g, q.now = torch.Generator("cuda").manual_seed(seed * 31 + int(i[0]) + bought), None
                q.artifact(s)
                if bought == stops[-1]:
                    bank[name] = q
                for what, a in q.both.items():
                    judged(name, what, bought, a, s)
                L.setdefault((name, "belief", bought, True), []).append(loss(q.said))
                put = lambda k, v: note.setdefault(f"{name}, {bought}: {k}", []).append(v.float())
                have = [(q.chosen[3][:, e] >= 0) & (owner[st].gather(1, q.chosen[3][:, e:e + 1].clamp(min=0))[:, 0] == H.ideas[i, e]) for e in (0, 1)]
                put("right place", (q.chosen[0] == true.place).all(1)), put("right idea inside", have[0]), put("right idea outside", have[1]), put("all three right", (q.chosen[0] == true.place).all(1) & have[0] & have[1])
                put("belief: both old", q.share[:, 0] if len(q.kinds) == 4 else torch.zeros(len(i))), put("belief: both new", q.share[:, -1])
            _, _, p = E.research_episode(None, s, FO.Budget(tuple(lots)), torch.Generator("cuda").manual_seed(seed + int(i[0])), fork, policy=Parts(lib, memory, steps, given, kinds=kinds))
            fork(stops[-1], p)
            return s
        s, own = run("scratch", None), run("memory", mine)
        run("one part", mine, kinds=((True, False), (False, False))), run("foreign", theirs), run("memory, scratch's rows", mine, s.rows), run("memory, crossed", mine, own.rows, heard=W["labels"][i ^ 1])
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
                for a, b in (("memory", "scratch"), ("memory", "one part"), ("memory", "foreign"), ("memory", "memory, crossed"), ("memory, scratch's rows", "scratch"), ("one part", "scratch"), ("foreign", "scratch")):
                    over.setdefault(f"{word}: {a} over {b}", {})[n] = pair(get(b, x, n, d), get(a, x, n, d))
                if x != "belief":
                    over.setdefault(f"{word}: memory over keep", {})[n] = pair(get("keep", "one", n, d), get("memory", x, n, d))
                for m in stops:                                                              # the price of a quality: memory after n labels against scratch after m
                    if n < m:
                        over.setdefault(f"{word}: memory after {n} over scratch after", {})[m] = pair(get("scratch", x, m, d), get("memory", x, n, d))
        out[twin] = dict(loss=loss, over=over, notes={k: round(float(v[t::2].mean()), 3) for k, v in note.items()})
    return out


if __name__ == "__main__":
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
