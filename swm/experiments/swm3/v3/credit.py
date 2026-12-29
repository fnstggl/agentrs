"""F133 (R000084): is it the NEW REPLIES that sharpen a part, or the work done while reading them?   python credit.py NAME seed=.. [lives=32 problems=8 kind=waves quiet=1]  /  credit.py join NAME PART ..
life.py with everything but the replies held fixed. Every reading has the same number of stages and moves for every life and every arm (a life that is through goes on moving, a masked reply is computed and multiplied by nothing), in the memory and in
the examination; chance is keyed by the life (keyed.py), so neighbours in the batch change nothing: checked once a part, by reading one problem again with other neighbours, to the last digit.
One trajectory (true replies) decides rows, gate, structure; the others replay it: masked (the old evidence alone, equal work), twin (the twin's replies on the same rows). First counts everywhere. direct: as life.py, equal work.
Examined at age 0 and at the end: one graph frozen after 16 labels, fitted then and unchanged at 32, donor's rows off; belief and bundle beside it; never-met compositions and the distance of the parts for harm."""
import copy
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import carried as CA
import evidence
import kept as KP
import keyed as KE
import life as LF
import ordinary as O
import parts as PA
import refined as F

TRUST, STAGES = PA.TRUST, 16


def ahead(step, s, stages, K, l):
    """How far each life may go: as far as half of its versions stay effective, at least evenly enough to be through at the last stage"""
    ess = lambda t: 1 / (torch.softmax((t - step)[:, None] * l, 1) ** 2).sum(1)
    lo, hi = step.clone(), torch.ones_like(step)
    for _ in range(20):
        mid = (lo + hi) / 2
        ok = ess(mid) >= .5 * K
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    to = torch.where(ess(torch.ones_like(step)) >= .5 * K, 1., lo)
    return torch.ones_like(to) if s == stages - 1 else torch.maximum(to, step + (1 - step) / (2 * (stages - s)))


class Library(LF.Library):
    def copy(self):
        o = super().copy()
        o.__class__ = Library
        return o

    def read(self, new=(), steps=30, stages=STAGES, weight=1.):
        """``weight`` 0: the new replies are computed and count for nothing, now and later"""
        v, S, K, g = self.V.transpose(1, 2).contiguous(), self.S, self.K, self.g
        for U in new:
            U.on = U.on * weight
        s, step, eps = torch.arange(S, device="cuda")[:, None], torch.zeros(S, device="cuda"), self.eps
        fixed, fresh = lambda v: self.simple(v) + sum(self.use(v, U) for U in self.uses), lambda v: sum((self.use(v, U) for U in new), torch.zeros(S, K, device="cuda"))
        for q in range(stages):
            l = TRUST * fresh(v)
            to = ahead(step, q, stages, K, l)
            v, step = v[s, torch.multinomial(torch.softmax((to - step)[:, None] * l, 1), K, replacement=True, generator=g)], to
            like = lambda v: TRUST * (fixed(v) + step[:, None] * fresh(v))
            for _ in range(steps if q == stages - 1 else 1):
                v, _, eps = PA.flows(v, like, 4, g, eps)
                v, _, _ = F.slices(v, like, 2, g)
        self.V, self.eps, self.uses = v.transpose(1, 2).contiguous(), eps, self.uses + list(new)
        self.moves = getattr(self, "moves", 0) + (stages + steps - 1) * 6 * K
        return self


class Reader(PA.Parts):
    def grown(self, kind):
        """parts.Parts.grown with a fixed number of stages"""
        B, g, K, r, new = self.B, self.g, self.wide, torch.arange(self.B, device="cuda")[:, None], [q for q in (0, 1) if not kind[q]]
        draw = lambda q, n: self.stored(n) if kind[q] else (self.lists(n), torch.full((B, n), -1, device="cuda"))
        p, fs, ids = self.somewhere(self.pool), *map(list, zip(draw(0, self.pool), draw(1, self.pool)))
        ev, step, keep = torch.zeros(B, device="cuda"), torch.zeros(B, device="cuda"), []
        each = torch.cat([self.proofs(*(t[:, i:i + 1024] for t in (p, *fs))).sum(2) for i in range(0, p.shape[1], 1024)], 1)
        for q in range(STAGES):
            to = ahead(step, q, STAGES, K, self.trust * each)
            w = (to - step)[:, None] * self.trust * each
            ev, step = ev + torch.logsumexp(w, 1) - math.log(w.shape[1]), to
            i = torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)
            p, fs, ids = p[r, i], [f[r, i] for f in fs], [d[r, i] for d in ids]
            score = lambda p, *f: self.trust * step[:, None] * self.proofs(p, *f).sum(2)
            now, last = score(p, *fs), q == STAGES - 1
            for t in range(self.steps // 10 if last else 1):
                if new:
                    v, like = torch.stack([fs[e] for e in new], 2) if len(new) == 2 else fs[new[0]], lambda v: score(p, *(fs[e] if e not in new else (v[:, :, new.index(e)] if len(new) == 2 else v) for e in (0, 1)))
                    v, now, self.eps[kind] = PA.flows(v, like, 4, g, self.eps.get(kind, torch.full((B,), .1, device="cuda")))
                    v, now, _ = F.slices(v, like, 2, g)
                    for e in new:
                        fs[e] = v[:, :, new.index(e)] if len(new) == 2 else v
                for _ in range(3 if new else 12):
                    p, fs, ids, now = self.jump(kind, p, fs, ids, now, score)
                if last and t >= self.steps // 30:
                    keep.append((p, *fs, torch.stack(ids, 2)))
            each = self.proofs(p, *fs).sum(2)
        self.stages, keep = STAGES, keep[-4:]
        return tuple(torch.cat([q[i] for q in keep], 1) for i in range(4)), ev


@torch.no_grad()
def main(name, kw):
    contract.check()
    t0, say = time.time(), lambda *a: print(*a, flush=True)
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    lib, S, T, seed, steps, kind, quiet = O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("lives", 32)), int(kw.get("problems", 8)), int(kw["seed"]), int(kw.get("steps", 30)), kw.get("kind", "waves"), kw.get("quiet") == "1"
    lots, stops, st, L, note, N = (8, 8, 16), (8, 16, 32), torch.arange(S, device="cuda"), {}, {}, S + S // 2                  # half a batch more lives: other neighbours for the check
    ps, which, op = KP.world(N, 12, 2, kind, seed, give=True)
    M, owner = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    say("history", round(time.time() - t0), "s")
    lives = lambda ids: LF.SimpleNamespace(**{k: getattr(M, k)[ids] for k in ("n", "V", "on", "x", "c", "k", "y")})

    def problem(seed, ids=st, odd=0):
        W, H = PA.recipients(N, op, kind, seed)
        i = 2 * ids + odd
        return {k: v[i] for k, v in W.items()}, LF.SimpleNamespace(y=H.y[i], place=H.true.place[i], ideas=H.ideas[i], twin=W["labels"][i ^ 1], true=CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots"))))
    chance = torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(seed + i))[:32] for i in range(N)]).cuda()

    def seen(memory, fields, key, ids=st, look=None):
        """One reading with chance keyed by the life"""
        s = CO.Shop(**fields)
        with KE.Keyed(ids, N, seed * 7 + key):
            _, _, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed), look and (lambda n, p: look(n, p, s)), policy=Reader(lib, memory, steps, chance[ids]))
            look and look(32, p, s)
        return s, p

    def examine(word, age, memory, never=False):
        (fields, H), b, kept, tag = problem(seed + 5, odd=int(never)), st[:, None], {}, "never met: " * never + word
        loss = lambda lp: -lp.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        def look(n, p, s):
            if n == 0:
                return
            p.believe()
            q = copy.copy(p)
            q.artifact(s)
            kept[n] = q.both["one"]
            fit = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
            L[tag, age, "one", n] = loss(E.deploy(q.both["one"], fit, None, None, None, donor=False))
            L[tag, age, "one from 16", n] = loss(E.deploy(kept[min(n, 16)], fit, None, None, None, donor=False))
            L[tag, age, "bundle", n] = loss(E.deploy(q.both["bundle"], fit, None, None, None, donor=True))
            L[tag, age, "belief", n] = loss(q.said)
        _, p = seen(memory, fields, 1 + never, look=look)
        say("   ", tag.ljust(26), "age", age, "" if quiet else {w: [round(float(L[tag, age, w, n].mean()), 3) for n in stops] for w in ("one", "one from 16", "bundle", "belief")}, round(time.time() - t0), "s")
        return p.both["one"]

    first = Library(lives(st), owner[st], seed=seed)
    books, far, spent = {w: first.copy() for w in ("true", "masked", "twin", "direct")}, {}, {}
    distance = lambda w, t: far.__setitem__((w, t), books[w].error(op) if w != "stored" else first.error(op))
    distance("stored", 0)
    examine("stored", 0, first.memory(st)), examine("stored", 0, first.memory(st), True)
    # other neighbours, the same graphs
    ids = torch.cat([st[:S // 2], st[S // 2:] + S // 2 + S % 2])
    fields, _ = problem(seed + 5)
    other, _ = problem(seed + 5, ids)
    mates = Library(lives(ids), owner[ids], seed=seed)
    (_, p), (_, q) = seen(first.memory(st), fields, 1), seen(mates.memory(st), other, 1, ids)
    same = {k: bool(torch.equal(getattr(p.both["one"], k)[:S // 2], getattr(q.both["one"], k)[:S // 2])) for k in ("inner", "outer", "place")}
    gap = float((p.said[:S // 2] - q.said[:S // 2]).abs().max())
    say("other neighbours: the same graph", same, "largest shift of a forecast", gap, round(time.time() - t0), "s")
    note["neighbours"] = dict(same=same, gap=gap)
    for t in range(1, T + 1):
        fields, H = problem(seed + 1000 * t + 5)
        s, p = seen(books["true"].memory(st), fields, 100 + t)
        frozen = books["true"].copy()

        def reading(w, U, weight=1.):
            t1 = time.time()
            with KE.Keyed(st, N, seed * 7 + 10000 + t):                                      # the same draws for every arm
                books[w].read((U,), weight=weight)
            spent[w] = spent.get(w, 0) + time.time() - t1
        with KE.Keyed(st, N, seed * 7 + 10000 + t):
            _, m, place, ideas = books["true"].learn(p, s, s._heard)
        U = books["true"].last
        if t == 1:                                                                           # restored
            again = frozen
            with KE.Keyed(st, N, seed * 7 + 10000 + t):
                again.read((copy.copy(U),))
            assert torch.equal(again.V, books["true"].V), "not restored"
        V, W = copy.copy(U), copy.copy(U)
        W.y = H.twin[st[:, None], s.rows]
        reading("masked", V, 0.), reading("twin", W)
        with KE.Keyed(st, N, seed * 7 + 20000 + t):
            LF.direct(books["direct"], lambda o, x: op(o, x), S, t, 32, seed + 1000 * t + 9)
        own = books["true"].owner
        note[t] = dict(taken=(m > .5).tolist(), right=((place == H.place).all(1) & (own.gather(1, ideas) == H.ideas).all(1)).tolist())
        for w in books:
            distance(w, t)
        say("  problem", t, "" if quiet else (round(float((m > .5).float().mean()), 3), {w: round(float(far[w, t].nanmean()), 3) for w in books}), round(time.time() - t0), "s")
    for w in ("true", "masked", "twin", "direct"):
        examine(w, T, books[w].memory(st, first.n))
    examine("true", T, books["true"].memory(st, first.n), True), examine("masked", T, books["masked"].memory(st, first.n), True)
    torch.save(dict(L={k: v.cpu() for k, v in L.items()}, far={k: v.cpu() for k, v in far.items()}, note=note, spent=spent, moves={w: getattr(q, "moves", 0) for w, q in books.items()}, seconds=round(time.time() - t0)), f"{RD.RUNS}/v3_credit_{name}_part.pt")
    say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
    if not quiet:
        table(name, [name])


def table(name, parts):
    P = [torch.load(f"{RD.RUNS}/v3_credit_{q}_part.pt", weights_only=False) for q in parts]
    L, far = ({k: torch.cat([q[n][k] for q in P]) for k in P[0][n]} for n in ("L", "far"))
    T, stops, over, n = max(k[1] for k in L), (8, 16, 32), {}, len(next(iter(L.values())))
    for k in dict.fromkeys((k[0], k[1]) for k in L):
        print("   ", k[0].ljust(24), "age", k[1], {w: [round(float(L[(*k, w, m)].mean()), 3) for m in stops] for w in ("one", "one from 16", "bundle", "belief")})
    print("    distance of the parts", {w: [round(float(far[w, t].nanmean()), 3) for t in sorted(k[1] for k in far if k[0] == w)] for w in dict.fromkeys(k[0] for k in far)})
    for w in ("one from 16", "one", "bundle", "belief"):
        for a, b in ((("true", T), ("masked", T)), (("true", T), ("twin", T)), (("true", T), ("stored", 0)), (("masked", T), ("stored", 0)), (("true", T), ("direct", T)), (("never met: true", T), ("never met: masked", T)), (("never met: true", T), ("never met: stored", 0))):
            over[f"{w}: {a[0]} at {a[1]} over {b[0]} at {b[1]}"] = {m: dict(lives=evidence.pair(L[*b, w, m], L[*a, w, m], 16), batches=[round(float((L[*b, w, m] - L[*a, w, m])[i].mean()), 4) for i in torch.arange(n).chunk(len(P))]) for m in stops}
    z = lambda w, t: torch.where(far["stored", 0].isnan(), 0., torch.nan_to_num(far[w, t])).mean(1)
    for w in ("true", "masked", "twin", "direct"):
        over[f"distance of the parts: {w} under stored"] = evidence.pair(z("stored", 0), z(w, T), 16)
    for k, v in over.items():
        print("     ", k.ljust(56), v, flush=True)
    RD.save(f"v3_credit_{name}", dict(what="new replies or work (F133)", parts=parts, loss={" / ".join(map(str, k)): round(float(v.mean()), 4) for k, v in L.items()}, over=over, by_life={" / ".join(map(str, k)): [round(float(q), 5) for q in v] for k, v in L.items()},
                                      notes=[q["note"] for q in P], seconds_reading=[q["spent"] for q in P], moves=[q["moves"] for q in P], seconds=[q["seconds"] for q in P], complete=True))


if __name__ == "__main__":
    if sys.argv[1] == "join":
        table(sys.argv[2], sys.argv[3:])
    else:
        main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
