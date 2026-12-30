"""Round 50: experience as THINGS and as WHAT THINGS HERE ARE LIKE, inside one new composition.   python abstract.py NAME seed=.. [salt=5 kinds=0:16 lives=16 past=1024 gb=8]      No network.
A world has one kind of operation (kinds.py, drawn). A life in it has met 12 problems with two operations that return (16 paid labels each: words, kept.stream) and shares with the other lives of its world a past of 1,024 problems (24 paid labels each)
whose operations never return: from these the mean and full covariance of operations are learned (span.py). New problems: u = g(f(a, b), c) beyond a border, places unsaid (24), g never met; twins: f a word of the life or never met.
"maker": the own past held as a way of making operations (maker.py, round 51) in place of a covariance; "mixed maker": the same from the mixed past.
One graph is chosen among the same 64 particles by agreement with the belief before any fit, or (``after the fit``, R000085/F134) by the agreement of what the graph says after its fresh readout was fitted on the labels really bought.
2 x 2: with words or without, crossed with what is thought of an operation nobody has met: learned from the own past, from a past of 128 mixed kinds, or a smooth random field. The same rows (by chance) for every arm.
Absent: the same with g (and the never-met f) from another world's kind: does the learned covariance harm?
Labels are counted with the 8 of the prefix (R000087/F136): 16, 24, 32 in all are 8, 16, 24 bought. One graph is written down at 16 in all, fitted then and unchanged at 24 and 32 without the donor's rows (nested.send's path: episode.deploy); beside it the bundle and the belief. Worlds are the units."""
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, kinds as KI, maker as MK, records as RD, span as SP
import carried as CA
import evidence
import family as FA
import kept as KP
import ordinary as O
import parts as PA
import refined as F

WORD, LOTS, PREFIX = 1e6, (8, 8, 8), 8
STOPS = (16, 24, 32)                                                                         # labels in all, prefix included; every number in this file is such a total
A_, F_, O_ = "words, maker", "one from 16, after the fit", "one from 16"
PAIRS = [(A_, F_, *q) for q in ((A_, O_), (A_, "one from 16, after a fit on the twin's replies"), (A_ + ", crossed", F_), (A_, "split"), (A_, "split, after the fit"), ("blind", O_), ("keep", O_), ("words, mixed maker", F_), ("no words, waves", "one"))] + [
    (A_, "split", A_, O_), (A_, "split", "keep", O_), (A_, "bundle, no donor", A_, F_), (A_, "bundle, no donor", "keep", O_), ("true", "one", A_, F_)]


def turns(v, like, steps, g, inner=10):
    """Elliptical slices for normal numbers v [B, K, D] or [B, K, F, D]; every other step moves a random half of them only -> v, log proof"""
    rand, tail = lambda: torch.rand(v.shape[:2], device="cuda", generator=g), (None,) * (v.ndim - 2)
    grow, now = lambda t: t[(...,) + tail], like(v)
    for t in range(steps):
        nu, bar, a = torch.randn(v.shape, device="cuda", generator=g), now + rand().log(), rand() * 2 * math.pi
        on = torch.rand(v.shape, device="cuda", generator=g) < (1. if t % 2 == 0 else .5)
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), v, now
        for _ in range(inner):
            c = torch.where(on, v * grow(torch.cos(a)) + nu * grow(torch.sin(a)), v)
            l = like(c)
            ok = todo & (l > bar)
            new, val, todo = torch.where(grow(ok), c, new), torch.where(ok, l, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        v, now = new, val
    return v, now


class Learned(PA.Parts):
    """An operation nobody has met: features(x) . (m + L z), z normal (``prior``: a span.Span). A kept word: its 40 wave numbers in front, marked in the last place"""

    def __init__(self, prior, memory=None, steps=100, given=None, kinds=((True, False), (False, False)), pool=16384, wide=256):
        super().__init__(None, memory, steps, given, kinds=kinds, pool=pool, wide=wide)
        self.P = prior

    def slid(self, v, like, steps):
        return turns(v, like, steps, self.g)

    def lists(self, n):
        return torch.randn(self.B, n, self.P.D, device="cuda", generator=self.g)

    def stored(self, n, like=None):
        v, i = super().stored(n, like)
        return torch.cat([v, torch.full((self.B, n, self.P.D - 40), 0., device="cuda"), ], 2).index_fill(2, torch.tensor([self.P.D - 1], device="cuda"), WORD), i

    def at(self, v, a, b):
        """v [B, K, D] at points of their own a, b [B, K, n]"""
        word, M = v[..., -1] == WORD, self.P
        z = torch.where(word[..., None], 0., v)
        w = z @ M.L.T + M.m
        u = torch.einsum("bknd,bkd->bkn", torch.cos(a[..., None] * M.W[0] + b[..., None] * M.W[1] + M.b), w) * math.sqrt(2 / M.D)
        if bool(word.any()):
            u = torch.where(word[..., None], CA.at(torch.where(word[..., None], v[..., :40], 1.), a, b), u)
        return u.clamp(-4, 4)

    def value(self, X, p, f, h):
        r, Xt = torch.arange(self.B, device="cuda")[:, None], X.transpose(1, 2)
        a, b, c = (Xt[r, p[..., i]] for i in (1, 2, 3))
        return self.at(h, self.at(f, a, b), c)

    def artifact(self, shop):
        many, r = self.some(64), torch.arange(self.B, device="cuda")
        self.sixty = many
        P, G = self.forecast(shop.asked, self.D["asked"], many), FO.grid()[0].view(-1, 2)
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        best = torch.einsum("bqc,bkqc->bk", self.said.exp(), P).argmax(1)
        table = lambda v: self.at(v[:, None], G[:, 0].expand(self.B, 1, -1), G[:, 1].expand(self.B, 1, -1)).view(-1, 65, 65)
        make = lambda i: CO.Composed(table(many[1][r, i]), table(many[2][r, i]), many[0][r, i], shop.tables, shop.slots)
        self.chosen = tuple(t[r, best] for t in many)
        self.both = {"one": make(best), "bundle": FO.Bundle(make(torch.full_like(best, i)) for i in range(16))}
        return self.both[self.how]


class Made(Learned):
    """An operation nobody has met is a code of a maker"""

    class Room:                                                                              # as wide as a kept word needs
        D = 48

    def __init__(self, maker, *a, **kw):
        super().__init__(self.Room, *a, **kw)
        self.M = maker

    def at(self, v, a, b):
        word = v[..., -1] == WORD
        u = self.M(torch.where(word[..., None], 0., v[..., :self.M.z + 1]), torch.stack([a, b], -1))
        if bool(word.any()):
            u = torch.where(word[..., None], CA.at(torch.where(word[..., None], v[..., :40], 1.), a, b), u)
        return u.clamp(-4, 4)


@torch.no_grad()
def after_fit(p, shop, fit, many=64):
    """The same candidates as ``artifact`` chose among; each gets its fresh readout on the labels bought (no donor's rows) and is judged by how far it then agrees with the belief. No question's label"""
    r, G, best, found = torch.arange(p.B, device="cuda"), FO.grid()[0].view(-1, 2), None, None
    table = lambda v: p.at(v[:, None], G[:, 0].expand(p.B, 1, -1), G[:, 1].expand(p.B, 1, -1)).view(-1, 65, 65)
    say = p.said.exp()
    for i in range(min(many, p.sixty[0].shape[1])):
        g = CO.Composed(table(p.sixty[1][:, i]), table(p.sixty[2][:, i]), p.sixty[0][:, i], shop.tables, shop.slots)
        a = (say * E.deploy(g, fit, None, None, None, donor=False).clamp(min=math.log(1e-4))).sum((1, 2))
        if best is None:
            best, found = a, g
        else:
            on = a > best
            best, pick = torch.where(on, a, best), lambda x, y: torch.where(on.view(-1, *(1,) * (x.ndim - 1)), x, y)
            found = CO.Composed(pick(g.inner, found.inner), pick(g.outer, found.outer), pick(g.place, found.place), shop.tables, shop.slots)
    return found


@torch.no_grad()
def world(lib, kind, foreign, priors, S, seed, steps, say, only=()):
    """-> losses {(who, arm, what, labels): [2 S]}, even f a word, odd never met"""
    L, t0, st = {}, time.time(), torch.arange(2 * S, device="cuda") // 2
    ps, which, op = KP.world(S, 12, 2, kind, seed, give=True)
    M, owner = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    say("     history", round(time.time() - t0), "s")
    for who, k in (("recurring", kind), ("absent", foreign)):
        W, H = CA.recipients(S, op, 2, "drawn", seed + (5 if who == "recurring" else 6), fresh=(kind.operations if who == "recurring" else k.operations, k.operations), tries=96, need=.12)      # in narrow kinds twins are rare: the same bar as the CPU worker's NESTED2
        chance, b = torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(seed + i))[:STOPS[-1] - PREFIX] for i in range(S)]).cuda()[st], torch.arange(2 * S, device="cuda")[:, None]
        view = CO.Shop(**W).view()
        loss = lambda lp: -lp.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        fields = lambda g: [getattr(g, q) for q in ("inner", "outer", "place")]
        true_, other = W["labels"], W["labels"][torch.arange(2 * S, device="cuda") ^ 1]
        host = CO.Shop(**W)
        host._view = view

        def judged(arm, prior, kinds, crossed=False, sealed=False, rank=False):
            """``crossed``: every reply that chooses (belief, panel, ranking) is the twin's. ``sealed``: the labels that only fit are shuffled: nothing chosen may change (R000086). The fit that is examined always gets the true labels"""
            said = other if crossed else true_
            s, kept, got = CO.Shop(**{**W, "labels": true_.roll(7, 1)} if sealed else W, heard=said), {}, {}
            s._view = view
            fit = lambda rows, y: host.fitted(host.open[b, rows], y[b, rows], donor_rows=512)

            def fork(bought, p):
                if bought == 0:
                    return
                n = bought + PREFIX                                                          # the labels anybody has seen by now
                assert s.rows.shape[1] == bought and len(set(s.rows[0].tolist())) == bought, "a label too many"
                p.believe()
                q, J = p.part(p.kinds, seed * 31 + n), s.rows
                q.artifact(s)
                kept["one", n], got[n] = q.both["one"], (*fields(q.both["one"]), q.said)
                if rank and n == 16:
                    kept["after the fit", 16] = after_fit(q, s, fit(J, s._heard))
                    got[n] += tuple(fields(kept["after the fit", 16]))
                    if not crossed:                                                          # the same panel and belief, only the ranking fit hears the twin
                        kept["after a fit on the twin's replies", 16] = after_fit(q, s, fit(J, other))
                if sealed:
                    return
                put = lambda what, g, rows, donor=False: L.__setitem__((who, arm, what, n), loss(E.deploy(g, fit(rows, true_), None, None, None, donor=donor)))
                put("one", kept["one", n], J)
                put("one from 16", kept["one", 16], J)
                put("bundle", q.both["bundle"], J, True)
                put("bundle, no donor", q.both["bundle"], J)
                L[who, arm, "belief", n] = loss(q.said)
                for how in ("after the fit", "after a fit on the twin's replies"):
                    if (how, 16) in kept:
                        put(f"one from 16, {how}", kept[how, 16], J)
                if n > 16:                                                                   # diagnosis at 24 and 32: 8 bought rows chose, only the others fit; they never touched the panel
                    put("split", kept["one", 16], J[:, 8:])
                    if rank:
                        put("split, after the fit", kept["after the fit", 16], J[:, 8:])
            memory = (M.V[st], M.n[st])
            policy = PA.Parts(lib, memory, steps, chance, kinds=kinds) if prior is None else (Made if isinstance(prior, MK.Maker) else Learned)(prior, memory, steps, chance, kinds)
            _, _, p = E.research_episode(None, s, FO.Budget(LOTS), torch.Generator("cuda").manual_seed(seed), fork, policy=policy)
            fork(STOPS[-1] - PREFIX, p)
            return got
        for words, kinds in (("words", ((True, False), (False, False))), ("no words", ((False, False),))):
            for name, prior in priors.items():
                if only and f"{words}, {name}" not in only:
                    continue
                done = judged(f"{words}, {name}", prior, kinds, rank=f"{words}, {name}" in ("words, maker", "words, mixed maker"))
                if (words, name) == ("words", "maker" if "maker" in priors else "own past"):
                    first = done
        if who == "recurring":
            top = "maker" if "maker" in priors else "own past"
            both = ((True, False), (False, False))
            wrong = judged(f"words, {top}, crossed", priors[top], both, True, rank=top == "maker")
            again = judged("sealed", priors[top], both, sealed=True, rank=top == "maker")      # truth restored, the fitting labels shuffled: every graph, panel choice and forecast to the last digit
            assert all(torch.equal(x, y) for n in first for x, y in zip(first[n], again[n])), "not restored"
            assert not all(torch.equal(x, y) for x, y in zip(first[16], wrong[16])), "the twin's replies change nothing"
            p = (Made if top == "maker" else Learned)(priors[top], (M.V[st], M.n[st]), steps, chance, both)      # trained, but it hears nothing
            p.begin(host, torch.Generator("cuda").manual_seed(seed))
            p.artifact(host)
            for n in STOPS:
                f_ = host.fitted(host.open[b, chance[:, :n - PREFIX]], true_[b, chance[:, :n - PREFIX]], donor_rows=512)
                L[who, "blind", "one from 16", n], L[who, "blind", "bundle", n], L[who, "blind", "belief", n] = loss(E.deploy(p.both["one"], f_, None, None, None, donor=False)), loss(E.deploy(p.both["bundle"], f_, None, None, None, donor=True)), loss(p.said)
        s = CO.Shop(**W)
        for n in STOPS:
            fit = s.fitted(s.open[b, chance[:, :n - PREFIX]], s._true[b, chance[:, :n - PREFIX]], donor_rows=512)
            L[who, "true", "one from 16", n] = L[who, "true", "one", n] = loss(E.deploy(H.true, fit, None, None, None, donor=False))
            L[who, "keep", "one from 16", n] = L[who, "keep", "one", n] = loss(E.deploy(CO.Composed(H.true.inner, H.true.outer, H.true.place * 0 - 1, H.true.tables, H.true.slots), fit, None, None, None, donor=False))
        say("     problems,", who, round(time.time() - t0), "s")
    return {k: v.cpu() for k, v in L.items()}


if __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    say = lambda *a: print(*a, flush=True)
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    seed, salt, (a, b), S, H, quiet = int(kw["seed"]), int(kw.get("salt", 5)), (int(q) for q in kw.get("kinds", "0:16").split(":")), int(kw.get("lives", 16)), int(kw.get("past", 1024)), kw.get("quiet") == "1"
    lib, pool, file = O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), I.readouts(1024, seed + 1), f"{RD.RUNS}/v3_abstract_{name}_part.pt"
    kinds = KI.draw(salt, b + 1)
    past = lambda of: FA.world(H, of, seed + 200 + FA.number(of), M=24, Q=1, donors=pool)
    base = SP.Span()
    P = past(f"{salt}.mixed")
    mixed, note = SP.practise(base, P, FA.cut)

    def made(P):
        torch.manual_seed(0)
        return MK.practise(MK.Maker(rest=int(kw.get("rest", 32))).cuda(), P, FA.cut, its=int(kw.get("its", 1500)))
    many, note_ = made(P) if kw.get("maker", "1") == "1" else (None, None)
    say("mixed past", note["kept"], note["held_out"], round(time.time() - t0), "s")
    try:
        done = torch.load(file, weights_only=False)
    except FileNotFoundError:
        done = {}
    for k in range(a, b):
        if k not in done:
            P = past(f"{salt}.{k}")
            own, note = SP.practise(base, P, FA.cut)
            priors = {"own past": own, "mixed past": mixed, "smooth field": base, "waves": None}
            if many is not None:
                m, note2 = made(P)
                priors, note["maker"] = {"maker": m, "mixed maker": many, **priors}, {q: note2[q] for q in ("kept", "held_out", "seconds")}
                say("     maker", note["maker"], "covariance", note["held_out"])
            L = world(lib, kinds[k], kinds[k + 1], priors, S, seed + 1000 * (k + 1), int(kw.get("steps", 100)), say, tuple(a.replace("+", ", ").replace("_", " ") for a in kw.get("only", "").split(":") if a))
            done[k] = dict(L=L, note={q: note[q] for q in ("kept", "held_out", "seconds", "maker") if q in note})
            torch.save(done, file)
        say("world", k, done[k]["note"], round(time.time() - t0), "s", "" if quiet else {arm: [round(float(done[k]["L"]["recurring", arm, "belief", n][0::2].mean()), 3) for n in STOPS] for arm in dict.fromkeys(q[1] for q in done[k]["L"] if ("recurring", q[1], "belief", 16) in done[k]["L"])} if kw.get("short") else {arm: [round(float(done[k]["L"]["recurring", arm, "belief", n][0::2].mean()), 3) for n in STOPS] for arm in ("words, maker", "words, own past", "words, mixed past", "words, smooth field", "words, waves", "no words, own past", "no words, waves")})
    U = {key: torch.stack([torch.stack([done[k]["L"][key][q::2].mean() for q in (0, 1)]) for k in range(a, b)]) for key in done[a]["L"]}       # [worlds, (word, never met)]
    for key in dict.fromkeys(k[:3] for k in U):
        say("   ", " / ".join(key).ljust(56), {n: [round(float(v), 3) for v in U[(*key, n)].mean(0)] for n in STOPS if (*key, n) in U})
    over, n_ = {}, b - a
    for who in ("recurring", "absent"):
        for q, twin in enumerate(("f a word", "f never met")):                               # which graph, at the same labels
            for x, wx, y, wy in PAIRS:
                if (who, x, wx, 32) in U and (who, y, wy, 32) in U:
                    over[f"{who}, {twin}: {x} / {wx} over {y} / {wy}"] = {n: evidence.pair(U[who, y, wy, n][:, q], U[who, x, wx, n][:, q], n_) for n in STOPS if (who, x, wx, n) in U and (who, y, wy, n) in U}
        for what in ("one", "one from 16", "one from 16, after the fit", "bundle", "belief"):
            for x, y in [("words, maker", r) for r in ("words, mixed maker", "words, own past", "words, mixed past", "words, smooth field", "words, waves", "no words, maker", "words, maker, crossed")] + [("no words, maker", "no words, own past"), ("no words, maker", "no words, waves"),
                                                                                                                                                                                ("words, mixed maker", "words, waves")] + [("words, own past", r) for r in ("words, mixed past", "words, smooth field", "words, waves", "no words, own past", "words, own past, crossed")] + [("no words, own past", "no words, mixed past"), ("no words, own past", "no words, waves"), ("words, waves", "no words, waves"),
                                                                                                                                                         ("words, mixed past", "words, waves"), ("words, own past", "no words, waves")]:
                if (who, x, what, 16) in U and (who, y, what, 16) in U:
                    for q, twin in enumerate(("f a word", "f never met")):
                        over[f"{who}, {twin}, {what}: {x} over {y}"] = {n: evidence.pair(U[who, y, what, n][:, q], U[who, x, what, n][:, q], n_) for n in STOPS if (who, x, what, n) in U and (who, y, what, n) in U}
    for k, v in over.items():
        say("     ", k.ljust(92), v)
    RD.save(f"v3_abstract_{name}", dict(what="words and learned covariance inside a new composition", settings=kw, loss={" / ".join(map(str, k)): [round(float(q), 4) for q in v.mean(0)] for k, v in U.items()}, over=over, by_world={" / ".join(map(str, k)): [[round(float(q), 5) for q in r] for r in v] for k, v in U.items()},
                                        notes={k: done[k]["note"] for k in range(a, b)}, complete=True))
    say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
