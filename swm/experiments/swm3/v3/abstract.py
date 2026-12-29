"""Round 50: experience as THINGS and as WHAT THINGS HERE ARE LIKE, inside one new composition.   python abstract.py NAME seed=.. [salt=5 kinds=0:16 lives=16 past=1024 gb=8]      No network.
A world has one kind of operation (kinds.py, drawn). A life in it has met 12 problems with two operations that return (16 paid labels each: words, kept.stream) and shares with the other lives of its world a past of 1,024 problems (24 paid labels each)
whose operations never return: from these the mean and full covariance of operations are learned (span.py). New problems: u = g(f(a, b), c) beyond a border, places unsaid (24), g never met; twins: f a word of the life or never met.
2 x 2: with words or without, crossed with what is thought of an operation nobody has met: learned from the own past, from a past of 128 mixed kinds, or a smooth random field. The same rows (by chance) for every arm.
Absent: the same with g (and the never-met f) from another world's kind: does the learned covariance harm?
One graph is written down after 16 labels, fitted then and unchanged at 32 without the donor's rows (nested.send's path: episode.deploy); beside it the bundle and the belief. Worlds are the units."""
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, kinds as KI, records as RD, span as SP
import carried as CA
import evidence
import family as FA
import kept as KP
import ordinary as O
import parts as PA
import refined as F

WORD, LOTS, STOPS = 1e6, (8, 8, 16), (8, 16, 32)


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
        P, G = self.forecast(shop.asked, self.D["asked"], many), FO.grid()[0].view(-1, 2)
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        best = torch.einsum("bqc,bkqc->bk", self.said.exp(), P).argmax(1)
        table = lambda v: self.at(v[:, None], G[:, 0].expand(self.B, 1, -1), G[:, 1].expand(self.B, 1, -1)).view(-1, 65, 65)
        make = lambda i: CO.Composed(table(many[1][r, i]), table(many[2][r, i]), many[0][r, i], shop.tables, shop.slots)
        self.chosen = tuple(t[r, best] for t in many)
        self.both = {"one": make(best), "bundle": FO.Bundle(make(torch.full_like(best, i)) for i in range(16))}
        return self.both[self.how]


@torch.no_grad()
def world(lib, kind, foreign, priors, S, seed, steps, say):
    """-> losses {(who, arm, what, labels): [2 S]}, even f a word, odd never met"""
    L, t0, st = {}, time.time(), torch.arange(2 * S, device="cuda") // 2
    ps, which, op = KP.world(S, 12, 2, kind, seed, give=True)
    M, owner = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    say("     history", round(time.time() - t0), "s")
    for who, k in (("recurring", kind), ("absent", foreign)):
        W, H = CA.recipients(S, op, 2, "drawn", seed + (5 if who == "recurring" else 6), fresh=(kind.operations if who == "recurring" else k.operations, k.operations))
        chance, b = torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(seed + i))[:STOPS[-1]] for i in range(S)]).cuda()[st], torch.arange(2 * S, device="cuda")[:, None]
        view = CO.Shop(**W).view()
        loss = lambda lp: -lp.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        def judged(arm, prior, kinds, crossed=False):
            s, kept = CO.Shop(**W, heard=W["labels"][torch.arange(2 * S, device="cuda") ^ 1] if crossed else None), {}
            s._view = view

            def fork(n, p):
                if n == 0:
                    return
                p.believe()
                q = p.part(p.kinds, seed * 31 + n)
                q.artifact(s)
                kept[n] = q.both["one"]
                fit = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
                L[who, arm, "one", n] = loss(E.deploy(q.both["one"], fit, None, None, None, donor=False))
                L[who, arm, "one from 16", n] = loss(E.deploy(kept[min(n, 16)], fit, None, None, None, donor=False))
                L[who, arm, "bundle", n] = loss(E.deploy(q.both["bundle"], fit, None, None, None, donor=True))
                L[who, arm, "belief", n] = loss(q.said)
            memory = (M.V[st], M.n[st])
            policy = PA.Parts(lib, memory, steps, chance, kinds=kinds) if prior is None else Learned(prior, memory, steps, chance, kinds)
            _, _, p = E.research_episode(None, s, FO.Budget(LOTS), torch.Generator("cuda").manual_seed(seed), fork, policy=policy)
            fork(STOPS[-1], p)
        for words, kinds in (("words", ((True, False), (False, False))), ("no words", ((False, False),))):
            for name, prior in priors.items():
                judged(f"{words}, {name}", prior, kinds)
        if who == "recurring":
            judged("words, own past, crossed", priors["own past"], ((True, False), (False, False)), True)
        s = CO.Shop(**W)
        for n in STOPS:
            fit = s.fitted(s.open[b, chance[:, :n]], s._true[b, chance[:, :n]], donor_rows=512)
            L[who, "true", "one", n] = loss(E.deploy(H.true, fit, None, None, None, donor=False))
            L[who, "keep", "one", n] = loss(E.deploy(CO.Composed(H.true.inner, H.true.outer, H.true.place * 0 - 1, H.true.tables, H.true.slots), fit, None, None, None, donor=False))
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
    mixed, note = SP.practise(base, past(f"{salt}.mixed"), FA.cut)
    say("mixed past", note["kept"], note["held_out"], round(time.time() - t0), "s")
    try:
        done = torch.load(file, weights_only=False)
    except FileNotFoundError:
        done = {}
    for k in range(a, b):
        if k not in done:
            own, note = SP.practise(base, past(f"{salt}.{k}"), FA.cut)
            L = world(lib, kinds[k], kinds[k + 1], {"own past": own, "mixed past": mixed, "smooth field": base, "waves": None}, S, seed + 1000 * (k + 1), int(kw.get("steps", 100)), say)
            done[k] = dict(L=L, note={q: note[q] for q in ("kept", "held_out", "seconds")})
            torch.save(done, file)
        say("world", k, done[k]["note"], round(time.time() - t0), "s", "" if quiet else {arm: [round(float(done[k]["L"]["recurring", arm, "belief", n][0::2].mean()), 3) for n in STOPS] for arm in ("words, own past", "words, mixed past", "words, smooth field", "words, waves", "no words, own past", "no words, waves")})
    U = {key: torch.stack([torch.stack([done[k]["L"][key][q::2].mean() for q in (0, 1)]) for k in range(a, b)]) for key in done[a]["L"]}       # [worlds, (word, never met)]
    for key in dict.fromkeys(k[:3] for k in U):
        say("   ", " / ".join(key).ljust(56), {n: [round(float(v), 3) for v in U[(*key, n)].mean(0)] for n in STOPS})
    over, n_ = {}, b - a
    for who in ("recurring", "absent"):
        for what in ("one", "one from 16", "bundle", "belief"):
            for x, y in [("words, own past", r) for r in ("words, mixed past", "words, smooth field", "words, waves", "no words, own past", "words, own past, crossed")] + [("no words, own past", "no words, mixed past"), ("no words, own past", "no words, waves"), ("words, waves", "no words, waves"),
                                                                                                                                                         ("words, mixed past", "words, waves"), ("words, own past", "no words, waves")]:
                if (who, x, what, 8) in U and (who, y, what, 8) in U:
                    for q, twin in enumerate(("f a word", "f never met")):
                        over[f"{who}, {twin}, {what}: {x} over {y}"] = {n: evidence.pair(U[who, y, what, n][:, q], U[who, x, what, n][:, q], n_) for n in STOPS}
    for k, v in over.items():
        say("     ", k.ljust(92), v)
    RD.save(f"v3_abstract_{name}", dict(what="words and learned covariance inside a new composition", settings=kw, loss={" / ".join(map(str, k)): [round(float(q), 4) for q in v.mean(0)] for k, v in U.items()}, over=over, by_world={" / ".join(map(str, k)): [[round(float(q), 5) for q in r] for r in v] for k, v in U.items()},
                                        notes={k: done[k]["note"] for k in range(a, b)}, complete=True))
    say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
